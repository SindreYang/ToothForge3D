"""Direct reuse of the official TRELLIS.2 shape SC-VAE; no replacement decoder."""
from pathlib import Path
import json
import torch
from torch import nn

MODEL_REPO = "microsoft/TRELLIS.2-4B"
MODEL_REVISION = "8dd6d2f7837c6dc815b319d07f200418b99b1572"
ENCODER_NAME = "shape_enc_next_dc_f16c32_fp16"
DECODER_NAME = "shape_dec_next_dc_f16c32_fp16"
LATENT_CHANNELS = 32
DOWNSAMPLE = 16


def load_official_shape_model(name, *, cache_dir=None):
    """Load only official shape weights; strict keys and immutable HF revision."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    import trellis2.models as models
    if name not in (ENCODER_NAME, DECODER_NAME):
        raise ValueError("not a supported shape checkpoint")
    files = [hf_hub_download(MODEL_REPO, f"ckpts/{name}.{ext}",
                             revision=MODEL_REVISION, cache_dir=cache_dir)
             for ext in ("json", "safetensors")]
    config = json.loads(Path(files[0]).read_text())
    expected = "FlexiDualGridVaeEncoder" if name == ENCODER_NAME else "FlexiDualGridVaeDecoder"
    if config["name"] != expected or config["args"]["latent_channels"] != LATENT_CHANNELS:
        raise ValueError("unexpected official model contract")
    args = dict(config["args"])
    # The published encoder JSON includes resolution metadata, but the pinned
    # FlexiDualGridVaeEncoder constructor is resolution independent. The decoder
    # does accept resolution. Do not silently drop any other unexpected keys.
    if name == ENCODER_NAME:
        args.pop("resolution", None)
    model = getattr(models, expected)(**args)
    model.load_state_dict(load_file(files[1], device="cpu"), strict=True)
    return model.eval().requires_grad_(False)


class OfficialShapeVAE(nn.Module):
    """Frozen official geometry decoder accepts raw sparse posterior latents.

    Coordinates include batch index. No Flow normalization, no cached GT
    subdivisions, no texture model, no postprocessing or artificial closure.
    """
    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder = encoder.eval().requires_grad_(False)
        self.decoder = decoder.eval().requires_grad_(False)
        self.eval()

    @classmethod
    def from_pretrained(cls, *, cache_dir=None):
        return cls(load_official_shape_model(ENCODER_NAME, cache_dir=cache_dir),
                   load_official_shape_model(DECODER_NAME, cache_dir=cache_dir))

    @torch.no_grad()
    def encode_fdg(self, fdg):
        from trellis2.modules.sparse import SparseTensor
        device = next(self.encoder.parameters()).device
        resolution = int(fdg["resolution"])
        if resolution % DOWNSAMPLE:
            raise ValueError("resolution must be divisible by 16")
        xyz = torch.as_tensor(fdg["coords"], dtype=torch.int32, device=device)
        offsets = torch.as_tensor(fdg["dual_offsets"], dtype=torch.float32, device=device)
        flags = torch.as_tensor(fdg["intersected"], dtype=torch.bool, device=device)
        if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz):
            raise ValueError("invalid FDG coords")
        if offsets.shape != xyz.shape or flags.shape != xyz.shape:
            raise ValueError("FDG feature mismatch")
        if not torch.isfinite(offsets).all() or bool(((xyz<0)|(xyz>=resolution)).any()):
            raise ValueError("invalid FDG values")
        coords = torch.cat((torch.zeros_like(xyz[:, :1]), xyz), dim=1)
        vertices = SparseTensor(offsets.contiguous(), coords.contiguous())
        latent = self.encoder(vertices, vertices.replace(flags), sample_posterior=False)
        if latent.feats.shape != (len(latent.coords), LATENT_CHANNELS):
            raise RuntimeError("unexpected shape latent width")
        if not torch.isfinite(latent.feats).all():
            raise RuntimeError("nonfinite latent")
        return latent.coords.detach().clone(), latent.feats.detach().clone()

    @torch.no_grad()
    def decode_latent(self, coords, feats, *, resolution, center_mm, scale_mm):
        from trellis2.modules.sparse import SparseTensor
        device = next(self.decoder.parameters()).device
        coords = torch.as_tensor(coords, dtype=torch.int32, device=device).contiguous()
        feats = torch.as_tensor(feats, dtype=torch.float32, device=device).contiguous()
        if coords.ndim != 2 or coords.shape[1] != 4 or feats.shape != (len(coords), LATENT_CHANNELS) or not len(coords):
            raise ValueError("expected sparse [N,4] coords and [N,32] raw features")
        if (coords[:,0]!=0).any() or (coords[:,1:]<0).any() or (coords[:,1:]>=resolution//DOWNSAMPLE).any():
            raise ValueError("invalid single-crown latent coordinates")
        if len(torch.unique(coords, dim=0))!=len(coords) or not torch.isfinite(feats).all():
            raise ValueError("duplicate or nonfinite latent")
        if resolution % DOWNSAMPLE or not float(scale_mm)>0:
            raise ValueError("invalid FDG frame")
        self.decoder.eval()
        self.decoder.set_resolution(int(resolution))
        # Construct a NEW sparse tensor so subdivisions are independently predicted.
        meshes = self.decoder(SparseTensor(feats, coords))
        if not isinstance(meshes, list) or len(meshes)!=1:
            raise RuntimeError("unexpected official decoder result")
        mesh=meshes[0]
        v=mesh.vertices.float()*float(scale_mm)+torch.as_tensor(center_mm,device=device,dtype=torch.float32)
        f=mesh.faces.long()
        if not len(f) or not torch.isfinite(v).all() or f.min()<0 or f.max()>=len(v):
            raise RuntimeError("invalid official reconstructed mesh")
        used, inverse=torch.unique(f.reshape(-1),sorted=True,return_inverse=True)
        return v[used],inverse.reshape(-1,3)
