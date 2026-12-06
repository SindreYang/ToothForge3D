"""Native TRELLIS.2 shape SC-VAE restoration: real crown GPU preflight.

Use the upstream trainer and renderer without reimplementing its losses.
This is a stage-A reconstruction gate, NOT conditional crown generation.
"""
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from src.trellis_shape_vae import (
    ENCODER_NAME, DECODER_NAME, load_official_shape_model,
)
from tests.prepare_v4_full50_cache import get_paths

REVISION = "75fbf0183001ed9876c8dbb35de6b68552ee08bd"
EXPECTED_LOSSES = {
    "loss", "direct/intersected", "direct/vertice",
    "bce_sub0", "bce_sub1", "bce_sub2", "bce_sub3",
    "render/mask", "render/depth", "render/normal/l1",
    "render/normal/ssim", "render/normal/lpips", "kl",
}


class CrownNativeDataset(Dataset):
    """Adapt existing open crown FDG cache to the upstream dataset protocol."""
    def __init__(self, root, rows):
        from trellis2.datasets.flexi_dual_grid import FlexiDualGridDataset
        self.root = root
        self.rows = rows
        self.value_range = (0, 1)
        self.collate_fn = FlexiDualGridDataset.collate_fn
        counts = {}
        for row in rows:
            key = row["cache_key"]
            if key not in counts:
                with np.load(root / (key + ".npz"), allow_pickle=False) as data:
                    counts[key] = len(data["coords"])
        self.loads = [counts[r["cache_key"]] for r in rows]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        from trellis2.modules.sparse import SparseTensor
        from trellis2.representations import Mesh
        row = self.rows[index]
        with np.load(self.root / (row["cache_key"] + ".npz"), allow_pickle=False) as data:
            xyz = torch.as_tensor(data["coords"], dtype=torch.int32)
            offsets = torch.as_tensor(data["dual_offsets"], dtype=torch.float32)
            flags = torch.as_tensor(data["intersected"], dtype=torch.bool)
            center = torch.as_tensor(data["center_mm"], dtype=torch.float32)
            scale = float(data["scale_mm"])
        assert len(xyz) and xyz.shape == offsets.shape == flags.shape
        assert torch.isfinite(offsets).all() and ((xyz >= 0) & (xyz < 256)).all()
        assert scale > 0
        with np.load(row["target"], allow_pickle=False) as data:
            v = (torch.as_tensor(data["vertices"], dtype=torch.float32) - center) / scale
            f = torch.as_tensor(data["faces"], dtype=torch.long)
        assert torch.isfinite(v).all() and v.abs().max() <= .5001
        assert len(f) and int(f.min()) >= 0 and int(f.max()) < len(v)
        sparse = SparseTensor(offsets.contiguous(), torch.cat((torch.zeros_like(xyz[:, :1]), xyz), 1).contiguous())
        return {"vertices": sparse, "intersected": sparse.replace(flags.contiguous()),
                "mesh": [Mesh(vertices=v, faces=f)]}


def main():
    from trellis2.trainers.vae.shape_vae import ShapeVaeTrainer
    from trellis2.utils.data_utils import recursive_to_device
    from trellis2.modules.sparse import SparseTensor

    assert torch.cuda.device_count() == 1 and "RTX 4090" in torch.cuda.get_device_name(0)
    random.seed(20261206)
    np.random.seed(20261206)
    torch.manual_seed(20261206)
    torch.cuda.manual_seed_all(20261206)
    root, digest, rows, _ = get_paths()
    inventory = json.loads((root / "inventory.json").read_text())
    assert inventory["complete"] and not inventory["errors"] and inventory["manifest_sha256"] == digest
    assert inventory["resolution"] == 256
    train = CrownNativeDataset(root, [r for r in rows if r["split"] == "train"])
    held = CrownNativeDataset(root, [r for r in rows if r["split"] == "val" and r["slot"] == 0])
    assert len(train) == 3640 and len(held) == 20
    output = Path(os.environ["TF_RESULTS"])
    output.mkdir(parents=True, exist_ok=True)
    config = json.loads((Path(os.environ["TF_OFFICIAL_ROOT"]) / "configs/scvae/shape_vae_next_dc_f16c32_fp16.json").read_text())
    assert config["trainer"]["name"] == "ShapeVaeTrainer"
    # Same official model checkpoints as earlier experiments, now fully trainable.
    models = {
        "encoder": load_official_shape_model(ENCODER_NAME, cache_dir=os.environ["HF_HOME"]).cuda().train().requires_grad_(True),
        "decoder": load_official_shape_model(DECODER_NAME, cache_dir=os.environ["HF_HOME"]).cuda().train().requires_grad_(True),
    }
    models["decoder"].set_resolution(256)
    for model in models.values():
        for block in model.modules():
            if hasattr(block, "use_checkpoint"):
                block.use_checkpoint = True
    assert all(p.requires_grad for model in models.values() for p in model.parameters())
    args = dict(config["trainer"]["args"])
    # Effective batch 8, microbatch 1: memory-only preflight adjustment.
    # Do NOT change upstream objective weights, camera or 1024 render resolution.
    args.update(max_steps=1, batch_size_per_gpu=8, batch_split=8)
    trainer = ShapeVaeTrainer(models, train, output_dir=str(output), load_dir=None, step=None, **args)
    heads = {f"{name}.{key}": p for name, model in models.items()
             for key, p in model.named_parameters()
             if (name == "encoder" and key == "to_latent.weight")
             or (name == "decoder" and key.endswith("to_subdiv.weight"))}
    assert len(heads) == 5, tuple(heads)
    report = {"revision": REVISION, "manifest_sha256": digest, "phase": "preflight",
              "train_conditions": len(train), "validation_cases": len(held),
              "trainable": {name: sum(p.numel() for p in model.parameters()) for name, model in models.items()},
              "batch": 8, "batch_split": 8, "render_resolution": 1024,
              "loss_weights": {k: v for k, v in args.items() if k.startswith("lambda_")}}
    def save():
        tmp = output / "report.json.tmp"
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False))
        tmp.replace(output / "report.json")
    save()
    print("NATIVE_SETUP", json.dumps(report), flush=True)
    # Choose eight distinct source groups; only training split.
    seen = set()
    indices = []
    for i, row in enumerate(train.rows):
        if row["group"] not in seen:
            indices.append(i)
            seen.add(row["group"])
        if len(indices) == 8:
            break
    assert len(indices) == 8
    before = {name: p.detach().clone() for name, p in heads.items()}
    for attempt in range(8):
        batch = train.collate_fn([train[i] for i in indices], split_size=8)
        batch = recursive_to_device(batch, "cuda")
        log = trainer.run_step(batch)
        del batch
        losses = {k: float(v) for k, v in log["loss"].items()}
        assert EXPECTED_LOSSES <= losses.keys(), losses.keys()
        finite = all(np.isfinite(v) for v in losses.values())
        gradients = {k: float(p.grad.detach().float().norm()) if p.grad is not None else 0. for k, p in heads.items()}
        changes = {k: float((p.detach() - before[k]).float().abs().max()) for k, p in heads.items()}
        if finite and all(np.isfinite(v) and v > 0 for v in gradients.values()) and all(v > 0 for v in changes.values()):
            break
        print("NATIVE_RETRY", attempt, finite, changes, flush=True)
    else:
        raise RuntimeError("native loss/gradient/update preflight did not pass")
    report.update(losses=losses, gradient_norms=gradients, parameter_updates=changes,
                  peak_mib=torch.cuda.max_memory_allocated() / 1024**2)
    print("NATIVE_GRADIENT_OK", json.dumps(report), flush=True)
    # Held-out free VAE reconstruction: no GT routing or target subdivisions
    # in the decoder. Encoder input is GT by definition of reconstruction.
    with torch.no_grad():
        models["encoder"].eval()
        models["decoder"].eval()
        item = recursive_to_device(held[0], "cuda")
        z = models["encoder"](item["vertices"], item["intersected"])
        mesh = models["decoder"](SparseTensor(z.feats.contiguous(), z.coords.contiguous()))[0]
        assert len(mesh.vertices) and len(mesh.faces) and torch.isfinite(mesh.vertices).all()
        report.update(heldout_free_reconstruction={"vertices": len(mesh.vertices), "faces": len(mesh.faces)})
    report["phase"] = "passed_preflight"
    save()
    print("NATIVE_PREFLIGHT_COMPLETE", json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
