"""Encoder-only multiscale capacity experiment; preserve the V1 architecture."""
from dataclasses import replace
import torch
from torch import nn
from sindre.ai.vision3d.pointcloud_utils.point_transformerV3 import PointTransformerV3
from src.model import LightFDGConfig, MCDGConditionEncoder
from src.encoder_wide_fdg import ExpandedMLP

ARCHITECTURE_V2 = "encoder_only_multiscale_256_global512_v2"


class EncoderOnlyPTv3V2(nn.Module):
    """Three encoder stages, aligned with exact pooling inverse maps."""
    encode_points = PointTransformerV3.encode_points

    def __init__(self):
        super().__init__()
        source = PointTransformerV3(
            in_channels=6, stride=(2, 2),
            enc_depths=(1, 1, 1), enc_channels=(64, 128, 256),
            enc_num_head=(4, 8, 16), enc_patch_size=(128, 128, 128),
            cls_mode=True, enable_flash=False, drop_path=0.05,
            shuffle_orders=True,
        )
        self.embedding = source.embedding
        self.enc = source.enc
        self.order = source.order
        self.shuffle_orders = source.shuffle_orders
        # Align and concatenate all three scales before the 256-D projection.
        self.fusion = nn.Sequential(
            nn.Linear(448, 256), nn.LayerNorm(256), nn.SiLU(),
            nn.Linear(256, 256),
        )

    def forward(self, x, p):
        e2 = self.enc(self.embedding(self.encode_points(x, p)))
        e1 = e2["pooling_parent"]
        e0 = e1["pooling_parent"]
        i1 = e1["pooling_inverse"].long()
        i2 = e2["pooling_inverse"].long()
        aligned = torch.cat((e0.feat, e1.feat[i1], e2.feat[i2][i1]), dim=-1)
        if aligned.shape != (x.shape[0] * x.shape[1], 448):
            raise RuntimeError("unexpected multiscale PTv3 feature layout")
        return self.fusion(aligned).reshape(x.shape[0], x.shape[1], 256)


def build_encoder_wide_v2(model_type, *, image_dim, margin_points=128, config=None):
    """Keep voxel resolutions and MLP widths; widen only the condition pathway."""
    config = replace(config or LightFDGConfig(), hidden_dim=512)
    encoder = MCDGConditionEncoder(
        image_dim=image_dim, hidden_dim=512, point_dim=256, num_heads=8,
        margin_points=margin_points, view_tokens=4, jaw_tokens=64,
        point_encoder=EncoderOnlyPTv3V2(),
    )
    model = model_type(encoder, config)
    dims = (model.local_head[0].in_features, 1024, 512, 256, 128, 7)
    layers = []
    for i, (a, b) in enumerate(zip(dims, dims[1:])):
        layers.append(nn.Linear(a, b))
        if i < len(dims) - 2:
            layers.append(nn.SiLU())
    model.local_head = ExpandedMLP(*layers)
    return model


@torch.no_grad()
def transfer_stage3_backbone(model, state):
    """Transfer only unchanged, shape-identical spatial backbone modules.

    The new encoder/conditioning/heads have different semantics and dimensions.
    Do not silently crop, pad or claim function-preserving transfer.
    """
    prefixes = ("grid_stem.", "backbone.", "coarse_head.")
    current = model.state_dict()
    copied = []
    for key, tensor in current.items():
        if key.startswith(prefixes):
            if key not in state or state[key].shape != tensor.shape:
                raise ValueError(f"incompatible spatial backbone: {key}")
            current[key] = state[key]
            copied.append(key)
    if not copied:
        raise ValueError("no compatible backbone weights")
    model.load_state_dict(current, strict=True)
    return {
        "copied_keys": copied,
        "copied_tensors": len(copied),
        "copied_elements": sum(current[k].numel() for k in copied),
        "total_elements": sum(t.numel() for t in current.values()),
        "initialization": "partial_spatial_backbone_transfer",
    }
