"""Conditioned 3D U-Net with spatial skip bridges and token cross-attention."""
from dataclasses import replace
import torch
from torch import nn
from torch.nn import functional as F
from src.model import LightFDGConfig, MCDGConditionEncoder
from src.encoder_wide_fdg import ExpandedMLP
from src.encoder_wide_fdg_v2 import EncoderOnlyPTv3V2

ARCHITECTURE_V3 = "encoder_only_multiscale_unet_cross_v3"


class Residual3D(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(8, channels), nn.SiLU(),
            nn.Conv3d(channels, channels, 3, padding=1),
            nn.GroupNorm(8, channels), nn.SiLU(),
            nn.Conv3d(channels, channels, 3, padding=1),
        )

    def forward(self, x):
        return x + self.net(x)


class SpatialTokenBridge(nn.Module):
    """Spatial queries attend to valid MCDG tokens, not only pooled global latent."""
    def __init__(self, channels, token_dim=512):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.token_norm = nn.LayerNorm(token_dim)
        self.position = nn.Linear(3, channels)
        self.attention = nn.MultiheadAttention(
            channels, 8, kdim=token_dim, vdim=token_dim, batch_first=True)
        self.ffn = nn.Sequential(nn.LayerNorm(channels),
                                 nn.Linear(channels, 2 * channels), nn.SiLU(),
                                 nn.Linear(2 * channels, channels))

    def forward(self, x, conditions):
        b, c, d, h, w = x.shape
        pos = torch.stack(torch.meshgrid(*[
            torch.linspace(-1 + 1/n, 1 - 1/n, n, device=x.device, dtype=x.dtype)
            for n in (d, h, w)], indexing="ij"), dim=-1).reshape(1, -1, 3)
        seq = x.flatten(2).transpose(1, 2)
        query = self.norm(seq) + self.position(pos)
        tokens = self.token_norm(conditions["tokens"])
        mask = conditions["mask"].bool()
        if not bool(mask.any(dim=1).all()):
            raise ValueError("every case must have at least one valid condition token")
        value, _ = self.attention(query, tokens, tokens,
                                  key_padding_mask=~mask, need_weights=False)
        seq = seq + value
        seq = seq + self.ffn(seq)
        return seq.transpose(1, 2).reshape(b, c, d, h, w)


class UpBridge(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.project = nn.Conv3d(in_ch, out_ch, 1)
        self.fuse = nn.Conv3d(2 * out_ch, out_ch, 1)
        self.refine = Residual3D(out_ch)

    def forward(self, x, skip):
        x = self.project(x)
        x = F.interpolate(x, size=skip.shape[-3:], mode="trilinear", align_corners=False)
        return self.refine(self.fuse(torch.cat((x, skip), dim=1)))


class ConditionedUNet3D(nn.Module):
    """32/16/8/4 grids, concatenating corresponding encoder skips."""
    conditioned = True

    def __init__(self):
        super().__init__()
        channels = (64, 128, 256, 384)
        self.enc = nn.ModuleList(Residual3D(c) for c in channels)
        self.down = nn.ModuleList(nn.Conv3d(a,b,3,stride=2,padding=1)
                                  for a,b in zip(channels,channels[1:]))
        self.up = nn.ModuleList(UpBridge(a,b)
                                for a,b in zip(channels[:0:-1],channels[-2::-1]))
        self.bottleneck_cross = SpatialTokenBridge(384)
        self.decoder_cross8 = SpatialTokenBridge(256)
        self.decoder_cross16 = SpatialTokenBridge(128)

    def forward(self, x, conditions):
        skips = []
        for i, block in enumerate(self.enc):
            x = block(x)
            if i < len(self.down):
                skips.append(x)
                x = self.down[i](x)
        x = self.bottleneck_cross(x, conditions)
        for i, (up, skip) in enumerate(zip(self.up, reversed(skips))):
            x = up(x, skip)
            if i == 0:
                x = self.decoder_cross8(x, conditions)
            elif i == 1:
                x = self.decoder_cross16(x, conditions)
        return x


def build_encoder_wide_v3(model_type, *, image_dim, margin_points=128, config=None):
    config = replace(config or LightFDGConfig(), hidden_dim=512, base_channels=64)
    if config.coarse_resolution != 32:
        raise ValueError("V3 requires a 32^3 coarse grid")
    encoder = MCDGConditionEncoder(
        image_dim=image_dim, hidden_dim=512, point_dim=256, num_heads=8,
        margin_points=margin_points, view_tokens=4, jaw_tokens=64,
        point_encoder=EncoderOnlyPTv3V2())
    model = model_type(encoder, config)
    model.backbone = ConditionedUNet3D()
    dims = (model.local_head[0].in_features, 1024, 512, 256, 128, 7)
    layers = []
    for i, (a, b) in enumerate(zip(dims,dims[1:])):
        layers.append(nn.Linear(a,b))
        if i < len(dims)-2:
            layers.append(nn.SiLU())
    model.local_head = ExpandedMLP(*layers)
    return model
