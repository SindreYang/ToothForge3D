"""Minimal continuation of WideFDG: PTv3 encoder only, function-preserving MLP widening."""
from __future__ import annotations

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from sindre.ai.vision3d.pointcloud_utils.point_transformerV3 import PointTransformerV3


ARCHITECTURE = "encoder_only_mlp_v1"


class EncoderOnlyPTv3(nn.Module):
    """Reuse the existing three encoder stages; no learned PTv3 decoder.

    The encoder pooling inverse maps return features to the original point order
    so the old per-point labels, projection and jaw attention remain compatible.
    """
    encode_points = PointTransformerV3.encode_points

    def __init__(self, source):
        super().__init__()
        self.embedding = source.embedding
        self.enc = source.enc
        self.order = source.order
        self.shuffle_orders = source.shuffle_orders
        self.fusion = nn.Linear(32 + 64 + 96, 32)
        with torch.no_grad():
            self.fusion.weight.zero_()
            self.fusion.weight[:, :32].copy_(torch.eye(32, device=self.fusion.weight.device))
            self.fusion.bias.zero_()

    def forward(self, x, p):
        e2 = self.enc(self.embedding(self.encode_points(x, p)))
        e1 = e2["pooling_parent"]
        e0 = e1["pooling_parent"]
        i1 = e1["pooling_inverse"].long()
        i2 = e2["pooling_inverse"].long()
        f = torch.cat((e0.feat, e1.feat[i1], e2.feat[i2][i1]), dim=-1)
        if f.shape != (x.shape[0] * x.shape[1], 192):
            raise RuntimeError("unexpected PTv3 encoder feature layout")
        return self.fusion(f).reshape(x.shape[0], x.shape[1], 32)


class ExpandedMLP(nn.Sequential):
    """Exact 161 -> 1024 -> 512 -> 256 -> 128 -> 7; checkpoint activations in training."""
    def forward(self, x):
        if self.training and torch.is_grad_enabled():
            return checkpoint(super().forward, x, use_reentrant=False)
        return super().forward(x)


@torch.no_grad()
def expand_head(old):
    """Embed the old 161->128->128->7 function in the wider MLP.

    SiLU(t)-SiLU(-t)=t. Two signed pairs of seven logits carry the old
    output through the extra nonlinear layers, while unused channels retain
    random initialization and can learn via the initially zero connecting weights.
    """
    if [(old[i].in_features, old[i].out_features) for i in (0, 2, 4)] != [(161,128),(128,128),(128,7)]:
        raise ValueError("unexpected source MLP")
    layers = []
    dims = (161,1024,512,256,128,7)
    for i, (a,b) in enumerate(zip(dims,dims[1:])):
        layers.append(nn.Linear(a,b))
        if i < 4:
            layers.append(nn.SiLU())
    new = ExpandedMLP(*layers).to(device=old[0].weight.device,dtype=old[0].weight.dtype)
    a,b,c,d,e = (new[i] for i in (0,2,4,6,8))
    a.weight[:128].copy_(old[0].weight);a.bias[:128].copy_(old[0].bias)
    b.weight[:128].zero_();b.weight[:128,:128].copy_(old[2].weight);b.bias[:128].copy_(old[2].bias)
    c.weight[:14].zero_();c.bias[:14].zero_()
    c.weight[:7,:128].copy_(old[4].weight);c.bias[:7].copy_(old[4].bias)
    c.weight[7:14,:128].copy_(-old[4].weight);c.bias[7:14].copy_(-old[4].bias)
    d.weight[:14].zero_();d.bias[:14].zero_()
    eye = torch.eye(7,device=d.weight.device,dtype=d.weight.dtype)
    d.weight[:7,:7].copy_(eye);d.weight[:7,7:14].copy_(-eye)
    d.weight[7:14,:7].copy_(-eye);d.weight[7:14,7:14].copy_(eye)
    e.weight.zero_();e.bias.zero_()
    e.weight[:,:7].copy_(eye);e.weight[:,7:14].copy_(-eye)
    return new


def upgrade_wide_fdg(model):
    """Call after strict loading of the original checkpoint, or before loading new weights."""
    point_encoder = model.condition_encoder.point_encoder
    if not isinstance(point_encoder, PointTransformerV3):
        raise TypeError("expected the original lightweight PTv3")
    model.local_head = expand_head(model.local_head)
    model.condition_encoder.point_encoder = EncoderOnlyPTv3(point_encoder).to(
        device=model.local_head[0].weight.device, dtype=model.local_head[0].weight.dtype)
    return model
