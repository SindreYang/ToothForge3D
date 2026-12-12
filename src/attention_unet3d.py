"""小数据牙冠实验：空间条件驱动的 Attention U-Net 3D，直接回归 latent。"""
import torch
from torch import nn
import torch.nn.functional as F


class CrownSpatialGrid(nn.Module):
    """将真实颈缘和牙弓点云放入与 FDG 一致的 16³ 坐标网格。

    不使用设计冠、目标尺寸或目标 latent 构造条件。网格外邻牙不压到边界。
    FDI 固定为 16/26/36/46 的四维 one-hot。
    """

    channels = 42

    def __init__(self):
        super().__init__()
        grid = torch.cartesian_prod(torch.arange(16), torch.arange(16), torch.arange(16))
        self.register_buffer("grid", (grid.float() + .5) / 16 - .5, persistent=False)

    def forward(self, cond):
        """返回 [B,42,16,16,16] 空间条件及颈缘注意力序列。"""
        with torch.autocast(device_type=cond["margin_line"].device.type, enabled=False):
            line = cond["margin_line"].float()
            points = cond["jaw_points"].float()
            labels = cond["jaw_labels"].long()
            jaw, pos = cond["jaw"].long(), cond["target_position"].long()
            b = len(jaw)
            assert line.shape == (b, 128, 3) and points.shape[-1] == 6
            assert labels.shape == points.shape[:2]
            assert ((jaw == 0) | (jaw == 1)).all() and ((pos == 6) | (pos == 14)).all()
            assert ((labels >= 0) & (labels <= 17)).all()
            assert torch.isfinite(line).all() and torch.isfinite(points).all()
            assert not cond["view_mask"].any()
            fdi = F.one_hot(2 * jaw + (pos == 14).long(), 4).float()
            center = line.mean(1)
            span = line.amax(1) - line.amin(1)
            scale = 2 * (1.4 * span.amax(1)).clamp_min(10.) / .84
            xyz = (points[..., :3] - center[:, None]) / scale[:, None, None]
            margin = (line - center[:, None]) / scale[:, None, None]
            # 与 FDG 的 XYZ 轴顺序完全一致；网格外点只做屏蔽，不产生假表面。
            idx = ((xyz + .5) * 16).floor().long()
            valid = ((idx >= 0) & (idx < 16)).all(-1)
            idx = idx.clamp(0, 15)
            flat = idx[..., 0] * 256 + idx[..., 1] * 16 + idx[..., 2]
            local = (xyz - self.grid[flat]) * 16
            prep = labels == pos[:, None]
            feature = torch.cat((torch.ones_like(local[..., :1]), local, points[..., 3:]), -1)
            features = torch.cat((feature * prep[..., None], feature * (~prep)[..., None],
                                  F.one_hot(labels, 18).float()), -1)
            accum = torch.zeros(b, 4096, 32, device=line.device)
            accum.scatter_add_(1, flat[..., None].expand(-1, -1, 32), features * valid[..., None])
            parts = []
            for start in (0, 7):
                count = accum[..., start:start+1]
                parts.extend((torch.log1p(count) / 5, accum[..., start+1:start+7] / count.clamp_min(1)))
            hist = accum[..., 14:] / accum[..., 14:].sum(-1, keepdim=True).clamp_min(1)
            # 颈缘到每个体素中心的距离作为连续几何约束，避免单一二值线丢失亚体素位置。
            distance = torch.cdist(self.grid[None].expand(b, -1, -1), margin).amin(-1)
            margin_distance = (distance * scale[:, None] / 10).clamp_max(3)
            margin_weight = torch.exp(-.5 * (distance * 16 / .7).square())
            volume = torch.cat((fdi[:, None].expand(-1, 4096, -1),
                                self.grid[None].expand(b, -1, -1),
                                (scale / 10)[:, None, None].expand(-1, 4096, -1),
                                margin_distance[..., None], margin_weight[..., None],
                                *parts, hist), -1)
            assert volume.shape == (b, 4096, self.channels)
            tangent = F.normalize(margin.roll(-1, 1) - margin.roll(1, 1), dim=-1, eps=1e-8)
            # 不使用环形起点编号，避免人为引入任意起点依赖。
            tokens = torch.cat((margin, tangent, fdi[:, None].expand(-1, 128, -1),
                                (scale / 10)[:, None, None].expand(-1, 128, -1)), -1)
            return volume.transpose(1, 2).reshape(b, self.channels, 16, 16, 16).contiguous(), tokens


class ResidualConv3D(nn.Module):
    """小型残差卷积块，使用 GroupNorm 兼容 Batch Size 2。"""

    def __init__(self, cin, cout):
        super().__init__()
        self.body = nn.Sequential(nn.GroupNorm(8, cin), nn.SiLU(),
                                  nn.Conv3d(cin, cout, 3, padding=1),
                                  nn.GroupNorm(8, cout), nn.SiLU(),
                                  nn.Conv3d(cout, cout, 3, padding=1))
        self.skip = nn.Identity() if cin == cout else nn.Conv3d(cin, cout, 1)

    def forward(self, x):
        return self.skip(x) + self.body(x)


class AttentionUNet3D(nn.Module):
    """16³→8³→4³ U-Net，瓶颈自注意力及颈缘交叉注意力。

    Args:
        stage: structure 输出8通道；shape 输出32通道并接收稀疏支撑掩码。
    """

    def __init__(self, stage):
        super().__init__()
        if stage not in ("structure", "shape"):
            raise ValueError(stage)
        self.stage = stage
        self.condition = CrownSpatialGrid()
        self.stem = nn.Conv3d(self.condition.channels + int(stage == "shape"), 32, 3, padding=1)
        self.enc16 = ResidualConv3D(32, 32)
        self.down8 = nn.Conv3d(32, 64, 2, stride=2)
        self.enc8 = ResidualConv3D(64, 64)
        self.down4 = nn.Conv3d(64, 128, 2, stride=2)
        self.enc4 = ResidualConv3D(128, 128)
        self.pos4 = nn.Parameter(torch.zeros(1, 64, 128))
        self.norm_self = nn.LayerNorm(128)
        self.self_attention = nn.MultiheadAttention(128, 4, batch_first=True)
        self.margin_projection = nn.Linear(11, 128)
        self.norm_cross = nn.LayerNorm(128)
        self.cross_attention = nn.MultiheadAttention(128, 4, batch_first=True)
        self.dec4 = ResidualConv3D(128, 128)
        self.up8 = nn.ConvTranspose3d(128, 64, 2, stride=2)
        self.dec8 = ResidualConv3D(128, 64)
        self.up16 = nn.ConvTranspose3d(64, 32, 2, stride=2)
        self.dec16 = ResidualConv3D(64, 32)
        self.out = nn.Conv3d(32, 8 if stage == "structure" else 32, 1)

    def forward(self, cond, support=None, *, return_pyramid=False):
        """直接预测 latent；Shape 的支撑只能来自指定结构，不接受真实特征。"""
        x, margin = self.condition(cond)
        if self.stage == "shape":
            assert support is not None and support.shape == (len(x), 1, 16, 16, 16)
            x = torch.cat((x, support.float()), 1)
        elif support is not None:
            raise ValueError("Structure must not receive target support")
        a = self.enc16(self.stem(x))
        b = self.enc8(self.down8(a))
        c = self.enc4(self.down4(b))
        t = c.flatten(2).transpose(1, 2)
        q = self.norm_self(t + self.pos4)
        t = t + self.self_attention(q, q, q, need_weights=False)[0]
        m = self.margin_projection(margin)
        t = t + self.cross_attention(self.norm_cross(t), m, m, need_weights=False)[0]
        c = self.dec4(t.transpose(1, 2).reshape_as(c))
        y8 = self.dec8(torch.cat((self.up8(c), b), 1))
        y16 = self.dec16(torch.cat((self.up16(y8), a), 1))
        out = self.out(y16)
        if return_pyramid:
            return out, {4: c, 8: y8, 16: y16}
        return out


if __name__ == "__main__":
    torch.manual_seed(7)
    torch.set_num_threads(2)
    b, n = 2, 1024
    cond = dict(jaw=torch.tensor([0, 1]), target_position=torch.tensor([6, 14]),
                margin_line=torch.randn(b, 128, 3), jaw_points=torch.randn(b, n, 6),
                jaw_labels=torch.randint(0, 18, (b, n)), view_mask=torch.zeros(b, 3, dtype=torch.bool))
    for stage in ("structure", "shape"):
        model = AttentionUNet3D(stage)
        support = torch.ones(b, 1, 16, 16, 16, dtype=torch.bool) if stage == "shape" else None
        x = model(cond, support)
        assert x.shape == (b, 8 if stage == "structure" else 32, 16, 16, 16)
        assert torch.isfinite(x).all()
        x.square().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        model.eval()
        with torch.no_grad():
            a = model(cond, support)
            perm = torch.randperm(n)
            permuted = {**cond, "jaw_points": cond["jaw_points"][:, perm], "jaw_labels": cond["jaw_labels"][:, perm],
                        "margin_line": cond["margin_line"].roll(17, 1)}
            z = model(permuted, support)
            assert torch.allclose(a, z, atol=1e-4, rtol=1e-4)
        print("ATTENTION_UNET_PREFLIGHT", stage, sum(p.numel() for p in model.parameters()), flush=True)
