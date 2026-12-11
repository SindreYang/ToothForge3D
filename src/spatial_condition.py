"""轻量空间条件编码器：固定空间分区、逐点颈缘特征，不使用 PTv3。"""
import torch
from torch import nn
import torch.nn.functional as F


class SpatialConditionEncoder(nn.Module):
    """以输入颈缘确定的 FDG 坐标框编码真实条件。

    不使用目标冠尺寸、目标网格或预训练参数；牙弓点按固定 4³ 空间分区
    聚合，保留分区中心、点坐标均值/标准差、法线、标签分布和密度。
    保留原条件的 128 颈缘 token、64 牙弓 token 和 512 维输出契约。

    Args:
        padding_ratio: 与 FDGConfig 一致的空间留白比例。
    """

    def __init__(self, padding_ratio: float = 0.08):
        super().__init__()
        self.padding_ratio = padding_ratio
        self.fdi = nn.Sequential(nn.Linear(32, 128), nn.SiLU(), nn.Linear(128, 512))
        self.margin = nn.Sequential(nn.Linear(11, 128), nn.SiLU(), nn.Linear(128, 512))
        # 3 bin center + 3 mean xyz + 3 std xyz + 3 normal + 18 labels + 1 density
        self.jaw = nn.Sequential(nn.Linear(31, 128), nn.SiLU(), nn.Linear(128, 512))
        self.frame = nn.Sequential(nn.Linear(7, 128), nn.SiLU(), nn.Linear(128, 512))
        self.global_projection = nn.Sequential(nn.Linear(2048, 128), nn.SiLU(), nn.Linear(128, 512))
        grid = torch.cartesian_prod(torch.arange(4), torch.arange(4), torch.arange(4))
        self.register_buffer("bin_centers", (grid.float() + 0.5) / 4 - 0.5, persistent=False)

    def forward(self, *, view_features, jaw, target_position, margin_line,
                jaw_points, jaw_labels, view_mask=None):
        """编码当前病例的牙位、颈缘线及真实牙弓。

        Args:
            view_features: 未使用的原始视图占位输入。
            jaw: [B]，上颌0、下颌1。
            target_position: [B]，同颌1～16编码。
            margin_line: [B,128,3]，局部毫米坐标。
            jaw_points: [B,N,6]，局部坐标与法线。
            jaw_labels: [B,N]，同颌牙位标签0～17。
            view_mask: 原始视图掩码，当前实验要求全部缺失。

        Returns:
            dict: tokens、mask 与 global_condition，与原 Flow 输入一致。
        """
        b = len(jaw)
        if margin_line.shape != (b, 128, 3) or jaw_points.ndim != 3 or jaw_points.shape[0] != b or jaw_points.shape[-1] != 6:
            raise ValueError("invalid input geometry")
        if jaw_labels.shape != jaw_points.shape[:2] or jaw_points.shape[1] == 0:
            raise ValueError("invalid jaw labels")
        if view_mask is None or bool(view_mask.any()):
            raise ValueError("comparison requires the original missing-view input")
        if bool(((jaw < 0) | (jaw > 1) | (target_position < 1) | (target_position > 16)).any()):
            raise ValueError("invalid FDI")
        labels = jaw_labels.long()
        if bool(((labels < 0) | (labels > 17)).any()):
            raise ValueError("invalid jaw label")
        # 聚合使用 FP32，避免 BF16 大量点相加的精度损失。
        with torch.autocast(device_type=margin_line.device.type, enabled=False):
            line = margin_line.float()
            points = jaw_points.float()
            center = line.mean(1)
            span = line.amax(1) - line.amin(1)
            scale = 2 * (1.4 * span.amax(1)).clamp_min(10.) / (1 - 2 * self.padding_ratio)
            xyz = (points[..., :3] - center[:, None]) / scale[:, None, None]
            line_xyz = (line - center[:, None]) / scale[:, None, None]
            next_line = line.roll(-1, 1)
            segment = torch.linalg.vector_norm(next_line - line, dim=-1)
            arc = (segment.cumsum(1) - segment) / segment.sum(1, keepdim=True).clamp_min(1e-6)
            tangent = F.normalize(next_line - line.roll(1, 1), dim=-1, eps=1e-8)
            margin_features = torch.cat((line_xyz, line / 10., tangent, arc[..., None], segment[..., None] / 10.), -1)
            bins = ((xyz + .5) * 4).floor().long().clamp(0, 3)
            ids = bins[..., 0] * 16 + bins[..., 1] * 4 + bins[..., 2]
            membership = F.one_hot(ids, 64).transpose(1, 2).float()
            counts = membership.sum(-1, keepdim=True)
            # 保留同颌牙位分布；目标牙位另有明确 token。
            features = torch.cat((xyz, xyz.square(), points[..., 3:], F.one_hot(labels, 18).float()), -1)
            avg = torch.bmm(membership, features) / counts.clamp_min(1)
            std = (avg[..., 3:6] - avg[..., :3].square()).clamp_min(0).sqrt()
            jaw_features = torch.cat((self.bin_centers[None].expand(b, -1, -1),
                                      avg[..., :3], std, avg[..., 6:],
                                      torch.log1p(counts) / 10.), -1)
            frame_features = torch.cat((center / 10., span / 10., scale[:, None] / 10.), -1)
            fdi = F.one_hot(jaw.long() * 16 + target_position.long() - 1, 32).float()
            jaw_mask = counts[..., 0] > 0
        target_token = self.fdi(fdi)
        margin_tokens = self.margin(margin_features)
        jaw_tokens = self.jaw(jaw_features) * jaw_mask[..., None]
        frame_token = self.frame(frame_features)
        jaw_global = jaw_tokens.sum(1) / jaw_mask.sum(1, keepdim=True).clamp_min(1)
        global_condition = self.global_projection(torch.cat((target_token, frame_token, margin_tokens.mean(1), jaw_global), -1)) + target_token
        # 保持原 token 数和缺失视图占位，不同时改变注意力序列长度。
        views = margin_tokens.new_zeros(b, 12, 512)
        tokens = torch.cat((views, target_token[:, None], frame_token[:, None], margin_tokens, jaw_tokens), 1)
        mask = torch.cat((torch.zeros(b, 12, dtype=torch.bool, device=jaw.device),
                          torch.ones(b, 130, dtype=torch.bool, device=jaw.device), jaw_mask), 1)
        return {"tokens": tokens, "mask": mask, "global_condition": global_condition}


if __name__ == "__main__":
    torch.manual_seed(7)
    model = SpatialConditionEncoder()
    b, n = 2, 1024
    args = dict(view_features=torch.zeros(b, 3, 4, 768),
                view_mask=torch.zeros(b, 3, dtype=torch.bool),
                jaw=torch.tensor([0, 1]), target_position=torch.tensor([6, 14]),
                margin_line=torch.randn(b, 128, 3), jaw_points=torch.randn(b, n, 6),
                jaw_labels=torch.randint(0, 18, (b, n)))
    result = model(**args)
    assert result["tokens"].shape == (b, 206, 512)
    assert result["mask"].shape == (b, 206)
    assert result["global_condition"].shape == (b, 512)
    assert torch.isfinite(result["tokens"]).all()
    perm = torch.randperm(n)
    permuted = model(**{**args, "jaw_points": args["jaw_points"][:, perm], "jaw_labels": args["jaw_labels"][:, perm]})
    assert torch.allclose(result["tokens"], permuted["tokens"], atol=1e-5, rtol=1e-5)
    (result["tokens"].square().mean() + result["global_condition"].square().mean()).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    print("SPATIAL_CONDITION_PREFLIGHT", sum(p.numel() for p in model.parameters()), flush=True)
