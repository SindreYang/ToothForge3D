"""B5-C/D: shared axial Transformer + lightweight local 3D feature fusion."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from src.v4_latent import LatentGenerator, LatentBlock, GRID, LATENT_DIM

class LocalBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(8, channels),
            nn.Conv3d(channels, channels, 3, padding=1, groups=channels),
            nn.GELU(),
            nn.Conv3d(channels, channels, 1),
        )
    def forward(self, x):
        return x + self.net(x)

class HybridGenerator(LatentGenerator):
    def __init__(self, mode):
        super().__init__()
        assert mode in ("c", "d")
        self.mode = mode
        self.local = nn.Sequential(nn.Conv3d(512, 128, 1), *[LocalBlock(128) for _ in range(3)], nn.Conv3d(128, 512, 1))
        self.local_norm = nn.LayerNorm(512)
        self.mix_logit = nn.Parameter(torch.full((512,), math.log(.7 / .3)))
        # Shared C/D condition backbone; D has a separate time-conditioned velocity head.
        if mode == "d":
            self.flow_condition = nn.Linear(512, 256)
            self.flow_input = nn.Linear(LATENT_DIM, 256)
            self.flow_time = nn.Sequential(nn.Linear(65, 256), nn.SiLU(), nn.Linear(256, 256))
            self.flow_blocks = nn.ModuleList(LatentBlock(256, 8, i % 3 + 1) for i in range(4))
            self.flow_norm = nn.LayerNorm(256)
            self.flow_output = nn.Linear(256, LATENT_DIM)
            # Direct head is unused in D and must not enter its optimizer.
            self.latent.requires_grad_(False)
    def _block(self, block, x, cond):
        if self.training and torch.is_grad_enabled():
            return checkpoint(lambda h: block(h, cond, self.grid), x, use_reentrant=False)
        return block(x, cond, self.grid)
    def encode(self, batch):
        cond = self.condition_encoder(**batch)
        x = self.pos_projection(self.position)[None] + self.global_projection(cond["global_condition"])[:, None]
        for block in self.blocks[:4]:
            x = self._block(block, x, cond)
        seed = x
        for block in self.blocks[4:]:
            x = self._block(block, x, cond)
        local = seed.transpose(1, 2).reshape(-1, 512, GRID, GRID, GRID)
        local = self.local(local).flatten(2).transpose(1, 2)
        # Both branches share feature scale, then convex per-channel fusion.
        local = self.local_norm(seed + local)
        x = self.norm(x)
        alpha = self.mix_logit.sigmoid().to(x.dtype)
        fused = alpha * x + (1 - alpha) * local
        return self.structure(fused).squeeze(-1), fused, cond
    def velocity(self, z, t, fused, cond):
        freq = torch.arange(1, 33, device=t.device, dtype=torch.float32) * math.pi
        phase = t[:, None].float() * freq[None]
        emb = self.flow_time(torch.cat((t[:, None], phase.sin(), phase.cos()), -1))
        h = self.flow_input(z) + self.flow_condition(fused) + emb[:, None]
        for block in self.flow_blocks:
            h = self._block(block, h, cond)
        return self.flow_output(self.flow_norm(h))
    @torch.no_grad()
    def sample(self, fused, cond, noise, steps=8):
        z = noise.float()
        for i in range(steps):
            t = torch.full((len(z),), i / steps, device=z.device)
            z = z + self.velocity(z, t, fused, cond).float() / steps
        return z

def distribution_loss(pred, target, support):
    # Per-crown masked moments: avoid matching statistics across unrelated crowns.
    terms = []
    for p, q, m in zip(pred.float(), target.float(), support, strict=True):
        p, q = p[m], q[m]
        assert len(p) > 1
        mp, mq = p.mean(0), q.mean(0)
        pc, qc = p - mp, q - mq
        cp = pc.T @ pc / (len(p) - 1)
        cq = qc.T @ qc / (len(q) - 1)
        terms.append(torch.stack((
            F.smooth_l1_loss(mp, mq, beta=.1),
            F.smooth_l1_loss((cp.diag()+1e-6).sqrt(), (cq.diag()+1e-6).sqrt(), beta=.1),
            F.smooth_l1_loss(cp, cq, beta=.1),
        )))
    return torch.stack(terms).mean(0)
