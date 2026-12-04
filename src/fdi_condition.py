"""Strong FDI conditioning with explicit, checkpoint-level dedicated scope."""
import torch
from torch import nn


class FDICondition(nn.Module):
    """None = universal FDI on; explicit dedicated_fdis = FDI embeddings off.

    FDI remains required as routing metadata. Scope is immutable for a model.
    The separate point labels and relative-position encoding remain available.
    """
    def __init__(self, width=512, *, dedicated_fdis=None):
        super().__init__()
        self.width = width
        self.dedicated_fdis = None if dedicated_fdis is None else tuple(sorted(set(dedicated_fdis)))
        if self.dedicated_fdis is not None:
            if not self.dedicated_fdis or any(
                type(f) is not int or f//10 not in (1,2,3,4) or not 1<=f%10<=8
                for f in self.dedicated_fdis):
                raise ValueError("invalid dedicated permanent FDI scope")
        self.exact = nn.Embedding(32,width)
        self.arch = nn.Embedding(2,width)
        self.quadrant = nn.Embedding(4,width)
        self.ordinal = nn.Embedding(8,width)
        self.kind = nn.Embedding(4,width)
        self.fusion = nn.Sequential(nn.Linear(5*width,width),nn.LayerNorm(width),nn.SiLU(),
                                    nn.Linear(width,width))

    def get_extra_state(self):
        return {"dedicated_fdis": self.dedicated_fdis, "width": self.width}

    def set_extra_state(self, state):
        if state != self.get_extra_state():
            raise ValueError("FDI checkpoint scope or width mismatch")

    @staticmethod
    def get_fdi(jaw, position):
        if jaw.ndim!=1 or position.shape!=jaw.shape:
            raise ValueError("jaw and position must be [B]")
        if jaw.dtype!=torch.long or position.dtype!=torch.long:
            raise ValueError("jaw and position must be integer tensors")
        if ((jaw<0)|(jaw>1)|(position<1)|(position>16)).any():
            raise ValueError("invalid jaw or target_position")
        quadrant=jaw*2+(position-1)//8
        ordinal=(position-1)%8
        return (quadrant+1)*10+ordinal+1

    def forward(self,jaw,position):
        fdi=self.get_fdi(jaw,position)
        if self.dedicated_fdis is not None:
            allowed=torch.tensor(self.dedicated_fdis,device=fdi.device)
            if not torch.isin(fdi,allowed).all():
                raise ValueError("FDI outside dedicated model scope")
            return (self.exact.weight.new_zeros(len(fdi),self.width),
                    torch.zeros_like(fdi,dtype=torch.bool))
        quadrant=fdi//10-1
        ordinal=fdi%10-1
        kind=torch.where(ordinal<2,0,torch.where(ordinal==2,1,torch.where(ordinal<5,2,3)))
        exact=self.exact(quadrant*8+ordinal)
        token=exact+self.fusion(torch.cat((exact,self.arch(jaw),self.quadrant(quadrant),
                                          self.ordinal(ordinal),self.kind(kind)),dim=-1))
        return token,torch.ones_like(fdi,dtype=torch.bool)


class FDIBlockModulation(nn.Module):
    """Independent residual FDI injection for a future latent Transformer block."""
    def __init__(self, width=512, fdi_width=512):
        super().__init__()
        self.norm=nn.LayerNorm(width)
        self.project=nn.Linear(fdi_width,2*width)
        nn.init.normal_(self.project.weight,std=.01)
        nn.init.zeros_(self.project.bias)

    def forward(self, hidden, condition, enabled):
        gamma,beta=self.project(condition).chunk(2,dim=-1)
        residual=.1*torch.tanh(gamma[:,None])*self.norm(hidden)+beta[:,None]
        return hidden+torch.where(enabled[:,None,None],residual,torch.zeros_like(residual))


def build_shape_condition_encoder(*, image_dim, margin_points=128, dedicated_fdis=None):
    """V4 condition encoder; both modes keep geometry and neighboring context."""
    from src.model import MCDGConditionEncoder
    from src.encoder_wide_fdg_v2 import EncoderOnlyPTv3V2
    return MCDGConditionEncoder(
        image_dim=image_dim, hidden_dim=512, point_dim=256, num_heads=8,
        margin_points=margin_points, view_tokens=4, jaw_tokens=64,
        point_encoder=EncoderOnlyPTv3V2(),
        target_condition=FDICondition(512, dedicated_fdis=dedicated_fdis),
    )
