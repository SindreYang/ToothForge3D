"""V4 supervised condition-to-latent generator, independent of the frozen VAE."""
import torch
from torch import nn
from torch.nn import functional as F
from src.fdi_condition import FDIBlockModulation, build_shape_condition_encoder

ARCHITECTURE="v4_axial_latent512_8_256"
RESOLUTION=256
GRID=16
LATENT_DIM=32


class LatentBlock(nn.Module):
    def __init__(self,width,heads,axis):
        super().__init__()
        self.axis=axis
        self.fdi=FDIBlockModulation(width,512)
        self.self_norm=nn.LayerNorm(width)
        self.self_attention=nn.MultiheadAttention(width,heads,batch_first=True)
        self.cross_norm=nn.LayerNorm(width)
        self.condition_norm=nn.LayerNorm(512)
        self.cross_attention=nn.MultiheadAttention(width,heads,kdim=512,vdim=512,batch_first=True)
        self.ffn=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,4*width),
                               nn.GELU(approximate="tanh"),nn.Linear(4*width,width))

    def forward(self,x,condition,grid):
        x=self.fdi(x,condition["fdi_condition"],condition["fdi_enabled"])
        b,n,c=x.shape
        # Axial attention: each spatial axis has global coverage in three blocks.
        order=[0]+[a for a in (1,2,3) if a!=self.axis]+[self.axis,4]
        inv=[order.index(i) for i in range(5)]
        seq=self.self_norm(x).reshape(b,grid,grid,grid,c).permute(order)
        seq=seq.reshape(-1,grid,c)
        y,_=self.self_attention(seq,seq,seq,need_weights=False)
        x=x+y.reshape(b,grid,grid,grid,c).permute(inv).reshape(b,n,c)
        tokens=self.condition_norm(condition["tokens"])
        y,_=self.cross_attention(self.cross_norm(x),tokens,tokens,
                                 key_padding_mask=~condition["mask"].bool(),need_weights=False)
        x=x+y
        return x+self.ffn(x)


class LatentGenerator(nn.Module):
    """Fixed spatial queries; no reference coordinates are supplied to forward."""
    def __init__(self, *, width=512, depth=8, heads=8, image_dim=768,
                 dedicated_fdis=None, condition_encoder=None):
        super().__init__()
        self.grid=GRID
        self.condition_encoder=condition_encoder if condition_encoder is not None else build_shape_condition_encoder(
            image_dim=image_dim,dedicated_fdis=dedicated_fdis)
        xyz=torch.stack(torch.meshgrid(*[torch.arange(GRID)]*3,indexing="ij"),dim=-1).reshape(-1,3)
        self.register_buffer("xyz",xyz,persistent=False)
        p=(xyz.float()+.5)/GRID*2-1
        freq=torch.tensor([1,2,4,8],dtype=torch.float32)*torch.pi
        angle=p[...,None]*freq
        self.register_buffer("position",torch.cat((p,angle.sin().flatten(1),angle.cos().flatten(1)),dim=-1),
                             persistent=False)
        self.pos_projection=nn.Linear(27,width)
        self.global_projection=nn.Linear(512,width)
        self.blocks=nn.ModuleList(LatentBlock(width,heads,i%3+1) for i in range(depth))
        self.norm=nn.LayerNorm(width)
        self.structure=nn.Linear(width,1)
        self.latent=nn.Sequential(nn.Linear(width,512),nn.GELU(),nn.Linear(512,256),nn.GELU(),
                                  nn.Linear(256,128),nn.GELU(),nn.Linear(128,LATENT_DIM))

    def forward(self,batch):
        cond=self.condition_encoder(**batch)
        x=self.pos_projection(self.position)[None]+self.global_projection(cond["global_condition"])[:,None]
        for block in self.blocks:
            x=block(x,cond,self.grid)
        x=self.norm(x)
        return self.structure(x).squeeze(-1),self.latent(x)

    @torch.no_grad()
    def get_sparse(self,logits,features,mean,std,threshold=.5):
        if logits.shape!=(1,GRID**3) or features.shape!=(1,GRID**3,LATENT_DIM):
            raise ValueError("single-crown inference required")
        active=logits[0].float().sigmoid()>threshold
        if not active.any():
            raise RuntimeError("empty predicted sparse support")
        xyz=self.xyz[active].int()
        coords=torch.cat((torch.zeros_like(xyz[:,:1]),xyz),dim=-1)
        return coords,features[0,active].float()*std+mean


def make_targets(coords,feats):
    """Coordinate-aligned sparse target. Background values are not supervised."""
    coords=coords.long()
    if coords.ndim!=2 or coords.shape[1]!=4 or not len(coords) or (coords[:,0]!=0).any():
        raise ValueError("expected single-crown sparse coordinates")
    xyz=coords[:,1:]
    if ((xyz<0)|(xyz>=GRID)).any() or feats.shape!=(len(coords),LATENT_DIM):
        raise ValueError("invalid latent shape or coordinates")
    if len(torch.unique(xyz,dim=0))!=len(xyz) or not torch.isfinite(feats).all():
        raise ValueError("duplicate or nonfinite latent")
    index=(xyz[:,0]*GRID+xyz[:,1])*GRID+xyz[:,2]
    support=torch.zeros(GRID**3,device=coords.device,dtype=torch.bool)
    support[index]=True
    target=feats.new_zeros(GRID**3,LATENT_DIM)
    target[index]=feats
    return support[None],target[None]


def supervised_loss(logits,pred,support,target,mean,std):
    logits=logits.float();pred=pred.float();target=target.float()
    support=support.bool()
    if not support.any() or support.all():
        raise ValueError("expected both active and inactive spatial locations")
    # Balanced sparse support BCE; not solid occupancy.
    bce=.5*(F.softplus(-logits[support]).mean()+F.softplus(logits[~support]).mean())
    prob=logits.sigmoid()
    dice=1-(2*(prob*support).sum()+1)/(prob.sum()+support.sum()+1)
    normalized=(target[support]-mean)/std
    latent=F.smooth_l1_loss(pred[support],normalized,beta=.1)
    cosine=(1-F.cosine_similarity(pred[support],normalized,dim=-1,eps=1e-6)).mean()
    total=bce+.5*dice+latent+.1*cosine
    return total,{"support_bce":bce,"support_dice":dice,"latent":latent,"cosine":cosine}


@torch.no_grad()
def metrics(logits,pred,support,target,mean,std):
    positive=logits.float().sigmoid()>.5
    tp=(positive&support).sum().float()
    return {"support_iou":float(tp/(positive|support).sum().clamp_min(1)),
            "support_recall":float(tp/support.sum().clamp_min(1)),
            "support_precision":float(tp/positive.sum().clamp_min(1)),
            "latent_normalized_mae":float((pred.float()[support]-(target[support]-mean)/std).abs().mean()),
            "latent_raw_mae":float((pred.float()[support]*std+mean-target[support]).abs().mean())}
