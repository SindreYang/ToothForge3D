"""绕过 Shape VAE 的分层 FDG 几何预测实验。"""
import torch
from torch import nn
import torch.nn.functional as F
from src.attention_unet3d import AttentionUNet3D


class FDGSubdivision(nn.Module):
    """每个父体素预测八个子体素的特征与活跃概率。"""

    def __init__(self,width=32):
        super().__init__()
        self.expand=nn.Linear(width,8*width)
        self.position=nn.Linear(3,width)
        self.norm=nn.LayerNorm(width)
        self.refine=nn.Sequential(nn.Linear(width,width),nn.SiLU(),nn.Linear(width,width))
        self.occupancy=nn.Linear(width,1)
        nn.init.constant_(self.occupancy.bias,-1.)
        self.register_buffer("corners",torch.cartesian_prod(torch.arange(2),torch.arange(2),torch.arange(2)),persistent=False)

    def forward(self,coords,features,resolution):
        """扩展坐标为 [N*8,4]，顺序为 batch、X、Y、Z。"""
        xyz=coords[:,None,1:]*2+self.corners[None]
        batch=coords[:,None,:1].expand(-1,8,-1)
        child=torch.cat((batch,xyz),-1).reshape(-1,4)
        width=features.shape[-1]
        h=self.expand(features).reshape(-1,8,width)+features[:,None]
        h=h.reshape(-1,width)+self.position((child[:,1:].float()+.5)/resolution-.5)
        h=F.silu(self.norm(h));h=h+self.refine(h)
        return child,h,self.occupancy(h)[:,0].float()


class DirectFDG(nn.Module):
    """16³真实支撑上的空间特征直接细分至256³ FDG。

    训练时仅用真实父级支撑选择训练候选；推理时16³之外均来自模型。
    不使用 Shape VAE、不回归32维 Shape latent，不将真实偏移或交线作为输入。
    """

    resolutions=(32,64,128,256)

    def __init__(self):
        super().__init__()
        self.backbone=AttentionUNet3D("shape")
        self.subdivision=nn.ModuleList(FDGSubdivision() for _ in self.resolutions)
        self.geometry=nn.Linear(32,6)

    @staticmethod
    def get_keys(coords,resolution):
        """将批量 XYZ 坐标转换为无冲突整数索引。"""
        c=coords.long()
        return ((c[:,0]*resolution+c[:,1])*resolution+c[:,2])*resolution+c[:,3]

    @staticmethod
    def get_coords(keys,resolution):
        """从整数索引恢复批量 XYZ 坐标。"""
        return torch.stack((keys//resolution**3,keys//resolution**2%resolution,
                            keys//resolution%resolution,keys%resolution),dim=-1)

    def forward(self,cond,support_keys,targets=None):
        """返回多级占用监督及末级几何；推理仅传16³支撑。"""
        b=len(cond["jaw"])
        coords=self.get_coords(support_keys,16)
        support=torch.zeros(b,1,16,16,16,dtype=torch.bool,device=coords.device)
        support[coords[:,0],0,coords[:,1],coords[:,2],coords[:,3]]=True
        dense=self.backbone(cond,support)
        features=dense.permute(0,2,3,4,1)[coords[:,0],coords[:,1],coords[:,2],coords[:,3]]
        levels={}
        for resolution,layer in zip(self.resolutions,self.subdivision):
            # 异常扩张显式报错，不裁剪预测结果或替换真实结构。
            if len(coords)*8>2_000_000:raise RuntimeError("FDG candidate budget exceeded")
            child,h,logits=layer(coords,features,resolution)
            keys=self.get_keys(child,resolution)
            if targets is not None:
                truth=targets[resolution]
                loc=torch.searchsorted(truth,keys).clamp_max(len(truth)-1)
                active=truth[loc]==keys
                assert int(active.sum())==len(truth)
            else:
                active=logits>0
                loc=None
            levels[resolution]={"keys":keys,"logits":logits,"active":active,"target_index":loc}
            coords,features=child[active],h[active]
            if not len(coords):break
        geometry=self.geometry(features).float() if len(coords) else features.new_empty((0,6),dtype=torch.float32)
        # FDG QEF 偏移可超出体素范围，不能强行 sigmoid/clamp。
        return levels,coords,geometry[:,:3]+.5,geometry[:,3:]


if __name__=="__main__":
    torch.manual_seed(7);torch.set_num_threads(2)
    cond=dict(jaw=torch.tensor([0,1]),target_position=torch.tensor([6,14]),
              margin_line=torch.randn(2,128,3),jaw_points=torch.randn(2,128,6),
              jaw_labels=torch.randint(0,18,(2,128)),view_mask=torch.zeros(2,3,dtype=torch.bool))
    c=torch.tensor([[0,117,118,119],[0,118,118,119],[1,130,131,132]],dtype=torch.long)
    keys={r:torch.unique(DirectFDG.get_keys(torch.cat((c[:,:1],c[:,1:]//(256//r)),1),r),sorted=True)
          for r in (16,32,64,128,256)}
    model=DirectFDG()
    levels,coords,offsets,flags=model(cond,keys[16],keys)
    assert set(levels)=={32,64,128,256} and len(coords)==3 and offsets.shape==flags.shape==(3,3)
    assert torch.equal(DirectFDG.get_keys(coords,256).sort().values,keys[256])
    loss=offsets.square().mean()+flags.square().mean()+sum(x["logits"].square().mean() for x in levels.values())
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    model.eval()
    with torch.no_grad():model(cond,keys[16])
    print("DIRECT_FDG_PREFLIGHT",sum(p.numel() for p in model.parameters()),flush=True)
