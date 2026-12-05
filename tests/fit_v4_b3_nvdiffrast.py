"""B3 renderer-only contrast using TRELLIS.2's nvdiffrast rasterize/antialias.
Preserve orthographic cameras, B3 vertex normals, loss definitions and weights.
"""
import json,time
import torch
import torch.nn.functional as F
import nvdiffrast.torch as dr
from pytorch3d.structures import Meshes
from tests import fit_v4_b3_guided as b3

CTX=None
def render(v,f,cam,soft):
    global CTX
    if CTX is None:CTX=dr.RasterizeCudaContext(device=v.device)
    v=v.float().contiguous();f=f.int().contiguous()
    # PyTorch3D view frame has +X left, +Y up, +Z into the screen.
    # Convert orthographic view to OpenGL clip coordinates; raster rows are
    # bottom-up in nvdiffrast. Same camera bounds for GT and prediction.
    p=v[None]@cam.R.float()+cam.T.float()[:,None]
    x,y,z=p.unbind(-1)
    clip=torch.stack((-x/.65,y/.65,2*(z-.1)/4.9-1,torch.ones_like(z)),dim=-1).contiguous()
    normals=Meshes(verts=[v],faces=[f.long()]).verts_normals_packed()
    outs=[]
    for j in range(0,b3.VIEWS,4):
        c=clip[j:j+4].contiguous()
        rast,_=dr.rasterize(CTX,c,f,(b3.SIZE,b3.SIZE))
        valid=rast[...,3]>0
        alpha=dr.antialias(valid[...,None].float(),rast,c,f)[...,0]
        dep=dr.interpolate(z[j:j+4,:,None].contiguous(),rast,f)[0][...,0]
        n=dr.interpolate(normals[None].contiguous(),rast,f)[0]
        n=F.normalize(n,dim=-1,eps=1e-6)
        dep=torch.where(valid,dep,0.)
        n=torch.where(valid[...,None],n,0.)
        outs.append(tuple(torch.flip(a,(1,)) for a in (alpha,dep,n,valid)))
    return tuple(torch.cat([o[k] for o in outs]) for k in range(4))

def gate():
    # Compare one synthetic nonplanar tetrahedron under identical cameras.
    # A translated/perturbed prediction must produce nonzero gradients.
    v=torch.tensor([[-.17,-.14,-.12],[.2,-.12,-.07],[.01,.22,-.1],[.02,-.01,.25]],device="cuda")
    f=torch.tensor([[0,2,1],[0,1,3],[1,2,3],[2,0,3]],device="cuda",dtype=torch.long)
    cam=b3.cameras()
    with torch.no_grad():
        gt=render(v,f,cam,False)
        old=b3.render(v,f,cam,False)
        iou=float((gt[3]&old[3]).sum()/(gt[3]|old[3]).sum())
        assert iou>.95,("camera mismatch",iou)
        assert float(gt[0][gt[3]].mean())>.9
    p=(v+torch.tensor([.012,-.009,.006],device="cuda")).clone()
    p[0]+=.015;p.requires_grad_(True)
    result=render(p,f,cam,True)
    _,terms=b3.loss_views(result,gt)
    values={}
    for k,t in terms.items():
        g=torch.autograd.grad(t,p,retain_graph=True)[0]
        assert torch.isfinite(g).all() and g.abs().sum()>0,k
        values[k]=float(g.norm())
    print("B3_NV_GATE",json.dumps({"camera_iou":iou,"inside_alpha":float(gt[0][gt[3]].mean()),"gradients":values}),flush=True)

if __name__=="__main__":
    gate()
    b3.render=render
    b3.main(expected_gpu="L40S",renderer_label="nvdiffrast rasterize + antialias mask; matched B3 hard depth/vertex normals and losses",validate_mask=True)
