"""Read-only diagnostic of dense FDG soft silhouettes, no optimizer or checkpoint writes."""
import os,json,math,time
from pathlib import Path
import numpy as np
import torch
from pytorch3d.structures import Meshes
from pytorch3d.renderer import MeshRasterizer,RasterizationSettings
from pytorch3d.renderer.blending import sigmoid_alpha_blend,BlendParams
from o_voxel.convert import flexible_dual_grid_to_mesh
from tests.prepare_v4_full50_cache import get_paths,save_json
from tests.fit_v4_b3_guided import cameras,SIZE,RESOLUTION

def main():
    assert torch.cuda.device_count()==1 and "L40S" in torch.cuda.get_device_name(0)
    root,digest,rows,_=get_paths()
    row=next(r for r in rows if r["split"]=="train" and r["slot"]==0)
    with np.load(row["target"],allow_pickle=False) as t:
        refv,reff=t["vertices"],t["faces"]
    with np.load(root/(row["cache_key"]+".npz"),allow_pickle=False) as t:
        xyz=torch.as_tensor(t["coords"],device="cuda",dtype=torch.int32)
        off=torch.as_tensor(t["dual_offsets"],device="cuda",dtype=torch.float32)
        flags=torch.as_tensor(t["intersected"],device="cuda",dtype=torch.bool)
        center=torch.as_tensor(t["center_mm"],device="cuda",dtype=torch.float32)
        scale=float(t["scale_mm"])
    cam=cameras()[[0,4,8,12]]
    rv=(torch.as_tensor(refv,device="cuda",dtype=torch.float32)-center)/scale
    rf=torch.as_tensor(reff,device="cuda",dtype=torch.long)
    meshes={"reference":(rv,rf)}
    for train in (False,True):
        v,f=flexible_dual_grid_to_mesh(xyz,off,flags,torch.ones_like(off[:,:1]),aabb=[[-.5]*3,[.5]*3],grid_size=RESOLUTION,train=train)
        meshes["fdg4" if train else "fdg2"]=(v,f.long())
    out=Path(os.environ["TF_RESULTS"]);out.mkdir(parents=True,exist_ok=True)
    report={"manifest_sha256":digest,"device":torch.cuda.get_device_name(0),"results":[]}
    def raster(mesh,blur,k,clip,bin_size):
        return MeshRasterizer(cameras=cam,raster_settings=RasterizationSettings(image_size=SIZE,
            blur_radius=blur,faces_per_pixel=k,bin_size=bin_size,max_faces_per_bin=200000,
            perspective_correct=False,clip_barycentric_coords=clip,cull_backfaces=False))(mesh)
    for name,(v,f) in meshes.items():
        hard=raster(Meshes(verts=[v],faces=[f]).extend(4),0.,1,False,None)
        inside=hard.pix_to_face[...,0]>=0
        assert inside.any(),name
        for sigma,k,clip,bin_size in [(1e-4,8,True,None),(1e-4,8,False,None),
              (1e-4,32,False,None),(1e-5,8,False,None),(1e-6,8,False,None),
              (1e-4,8,False,16),(1e-4,8,False,32)]:
            vv=v.detach().clone().requires_grad_(True)
            mesh=Meshes(verts=[vv],faces=[f]).extend(4)
            blur=math.log(1/sigma-1)*sigma
            start=time.perf_counter()
            frag=raster(mesh,blur,k,clip,bin_size)
            valid=frag.pix_to_face>=0
            alpha=sigmoid_alpha_blend(torch.zeros_like(frag.bary_coords),frag,BlendParams(sigma=sigma))[...,3]
            manual=1-torch.prod(torch.where(valid,torch.sigmoid(frag.dists/sigma),1.),dim=-1)
            grad=torch.autograd.grad(torch.nn.functional.l1_loss(alpha,inside.float()),vv)[0]
            torch.cuda.synchronize()
            d={"mesh":name,"faces":len(f),"sigma":sigma,"k":k,"clip":clip,"bin_size":bin_size,
               "hard_pixels":int(inside.sum()),"soft_sum":float(alpha.detach().sum()),
               "inside_alpha_mean":float(alpha.detach()[inside].mean()),
               "soft_coverage":float((valid.any(-1)&inside).sum()/inside.sum()),
               "inside_negative_fragment_rate":float(((valid&(frag.dists<=0)).any(-1)&inside).sum()/inside.sum()),
               "manual_alpha_max_abs":float((manual-alpha).detach().abs().max()),
               "gradient_norm":float(grad.norm()),"gradient_finite":bool(torch.isfinite(grad).all()),
               "seconds":time.perf_counter()-start}
            report["results"].append(d);save_json(out/"report.json",report)
            print("B3_MASK_AUDIT",json.dumps(d),flush=True)
            del grad,frag,alpha,manual,mesh,vv
    report["complete"]=True;save_json(out/"report.json",report)

if __name__=="__main__":main()
