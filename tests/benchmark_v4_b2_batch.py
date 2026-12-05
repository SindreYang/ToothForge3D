"""B2 batch capacity benchmark on repeated same-case conditions.
Hard support/subdivision/intersection decisions remain discrete; the original
B structural losses supervise those decisions. All 16 views each optimizer step.
"""
import json,os,random,math,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pytorch3d.structures import Meshes
from pytorch3d.renderer import FoVOrthographicCameras,look_at_view_transform,MeshRasterizer,RasterizationSettings
from pytorch3d.renderer.blending import BlendParams,softmax_rgb_blend,sigmoid_alpha_blend
from pytorch3d.ops import interpolate_face_attributes
from src.v4_latent import LatentGenerator,RESOLUTION,metrics
from src.v4_direct_geometry import patch_frozen_flex_gemm
from src.trellis_shape_vae import OfficialShapeVAE,load_official_shape_model,DECODER_NAME
from tests.prepare_v4_full50_cache import get_paths,save_json
from tests.audit_trellis_shape_vae import write_ply
from tests.pilot_v4_d_watertight import evaluate
from tests.train_v4_bc50 import get_batch,geometry_batch,support_loss,save_checkpoint

SIZE=256
VIEWS=16
SIGMA=1e-4

def cameras():
    i=torch.arange(VIEWS,device="cuda",dtype=torch.float32)
    z=1-2*(i+.5)/VIEWS
    a=i*math.pi*(3-math.sqrt(5))
    r=(1-z*z).sqrt()
    eye=2.5*torch.stack((r*a.cos(),r*a.sin(),z),dim=-1)
    R,T=look_at_view_transform(eye=eye,at=((0.,0.,0.),),up=((0.,0.,1.),),device="cuda")
    # fixed condition-frame scale; reference never determines camera bounds
    return FoVOrthographicCameras(device="cuda",R=R,T=T,min_x=-.65,max_x=.65,min_y=-.65,max_y=.65,znear=.1,zfar=5.)

# Benchmark-only: preserve all sixteen views and the loss definition.
CHUNK=int(os.environ.get("TF_VIEW_CHUNK","16"))
ORIGINAL=os.environ.get("TF_RENDER_ORIGINAL","0")=="1"
assert CHUNK in (4,8,16)

def render(v,f,cam,soft):
    meshes=Meshes(verts=[v.float()],faces=[f.long()])
    attrs=meshes.verts_normals_packed()[meshes.faces_packed()]
    outputs=[]
    for j in range(0,VIEWS,CHUNK):
        n=min(CHUNK,VIEWS-j)
        raster=MeshRasterizer(cameras=cam[list(range(j,j+n))],raster_settings=RasterizationSettings(
            image_size=SIZE,blur_radius=math.log(1/SIGMA-1)*SIGMA if soft else 0.,
            faces_per_pixel=8 if soft else 1,bin_size=None,
            max_faces_per_bin=200000 if ORIGINAL else None,
            perspective_correct=False,cull_backfaces=False))
        batch=meshes.extend(n);frag=raster(batch)
        fa=batch.verts_normals_packed()[batch.faces_packed()] if ORIGINAL else attrs.repeat(n,1,1)
        valid=(frag.pix_to_face[...,0]>=0)&(frag.bary_coords[...,0,:].min(-1).values>=-1e-6)&(frag.dists[...,0]<=0)
        # Only the nearest visible face contributes to depth and normal.
        # All eight rasterized fragments are still used by soft silhouette.
        if ORIGINAL:
            norm=interpolate_face_attributes(frag.pix_to_face,frag.bary_coords,fa)[...,0,:]
        else:
            norm=interpolate_face_attributes(frag.pix_to_face[...,:1].contiguous(),frag.bary_coords[...,:1,:].contiguous(),fa)[...,0,:]
        norm=F.normalize(norm,dim=-1,eps=1e-6)
        dep=torch.where(valid,frag.zbuf[...,0],0.)
        norm=torch.where(valid[...,None],norm,0.)
        alpha=sigmoid_alpha_blend(torch.zeros_like(frag.bary_coords),frag,BlendParams(sigma=SIGMA))[...,3] if soft else valid.float()
        outputs.append((alpha,dep,norm,valid))
    return tuple(torch.cat([x[k] for x in outputs]) for k in range(4))

def loss_views(pred,gt):
    a,d,n,m=pred;ga,gd,gn,gm=gt
    mask=F.l1_loss(a,ga)
    both=m&gm
    if not both.any():raise RuntimeError("no overlapping rendered surface")
    depth=F.smooth_l1_loss(d[both],gd[both],beta=.01)
    # Official O-Voxel raw winding may be inconsistent. Compare unsigned
    # normal direction to avoid contradictory orientation targets.
    normal=(1-(n[both]*gn[both]).sum(-1).abs().clamp(max=1)).mean()
    return mask+10*depth+normal,{"view_mask":mask,"view_depth":depth,"view_normal":normal}

def free_mesh(model,decoder,logits,pred,mean,std,index):
    from trellis2.modules.sparse import SparseTensor
    from trellis2.models.sc_vaes.sparse_unet_vae import SparseUnetVaeDecoder
    from o_voxel.convert import flexible_dual_grid_to_mesh
    active=logits[index].detach().float()>0
    assert active.any(),"empty predicted support"
    xyz=model.xyz[active].int()
    coords=torch.cat((torch.zeros_like(xyz[:,:1]),xyz),dim=1)
    z=SparseTensor((pred[index,active].float()*std+mean).contiguous(),coords.contiguous())
    with torch.autocast(device_type="cuda",enabled=False):
        h=SparseUnetVaeDecoder.forward(decoder,z)
        if isinstance(h,tuple):h=h[0]
        x=h.feats.float()
        offsets=(1+2*decoder.voxel_margin)*x[:,:3].sigmoid()-decoder.voxel_margin
        flags=x[:,3:6].detach()>0
        v,f=flexible_dual_grid_to_mesh(h.coords[:,1:].contiguous(),offsets,flags,
            F.softplus(x[:,6:7]).clamp_min(1e-6),aabb=[[-.5]*3,[.5]*3],grid_size=RESOLUTION,train=True)
        assert f.numel()>0 and torch.isfinite(v).all(),"empty/nonfinite free mesh"
        used,inv=torch.unique(f.reshape(-1).long(),sorted=True,return_inverse=True)
        return v[used],inv.reshape(-1,3)

def images(folder,values):
    a,d,n,m=[x.detach().cpu().numpy() for x in values]
    folder.mkdir(parents=True,exist_ok=True)
    for i in range(VIEWS):
        Image.fromarray((a[i].clip(0,1)*255).astype(np.uint8)).save(folder/f"{i:02d}_mask.png")
        Image.fromarray(np.where(m[i],np.clip(d[i]/5,0,1)*65535,0).astype(np.uint16)).save(folder/f"{i:02d}_depth.png")
        Image.fromarray(np.where(m[i,...,None],(n[i].clip(-1,1)+1)*127.5,0).astype(np.uint8)).save(folder/f"{i:02d}_normal.png")

def main():
    root,digest,rows,unique=get_paths()
    project=Path(os.environ["TF_PROJECT"]);out=Path(os.environ["TF_RESULTS"]);out.mkdir(parents=True,exist_ok=True)
    assert torch.cuda.device_count()==1 and os.environ["TF_GPU_NAME"] in torch.cuda.get_device_name(0)
    steps=40;warmup=8;mode="views"
    batch_size=int(os.environ["TF_BATCH_SIZE"])
    assert batch_size in (4,8,16,32)
    rendered=batch_size//4
    assert CHUNK==16 and not ORIGINAL
    assert mode in ("baseline","views")
    report={"phase":"init","mode":mode,"steps":steps,"views":VIEWS,"size":SIZE,"history":[],"complete":False,"errors":[]}
    def save():save_json(out/"report.json",report)
    save()
    row=next(r for r in rows if r["split"]=="train" and r["slot"]==0)
    same=[r for r in rows if r["split"]=="train" and r["cache_key"]==row["cache_key"]][:4]
    assert len(same)==4
    with np.load(row["target"],allow_pickle=False) as t:v=t["vertices"];f=t["faces"];m=t["margin_line"]
    with np.load(root/(row["cache_key"]+".npz"),allow_pickle=False) as t:
        fdg={k:t[k] for k in ("coords","dual_offsets","intersected","center_mm","scale_mm","resolution")}
        xyz=t["latent_coords"][:,1:].astype(np.int64)
        fdg["index"]=(xyz[:,0]*16+xyz[:,1])*16+xyz[:,2];fdg["latent"]=t["latent"]
    targets={row["cache_key"]:fdg};conditions=[]
    for r in same:
        with np.load(r["file"],allow_pickle=False) as z:
            conditions.append((z["jaw_points"],z["jaw_labels"],z["margin_line"],int(z["jaw"]),int(z["target_position"])))
    state=torch.load(project/"outputs/regression/runs/v4-full50-geometry-47378099734/best.pt",map_location="cpu",weights_only=False)
    assert state["contract"]["manifest_sha256"]==digest
    mean=state["latent_mean"].cuda().float();std=state["latent_std"].cuda().float()
    random.seed(20261205);np.random.seed(20261205);torch.manual_seed(20261205);torch.cuda.manual_seed_all(20261205)
    model=LatentGenerator().cuda();model.load_state_dict(state["model"],strict=True);del state
    point=model.condition_encoder.point_encoder;original=point.forward
    def fp32_points(x,p):
        with torch.autocast(device_type="cuda",enabled=False):return original(x.float(),p.float())
    point.forward=fp32_points
    decoder=load_official_shape_model(DECODER_NAME,cache_dir=os.environ.get("HF_HOME")).cuda().eval().requires_grad_(False)
    decoder.set_resolution(RESOLUTION);vae=OfficialShapeVAE(torch.nn.Identity(),decoder)
    patch_frozen_flex_gemm()
    for block in decoder.modules():
        if hasattr(block,"use_checkpoint"):block.use_checkpoint=False
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=.01,fused=True)
    torch.set_float32_matmul_precision("high")
    batch,support,target,ts=get_batch(same,conditions,targets,np.arange(batch_size)%4)
    center=torch.as_tensor(fdg["center_mm"],device="cuda",dtype=torch.float32);scale=float(fdg["scale_mm"])
    rv=(torch.as_tensor(v,device="cuda",dtype=torch.float32)-center)/scale
    rf=torch.as_tensor(f,device="cuda",dtype=torch.long)
    cam=cameras()
    with torch.no_grad():gt=render(rv,rf,cam,False)
    report.update(gpu=torch.cuda.get_device_name(0),chunk=CHUNK,original=ORIGINAL,batch=batch_size,rendered_conditions_per_step=rendered)
    report.update(phase="train",source_index=row["source_index"],manifest_sha256=digest,normal_orientation="unsigned cosine, common object frame",view_scope="all 16 on one rotating condition per group of four; repeated same-case conditions for capacity only; free discrete topology")
    timings=[];losses=[]
    # Verify optimized renderer outputs and vertex gradients against original
    # renderer on exactly the same predicted mesh before timing.
    model.eval()
    with torch.no_grad(),torch.autocast(device_type="cuda",dtype=torch.bfloat16):l,p=model(batch)
    with torch.no_grad():vv,ff=free_mesh(model,decoder,l,p,mean,std,0)
    import tests.fit_v4_b2_views as baseline
    vals=[];gradients=[]
    for renderer in (baseline.render,render):
        q=vv.detach().clone().requires_grad_(True)
        y=renderer(q,ff,cam,True)
        value,parts=loss_views(y,gt)
        g=torch.autograd.grad(value,q)[0]
        assert torch.isfinite(g).all() and g.abs().sum()>0
        vals.append([float(x.detach()) for x in parts.values()]);gradients.append(g.detach())
        del q,y,value,parts,g
    torch.testing.assert_close(torch.tensor(vals[0]),torch.tensor(vals[1]),rtol=.005,atol=1e-5)
    torch.testing.assert_close(gradients[0],gradients[1],rtol=.03,atol=3e-4)
    report["renderer_equivalence"]={"original":vals[0],"candidate":vals[1],"gradient_max_abs":float((gradients[0]-gradients[1]).abs().max())}
    del vv,ff,l,p,gradients
    torch.cuda.empty_cache()
    for step in range(1,steps+1):
        torch.cuda.synchronize()
        if step==warmup+1:torch.cuda.reset_peak_memory_stats()
        started=time.perf_counter()
        model.train();opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda",dtype=torch.bfloat16):logits,pred=model(batch)
        base,terms=support_loss(logits,support)
        geo,parts=geometry_batch(decoder,pred,mean,std,ts,support)
        loss=base+geo;terms.update(parts)
        if mode=="views":
            view_terms=[]
            for group in range(rendered):
                index=group*4+(step-1)%4
                vv,ff=free_mesh(model,decoder,logits,pred,mean,std,index)
                imgs=render(vv,ff,cam,True)
                _,parts=loss_views(imgs,gt)
                view_terms.append(parts)
            vt={name:torch.stack([p[name] for p in view_terms]).mean() for name in view_terms[0]}
            view=vt["view_mask"]+10*vt["view_depth"]+vt["view_normal"]
            loss=loss+view;terms.update(vt)
            if step==1:
                grads={}
                for name,term in vt.items():
                    g=torch.autograd.grad(term,pred,retain_graph=True)[0]
                    assert torch.isfinite(g).all() and g.abs().sum()>0,f"no finite gradient: {name}"
                    grads[name]=float(g.float().norm());del g
                report["view_gradient_norms"]=grads
                print("B2_VIEW_GRADIENT_OK",json.dumps(grads),flush=True)
        assert torch.isfinite(loss)
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-started
        if step>warmup:timings.append(elapsed);losses.append(float(loss.detach()))
        report["latest"]={"step":step,"seconds":elapsed,"loss":float(loss.detach())};save()
    seconds=float(np.mean(timings))
    report.update(complete=True,phase="complete",mean_step_seconds=seconds,
                  samples_per_second=batch_size/seconds,views_per_second=VIEWS*rendered/seconds,
                  warmup_steps=warmup,measured_steps=len(timings),p50_step_seconds=float(np.median(timings)),
                  p95_step_seconds=float(np.quantile(timings,.95)),peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                  peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                  total_mib=torch.cuda.get_device_properties(0).total_memory/2**20,
                  mean_loss=float(np.mean(losses)))
    save()
    print("B2_SPEED_RESULT",json.dumps({k:v for k,v in report.items() if k!="history"}),flush=True)

if __name__=="__main__":main()
