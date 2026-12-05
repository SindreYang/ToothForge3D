"""B2: differentiable view supervision on freely predicted sparse geometry.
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
from tests.benchmark_v4_b2_batch import render as render_fast, CHUNK, ORIGINAL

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

def render(v,f,cam,soft):
    # Four views per chunk keeps rasterizer memory bounded. Normal colors
    # are interpolated signed vectors in the common object frame, no lighting.
    meshes=Meshes(verts=[v.float()],faces=[f.long()])
    normals=meshes.verts_normals_packed()
    attrs=normals[meshes.faces_packed()]
    outputs=[]
    for j in range(0,VIEWS,4):
        n=min(4,VIEWS-j)
        raster=MeshRasterizer(cameras=cam[list(range(j,j+n))],raster_settings=RasterizationSettings(
            image_size=SIZE,blur_radius=math.log(1/SIGMA-1)*SIGMA if soft else 0.,
            faces_per_pixel=8 if soft else 1,bin_size=None,max_faces_per_bin=200000,
            perspective_correct=False,cull_backfaces=False))
        batch=meshes.extend(n);frag=raster(batch)
        fa=batch.verts_normals_packed()[batch.faces_packed()]
        # Exclude blurred pixels whose barycentric coordinates are outside
        # the triangle from depth/normal supervision; they still affect alpha.
        valid=(frag.pix_to_face[...,0]>=0)&(frag.bary_coords[...,0,:].min(-1).values>=-1e-6)&(frag.dists[...,0]<=0)
        norm=F.normalize(interpolate_face_attributes(frag.pix_to_face,frag.bary_coords,fa)[...,0,:],dim=-1,eps=1e-6)
        dep=torch.where(valid,frag.zbuf[...,0],0.)
        norm=torch.where(valid[...,None],norm,0.)
        if soft:
            alpha=sigmoid_alpha_blend(torch.zeros_like(frag.bary_coords),frag,BlendParams(sigma=SIGMA))[...,3]
        else:alpha=valid.float()
        outputs.append((alpha,dep,norm,valid))
    return tuple(torch.cat([x[k] for x in outputs]) for k in range(4))

def loss_views(pred,gt):
    a,d,n,m=pred;ga,gd,gn,gm=gt
    mask=F.l1_loss(a,ga)
    both=m&gm
    # No matched pixels: depth/normal are undefined, not a fatal error.
    # Preserve silhouette and structural supervision; explicitly count the event.
    if both.any():
        depth=F.smooth_l1_loss(d[both],gd[both],beta=.01)
        normal=(1-(n[both]*gn[both]).sum(-1).abs().clamp(max=1)).mean()
    else:
        depth=d.sum()*0.
        normal=n.sum()*0.
    return mask+10*depth+normal,{"view_mask":mask,"view_depth":depth,"view_normal":normal}

def check_empty_overlap():
    a=torch.tensor([.2,.7],requires_grad=True)
    d=torch.tensor([1.,2.],requires_grad=True)
    n=torch.tensor([[1.,0.,0.],[0.,1.,0.]],requires_grad=True)
    m=torch.tensor([True,False])
    ga=torch.tensor([0.,1.]);gd=torch.tensor([1.,2.]);gn=n.detach()
    value,parts=loss_views((a,d,n,m),(ga,gd,gn,~m))
    grads=torch.autograd.grad(value,(a,d,n))
    assert torch.isfinite(value) and parts["view_depth"].item()==0 and parts["view_normal"].item()==0
    assert grads[0].abs().sum()>0 and grads[1].abs().sum()==0 and grads[2].abs().sum()==0
    value,parts=loss_views((a,d,n,m),(ga,gd+0.1,gn,m))
    torch.testing.assert_close(parts["view_depth"],F.smooth_l1_loss(d[m],(gd+0.1)[m],beta=.01))
    assert torch.isfinite(value)
    print("B2_EMPTY_OVERLAP_POLICY_OK",flush=True)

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
    assert torch.cuda.device_count()==1 and "L40S" in torch.cuda.get_device_name(0)
    assert CHUNK==16 and not ORIGINAL
    check_empty_overlap()
    steps=5000;mode="views"
    source=project/"outputs/regression/runs/v4-b2-views-47526659917-1/views"
    source_report=json.loads((source/"report.json").read_text())
    assert source_report["complete"] and source_report["mode"]==mode and source_report["latest"]["step"]==2000
    assert source_report["manifest_sha256"]==digest
    resume_path=out/"last.pt"
    previous=json.loads((out/"report.json").read_text()) if resume_path.is_file() else None
    report={"phase":"init","mode":mode,"steps":steps,"views":VIEWS,"size":SIZE,"history":[],"complete":False,"errors":[],"source_run":47526659917,"source_step":2000,"source_checkpoint":str(source/"last.pt"),"source_rng_saved":False,"gpu":"NVIDIA L40S","batch":8,"rendered_conditions_per_step":2}
    if previous is not None:
        assert previous["mode"]==mode and previous["source_step"]==2000 and previous["manifest_sha256"]==digest and previous["batch"]==8
        report=previous
        report.update(phase="init",complete=False)
    def save():save_json(out/"report.json",report)
    save()
    row=next(r for r in rows if r["split"]=="train" and r["slot"]==0)
    same=[r for r in rows if r["split"]=="train" and r["cache_key"]==row["cache_key"]][:8]
    assert len(same)>=4
    n_unique=len(same)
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
    resumed=torch.load(resume_path if previous is not None else source/"last.pt",map_location="cpu",weights_only=False)
    start=int(resumed["step"])
    assert resumed["mode"]==mode and 2000<=start<=steps
    if previous is None:assert start==2000
    else:assert resumed["manifest_sha256"]==digest and resumed["batch"]==8
    torch.testing.assert_close(resumed["latent_mean"],mean.cpu(),rtol=0,atol=0)
    torch.testing.assert_close(resumed["latent_std"],std.cpu(),rtol=0,atol=0)
    model.load_state_dict(resumed["model"],strict=True)
    opt.load_state_dict(resumed["optimizer"])
    assert opt.state and max(int(v["step"].item()) for v in opt.state.values() if "step" in v)==start, "optimizer step mismatch"
    no_overlap=int(resumed.get("no_overlap_conditions",0));all_missing_streak=0
    if "rng" in resumed:
        random.setstate(resumed["rng"]["python"]);np.random.set_state(resumed["rng"]["numpy"]);torch.set_rng_state(resumed["rng"]["torch"]);torch.cuda.set_rng_state(resumed["rng"]["cuda"])
    report["history"]=[x for x in report["history"] if x["step"]<=start]
    report["resume_step"]=start
    print("B2_RESUMED",start,"optimizer_restored",True,"rng_restored","rng" in resumed,flush=True)
    del resumed
    torch.set_float32_matmul_precision("high")
    batch,support,target,ts=get_batch(same,conditions,targets,np.arange(8)%n_unique)
    eval_batch,eval_support,eval_target,_=get_batch(same,conditions,targets,np.arange(4))
    center=torch.as_tensor(fdg["center_mm"],device="cuda",dtype=torch.float32);scale=float(fdg["scale_mm"])
    rv=(torch.as_tensor(v,device="cuda",dtype=torch.float32)-center)/scale
    rf=torch.as_tensor(f,device="cuda",dtype=torch.long)
    cam=cameras()
    with torch.no_grad():gt=render(rv,rf,cam,False)
    images(out/"reference_views",gt);write_ply(out/"reference.ply",v,f)
    report.update(phase="train",source_index=row["source_index"],manifest_sha256=digest,normal_orientation="unsigned cosine, common object frame",view_scope="16 views on two rotating conditions of batch8; free discrete topology",distinct_conditions=n_unique,rendered_conditions_per_step=2,batch=8)
    def inspect(step):
        model.eval()
        with torch.no_grad(),torch.autocast(device_type="cuda",dtype=torch.bfloat16):logits,pred=model(eval_batch)
        x=metrics(logits,pred,eval_support,eval_target,mean,std);x["step"]=step
        try:
            c,p=model.get_sparse(logits[:1],pred[:1],mean,std)
            dv,df=vae.decode_latent(c,p,resolution=RESOLUTION,center_mm=fdg["center_mm"],scale_mm=scale)
            x["geometry"]=evaluate(v,f,m,dv,df)
            folder=out/f"step_{step:04d}";folder.mkdir(exist_ok=True)
            write_ply(folder/"predicted.ply",dv.cpu().numpy(),df.cpu().numpy())
            with torch.no_grad():imgs=render((dv-center)/scale,df,cam,False);lv,terms=loss_views(imgs,gt)
            images(folder/"views",imgs);x["view_overlap_pixels"]=int((imgs[3]&gt[3]).sum())
            x["view_metrics"]={k:(float(w) if k=="view_mask" or x["view_overlap_pixels"] else None) for k,w in terms.items()}
        except Exception as e:x["decode_error"]=str(e)
        report["history"].append(x);save();print("B2_FIT",json.dumps(x,allow_nan=False),flush=True)
    if not report["history"]:inspect(start)
    timings=[]
    for step in range(start+1,steps+1):
        torch.cuda.synchronize();started=time.perf_counter()
        model.train();opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda",dtype=torch.bfloat16):logits,pred=model(batch)
        base,terms=support_loss(logits,support)
        geo,parts=geometry_batch(decoder,pred,mean,std,ts,support)
        loss=base+geo;terms.update(parts)
        if mode=="views":
            parts_list=[];valid_count=0
            for index in ((step-1)%4,4+(step+1)%4):
                vv,ff=free_mesh(model,decoder,logits,pred,mean,std,index)
                imgs=render_fast(vv,ff,cam,True)
                overlap=int((imgs[3]&gt[3]).sum())
                valid_count+=int(overlap>0)
                if overlap==0:
                    no_overlap+=1
                    print("B2_NO_OVERLAP",step,index,"count",no_overlap,flush=True)
                _,parts=loss_views(imgs,gt);parts_list.append(parts)
            all_missing_streak=all_missing_streak+1 if valid_count==0 else 0
            assert all_missing_streak<25,"persistent missing overlap in both supervised conditions"
            vt={name:torch.stack([p[name] for p in parts_list]).mean() for name in parts_list[0]}
            view=vt["view_mask"]+10*vt["view_depth"]+vt["view_normal"]
            loss=loss+view;terms.update(vt)
            if "view_gradient_norms" not in report and valid_count>0:
                grads={}
                for name,term in vt.items():
                    g=torch.autograd.grad(term,pred,retain_graph=True)[0]
                    assert torch.isfinite(g).all() and g.abs().sum()>0,f"no finite gradient: {name}"
                    grads[name]=float(g.float().norm());del g
                report["view_gradient_norms"]=grads
                print("B2_VIEW_GRADIENT_OK",json.dumps(grads),flush=True)
        assert torch.isfinite(loss)
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
        torch.cuda.synchronize();timings.append(time.perf_counter()-started)
        if step==start+1 or step%25==0 or step==steps:
            report["latest"]={"step":step,"loss":float(loss.detach()),**{k:float(w.detach()) for k,w in terms.items()},"peak_mib":torch.cuda.max_memory_allocated()/2**20,"reserved_mib":torch.cuda.max_memory_reserved()/2**20,"mean_step_seconds":float(np.mean(timings[-25:])),"samples_per_second":8/float(np.mean(timings[-25:])),"no_overlap_conditions":no_overlap,"valid_rendered_conditions":valid_count};save()
            print("B2_PROGRESS",json.dumps(report["latest"]),flush=True)
        if step%500==0 or step==steps:inspect(step)
        if step%100==0 or step==steps:
            save_checkpoint(out/"last.pt",{"model":model.state_dict(),"step":step,"optimizer":opt.state_dict(),"latent_mean":mean.cpu(),"latent_std":std.cpu(),"mode":mode,"batch":8,"manifest_sha256":digest,"no_overlap_conditions":no_overlap,"rng":{"python":random.getstate(),"numpy":np.random.get_state(),"torch":torch.get_rng_state(),"cuda":torch.cuda.get_rng_state()}})
    report["complete"]=True;report["phase"]="complete";save()
    print("B2_COMPLETE",mode,json.dumps(report["history"][-1]),flush=True)

if __name__=="__main__":main()
