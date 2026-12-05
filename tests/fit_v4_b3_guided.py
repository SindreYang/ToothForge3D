"""B3: GT topology-guided render supervision, official shared weights, free inference audit."""
import json,os,random,math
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

def render(v,f,cam,soft):
    # Soft silhouette and hard nearest visible surface are separate:
    # on dense meshes the nearest blurred fragment can be outside the face.
    meshes=Meshes(verts=[v.float()],faces=[f.long()])
    attrs=meshes.verts_normals_packed()[meshes.faces_packed()]
    outputs=[]
    for j in range(0,VIEWS,4):
        n=min(4,VIEWS-j)
        camera=cam[list(range(j,j+n))]
        batch=meshes.extend(n)
        hard=MeshRasterizer(cameras=camera,raster_settings=RasterizationSettings(
            image_size=SIZE,blur_radius=0.,faces_per_pixel=1,
            bin_size=None,max_faces_per_bin=200000,perspective_correct=False,
            cull_backfaces=False))(batch)
        valid=hard.pix_to_face[...,0]>=0
        norm=F.normalize(interpolate_face_attributes(hard.pix_to_face,hard.bary_coords,
                            attrs.repeat(n,1,1))[...,0,:],dim=-1,eps=1e-6)
        dep=torch.where(valid,hard.zbuf[...,0],0.)
        norm=torch.where(valid[...,None],norm,0.)
        if soft:
            frag=MeshRasterizer(cameras=camera,raster_settings=RasterizationSettings(
                image_size=SIZE,blur_radius=math.log(1/SIGMA-1)*SIGMA,faces_per_pixel=8,
                bin_size=None,max_faces_per_bin=200000,perspective_correct=False,
                cull_backfaces=False))(batch)
            alpha=sigmoid_alpha_blend(torch.zeros_like(frag.bary_coords),frag,BlendParams(sigma=SIGMA))[...,3]
        else:
            alpha=valid.float()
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


# B3: official coordinate routing and GT intersection for training mesh only.
# Keep the B2 loss definitions; apply official 256-grid weights to shared terms.
WEIGHTS={"geometry_offset":.01,"geometry_intersection":.1,
         "view_mask":1.,"view_depth":10.,"view_normal":1.}
SUB_WEIGHT=.1

def topology_set(coords, flags, resolution=RESOLUTION):
    xyz=coords.detach().cpu().numpy().astype(np.int64)
    flags=flags.detach().cpu().numpy().astype(bool)
    active=set(map(tuple,xyz))
    offsets=(((0,0,0),(0,0,1),(0,1,1),(0,1,0)),
             ((0,0,0),(1,0,0),(1,0,1),(0,0,1)),
             ((0,0,0),(0,1,0),(1,1,0),(1,0,0)))
    proposed=set();valid=set()
    for i,axis in np.argwhere(flags):
        x,y,z=map(int,xyz[i]);axis=int(axis)
        key=(x,y,z,axis);proposed.add(key)
        if all((x+dx,y+dy,z+dz) in active for dx,dy,dz in offsets[axis]):
            valid.add(key)
    return proposed,valid

def prf(pred,gt):
    tp=len(pred & gt);union=len(pred | gt)
    return {"pred":len(pred),"gt":len(gt),"tp":tp,
            "precision":tp/len(pred) if pred else None,
            "recall":tp/len(gt) if gt else None,
            "iou":tp/union if union else 1.}

def voxels(coords):
    return set(map(tuple,coords.detach().cpu().numpy().astype(np.int64)))

def guided_geometry(decoder,pred,mean,std,ts,support,index,render_mesh=True,diagnostics=False):
    from trellis2.modules.sparse import SparseTensor,SparseSpatial2Channel
    from trellis2.models.sc_vaes.sparse_unet_vae import SparseUnetVaeDecoder
    from o_voxel.convert import flexible_dual_grid_to_mesh
    with torch.no_grad():
        coords=torch.as_tensor(np.concatenate([np.c_[np.full(len(t["coords"]),i,np.int32),t["coords"]]
                              for i,t in enumerate(ts)]),device="cuda",dtype=torch.int32)
        offsets=torch.as_tensor(np.concatenate([t["dual_offsets"] for t in ts]),device="cuda",dtype=torch.float32)
        flags=torch.as_tensor(np.concatenate([t["intersected"] for t in ts]),device="cuda",dtype=torch.bool)
        h=SparseTensor(torch.zeros((len(coords),1),device="cuda"),coords)
        guides=[]
        down=SparseSpatial2Channel(2).train()
        for _ in range(4):
            h=down(h);guides.append(h.get_spatial_cache("subdivision").clone())
            h=h.replace(torch.zeros((len(h.coords),1),device="cuda"))
        xyz=h.coords.long()
        batch=xyz[:,0];idx=(xyz[:,1]*16+xyz[:,2])*16+xyz[:,3]
        assert len(idx)==int(support.sum()) and support[batch,idx].all()
    z=h.replace(pred[batch,idx].float()*std+mean)
    with torch.autocast(device_type="cuda",enabled=False):
        decoded,subs=SparseUnetVaeDecoder.forward(decoder,z,return_subs=True)
        assert torch.equal(decoded.coords,coords),"guided coordinate mismatch"
        feats=decoded.feats.float()
        verts=(1+2*decoder.voxel_margin)*feats[:,:3].sigmoid()-decoder.voxel_margin
        terms={"geometry_offset":F.smooth_l1_loss(verts,offsets,beta=.1),
               "geometry_intersection":F.binary_cross_entropy_with_logits(feats[:,3:6],flags.float())}
        assert len(subs)==len(guides)==4
        for i,(sub,guide) in enumerate(zip(subs,reversed(guides))):
            assert sub.feats.shape==guide.shape
            terms[f"subdivision_{32*2**i}"]=F.binary_cross_entropy_with_logits(sub.feats.float(),guide.float())
        terms["geometry_subdivision"]=torch.stack([terms[f"subdivision_{32*2**i}"] for i in range(4)]).mean()
        total=WEIGHTS["geometry_offset"]*terms["geometry_offset"]+WEIGHTS["geometry_intersection"]*terms["geometry_intersection"]+SUB_WEIGHT*sum(terms[f"subdivision_{32*2**i}"] for i in range(4))
        take=coords[:,0]==index
        c=coords[take,1:].contiguous()
        gtflags=flags[take].contiguous()
        pv,pf=flexible_dual_grid_to_mesh(c,verts[take].contiguous(),gtflags,
                    F.softplus(feats[take,6:7]).clamp_min(1e-6).contiguous(),
                    aabb=[[-.5]*3,[.5]*3],grid_size=RESOLUTION,train=render_mesh)
        assert pf.numel()>0 and torch.isfinite(pv).all(),"empty/nonfinite GT guided mesh"
        used,inv=torch.unique(pf.reshape(-1).long(),sorted=True,return_inverse=True)
        diag={}
        if diagnostics:
            for i,(sub,guide) in enumerate(zip(subs,reversed(guides))):
                p=(sub.feats.detach()>0).cpu().numpy().astype(bool).reshape(-1)
                g=guide.detach().cpu().numpy().astype(bool).reshape(-1)
                diag[str(32*2**i)]=prf(set(np.flatnonzero(p)),set(np.flatnonzero(g)))
            gp,gq=topology_set(c,gtflags)
            pp,pq=topology_set(c,feats[take,3:6]>0)
            assert len(gq)*(4 if render_mesh else 2)==pf.shape[0],"GT quad count disagrees with official mesh"
            diag["intersection"]=prf(pp,gp)
            diag["quads"]=prf(pq,gq)
            diag["gt_four_neighbor_rate"]=len(gq)/max(1,len(gp))
            diag["pred_four_neighbor_rate"]=len(pq)/max(1,len(pp))
        return total,terms,(pv[used],inv.reshape(-1,3)),diag

@torch.no_grad()
def free_topology(model,decoder,logits,pred,mean,std,fdg):
    from trellis2.modules.sparse import SparseTensor
    from trellis2.models.sc_vaes.sparse_unet_vae import SparseUnetVaeDecoder
    active=logits[0].float()>0
    xyz=model.xyz[active].int()
    assert len(xyz),"empty free support"
    c=torch.cat((torch.zeros_like(xyz[:,:1]),xyz),1)
    z=SparseTensor((pred[0,active].float()*std+mean).contiguous(),c.contiguous())
    h,subs=SparseUnetVaeDecoder.forward(decoder,z,return_subs=True)
    assert len(subs)==4
    gt=torch.as_tensor(fdg["coords"],device=h.coords.device,dtype=torch.int32)
    result={}
    # Each subdivision's next actual coordinates come from the next layer,
    # and final coordinates come from the decoded 256-grid.
    for i,child in enumerate([subs[1].coords,subs[2].coords,subs[3].coords,h.coords]):
        r=32*2**i
        result[str(r)]=prf(voxels(child[:,1:]),voxels(torch.unique(gt//(RESOLUTION//r),dim=0)))
    gp,gq=topology_set(gt,torch.as_tensor(fdg["intersected"],device=gt.device,dtype=torch.bool))
    pp,pq=topology_set(h.coords[:,1:],h.feats[:,3:6]>0)
    result["intersection"]=prf(pp,gp)
    result["quads"]=prf(pq,gq)
    result["gt_four_neighbor_rate"]=len(gq)/max(1,len(gp))
    result["pred_four_neighbor_rate"]=len(pq)/max(1,len(pp))
    return result

def main(*, expected_gpu="RTX 4090", renderer_label="soft silhouette, hard nearest visible depth/normal; overlap and gradient gates", validate_mask=False):
    root,digest,rows,unique=get_paths()
    project=Path(os.environ["TF_PROJECT"]);out=Path(os.environ["TF_RESULTS"]);out.mkdir(parents=True,exist_ok=True)
    assert torch.cuda.device_count()==1 and expected_gpu in torch.cuda.get_device_name(0)
    steps=int(os.environ.get("TF_B3_STEPS","2000"));mode="guided"
    official=json.loads((Path(os.environ["TF_OFFICIAL_ROOT"])/"configs/scvae/shape_vae_next_dc_f16c32_fp16.json").read_text())["trainer"]["args"]
    for key,value in {"lambda_vertice":.01,"lambda_intersected":.1,"lambda_subdiv":.1,"lambda_mask":1,"lambda_depth":10,"lambda_normal":1}.items():assert official[key]==value,(key,official[key],value)
    report={"phase":"init","mode":mode,"steps":steps,"views":VIEWS,"size":SIZE,"history":[],"complete":False,"errors":[],"weights":{**WEIGHTS,"subdivision_each":SUB_WEIGHT,"support_bce":1.,"support_dice":.5},"loss_contract":"B2 formulas; official shared weights; no new KL/SSIM/LPIPS","renderer":renderer_label,"gpu":torch.cuda.get_device_name(0),"batch":4}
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
    batch,support,target,ts=get_batch(same,conditions,targets,np.arange(4))
    center=torch.as_tensor(fdg["center_mm"],device="cuda",dtype=torch.float32);scale=float(fdg["scale_mm"])
    rv=(torch.as_tensor(v,device="cuda",dtype=torch.float32)-center)/scale
    rf=torch.as_tensor(f,device="cuda",dtype=torch.long)
    cam=cameras()
    with torch.no_grad():gt=render(rv,rf,cam,False)
    images(out/"reference_views",gt);write_ply(out/"reference.ply",v,f)
    report.update(phase="train",source_index=row["source_index"],manifest_sha256=digest,normal_orientation="unsigned cosine, common object frame",view_scope="all 16 on one rotating condition of batch4; GT topology for render only; free inference separately")
    def inspect(step):
        model.eval()
        with torch.no_grad(),torch.autocast(device_type="cuda",dtype=torch.bfloat16):logits,pred=model(batch)
        x=metrics(logits,pred,support,target,mean,std);x["step"]=step
        try:
            c,p=model.get_sparse(logits[:1],pred[:1],mean,std)
            dv,df=vae.decode_latent(c,p,resolution=RESOLUTION,center_mm=fdg["center_mm"],scale_mm=scale)
            x["geometry"]=evaluate(v,f,m,dv,df)
            folder=out/f"step_{step:04d}";folder.mkdir(exist_ok=True)
            write_ply(folder/"predicted.ply",dv.cpu().numpy(),df.cpu().numpy())
            with torch.no_grad():imgs=render((dv-center)/scale,df,cam,False);lv,terms=loss_views(imgs,gt)
            images(folder/"views",imgs);x["view_metrics"]={k:float(w) for k,w in terms.items()}
        except Exception as e:x["decode_error"]=str(e)
        # Separate free and guided validation; do not hide free mesh failures.
        with torch.no_grad():
            try:
                _,_,(gv,gf),td=guided_geometry(decoder,pred,mean,std,ts,support,0,False,True)
                gv=gv*scale+center
                folder=out/f"step_{step:04d}";folder.mkdir(exist_ok=True)
                write_ply(folder/"guided.ply",gv.cpu().numpy(),gf.cpu().numpy())
                x["guided_geometry"]=evaluate(v,f,m,gv,gf)
                x["guided_topology"]=td
            except Exception as e:x["guided_error"]=str(e)
            try:x["free_topology"]=free_topology(model,decoder,logits,pred,mean,std,fdg)
            except Exception as e:x["free_topology_error"]=str(e)
        report["history"].append(x);save();print("B3_FIT",json.dumps(x,allow_nan=False),flush=True)
    inspect(0)
    assert "guided_geometry" in report["history"][-1] and "free_topology" in report["history"][-1], report["history"][-1]
    for step in range(1,steps+1):
        model.train();opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda",dtype=torch.bfloat16):logits,pred=model(batch)
        base,terms=support_loss(logits,support)
        geo,parts,(vv,ff),_=guided_geometry(decoder,pred,mean,std,ts,support,(step-1)%4)
        loss=base+geo;terms.update(parts)
        if mode=="guided":
            imgs=render(vv,ff,cam,True)
            if step==1:
                info={"vertices":len(vv),"faces":len(ff),"gt_pixels":int(gt[3].sum()),"pred_pixels":int(imgs[3].sum()),"overlap_pixels":int((imgs[3]&gt[3]).sum()),"pred_soft_mask_sum":float(imgs[0].detach().sum())}
                info["inside_alpha_mean"]=float(imgs[0].detach()[imgs[3]].mean()) if imgs[3].any() else 0.
                if validate_mask:assert info["inside_alpha_mean"]>.90,info
                report["first_render"]=info;save();print("B3_RENDER_GATE",json.dumps(info),flush=True)
                assert info["gt_pixels"]>0 and info["overlap_pixels"]>0,"guided hard surface must overlap target"
            view,vt=loss_views(imgs,gt);loss=loss+sum(WEIGHTS[k]*w for k,w in vt.items());terms.update(vt)
            if step==1:
                grads={}
                for name,term in vt.items():
                    if validate_mask:
                        vg=torch.autograd.grad(term,vv,retain_graph=True)[0]
                        print("B3_VERTEX_GRAD",name,"finite",int(torch.isfinite(vg).sum()),"total",vg.numel(),"norm",float(torch.nan_to_num(vg.float()).norm()),flush=True)
                        del vg
                    g=torch.autograd.grad(term,pred,retain_graph=True)[0]
                    print("B3_LATENT_GRAD",name,"finite",int(torch.isfinite(g).sum()),"total",g.numel(),"norm",float(torch.nan_to_num(g.float()).norm()),flush=True)
                    assert torch.isfinite(g).all() and g.abs().sum()>0,f"no finite gradient: {name}"
                    grads[name]=float(g.float().norm());del g
                report["view_gradient_norms"]=grads
                print("B3_VIEW_GRADIENT_OK",json.dumps(grads),flush=True)
        assert torch.isfinite(loss)
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
        if step==1 or step%25==0 or step==steps:
            report["latest"]={"step":step,"loss":float(loss.detach()),**{k:float(w.detach()) for k,w in terms.items()},"peak_mib":torch.cuda.max_memory_allocated()/2**20};save()
            print("B3_PROGRESS",json.dumps(report["latest"]),flush=True)
        if step in (1,100,300,500,1000,1500,2000,steps):
            inspect(step)
        if step%100==0 or step==steps:
            save_checkpoint(out/"last.pt",{"model":model.state_dict(),"step":step,"optimizer":opt.state_dict(),"latent_mean":mean.cpu(),"latent_std":std.cpu(),"mode":mode})
    report["complete"]=True;report["phase"]="complete";save()
    print("B3_COMPLETE",mode,json.dumps(report["history"][-1]),flush=True)

if __name__=="__main__":main()
