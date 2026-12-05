"""D pilot: water-tight targets, original outer faces unchanged, same V4 and frozen VAE.
Separate three held-out reconstruction cases and one train-only 300-step fit.
No closed target is passed into the condition encoder.
"""
import json,os,random
from pathlib import Path
import numpy as np
import torch
from PIL import Image,ImageDraw
from src.utils import CrownFDG,FDGConfig
from src.v4_latent import LatentGenerator,RESOLUTION,supervised_loss,metrics
from src.v4_direct_geometry import patch_frozen_flex_gemm
from src.trellis_shape_vae import OfficialShapeVAE,load_official_shape_model,DECODER_NAME,ENCODER_NAME
from tests.prepare_v4_full50_cache import get_paths,save_json
from tests.audit_trellis_shape_vae import write_ply
from tests.diagnose_v4_b_mesh import connectivity
from tests.infer_v4_b_full50 import render
from tests.train_v4_bc50 import get_batch,geometry_batch

def closed_quality(v,f):
    m=connectivity(v,f)
    edges=np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]])
    _,ids,cnt=np.unique(np.sort(edges,axis=1),axis=0,return_inverse=True,return_counts=True)
    balance=np.bincount(ids,weights=np.where(edges[:,0]<edges[:,1],1,-1))
    tri=v[f].astype(np.float64)
    deg=int((np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)<=1e-10).sum())
    m.update(nonmanifold_edges=int((cnt>2).sum()),orientation_conflicts=int((balance[cnt==2]!=0).sum()),degenerate_faces=deg)
    m["watertight"]=bool(m["components"]==1 and (cnt==2).all() and not m["orientation_conflicts"] and not deg)
    return m

def cap_meshlib(v,f):
    # Only add boundary patches; never resample or replace the original outer crown.
    import meshlib.mrmeshpy as mr
    import meshlib.mrmeshnumpy as mn
    v=np.asarray(v,np.float32);f=np.asarray(f,np.int32)
    assert np.isfinite(v).all() and f.min()>=0 and f.max()<len(v)
    old=closed_quality(v,f)
    assert old["components"]==1 and not old["nonmanifold_edges"] and not old["orientation_conflicts"] and not old["degenerate_faces"],"source not an orientable single surface"
    native=mn.meshFromFacesVerts(f,v)
    def canon(a):
        return np.take_along_axis(a,(np.argmin(a,axis=1)[:,None]+np.arange(3))%3,axis=1)
    assert np.array_equal(np.asarray(mn.getNumpyVerts(native)),v)
    assert np.array_equal(canon(np.asarray(mn.getNumpyFaces(native.topology))),canon(f))
    holes=list(native.topology.findHoleRepresentiveEdges())
    assert len(holes)>0,"source is already closed; pilot requires paired open/closed"
    params=mr.FillHoleParams()
    params.metric=mr.getUniversalMetric(native)
    for edge in holes:mr.fillHole(native,edge,params)
    cv=np.asarray(mn.getNumpyVerts(native),np.float32)
    cf=np.asarray(mn.getNumpyFaces(native.topology),np.int32)
    assert np.array_equal(cv[:len(v)],v) and np.array_equal(canon(cf[:len(f)]),canon(f)),"cap changed original surface"
    cf[:len(f)]=f
    q=closed_quality(cv,cf)
    assert q["watertight"],f"cap is not closed: {q}"
    assert len(cf)>len(f)
    # Strictly reject self-intersecting cap; never auto-reconstruct the crown.
    collision=mr.findSelfCollidingTrianglesBS(native)
    q["self_colliding_faces"]=int(collision.count())
    assert q["self_colliding_faces"]==0,"closed target self intersects"
    q.update(original_faces=len(f),added_faces=len(cf)-len(f),closed_loops=len(holes))
    q["method"]="meshlib"
    return cv,cf,q

def cap(v,f):
    """Retry degenerate cap patches with oriented boundary fans; keep all source faces."""
    try:
        return cap_meshlib(v,f)
    except AssertionError as first:
        reason=str(first)
        if not (reason.startswith("cap is not closed:") or reason=="closed target self intersects"):
            raise
    import meshlib.mrmeshpy as mr
    import meshlib.mrmeshnumpy as mn
    v=np.asarray(v,np.float32);f=np.asarray(f,np.int32)
    e=np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]])
    _,ids,cnt=np.unique(np.sort(e,axis=1),axis=0,return_inverse=True,return_counts=True)
    b=e[cnt[ids]==1]
    successors={int(a):int(z) for a,z in b}
    assert len(successors)==len(b) and set(successors)==set(successors.values()),"invalid boundary fan"
    loops=[]
    while successors:
        start=min(successors);loop=[start];p=successors.pop(start)
        while p!=start:
            loop.append(p);p=successors.pop(p)
        assert len(loop)>=3
        loops.append(np.asarray(loop,np.int32))
    assert loops
    # A nonplanar cap can avoid collinear boundary ears without moving any original vertex.
    # Try deterministic offsets relative to the loop plane; reject intersecting fans.
    errors=[]
    for offset in (0.,-.025,.025,-.05,.05,-.10,.10,-.20,.20):
        vv=[v];ff=[f]
        for j,loop in enumerate(loops):
            points=v[loop].astype(np.float64);center=points.mean(0)
            _,_,basis=np.linalg.svd(points-center,full_matrices=False)
            normal=basis[-1]
            if normal[2]<0:normal=-normal
            center=center+offset*max(np.ptp(points,axis=0).max(),1e-3)*normal
            vv.append(center[None].astype(np.float32))
            ff.append(np.stack([np.roll(loop,-1),loop,np.full(len(loop),len(v)+j,np.int32)],axis=1))
        cv=np.concatenate(vv);cf=np.concatenate(ff)
        q=closed_quality(cv,cf)
        if not q["watertight"]:
            errors.append({"offset":offset,"quality":q});continue
        native=mn.meshFromFacesVerts(cf,cv)
        if len(mn.getNumpyFaces(native.topology))!=len(cf):
            errors.append({"offset":offset,"error":"meshlib face count changed"});continue
        collisions=int(mr.findSelfCollidingTrianglesBS(native).count())
        if collisions:
            errors.append({"offset":offset,"self_colliding_faces":collisions});continue
        q.update(original_faces=len(f),added_faces=len(cf)-len(f),closed_loops=len(loops),
                 self_colliding_faces=0,method="boundary_fan",cap_offset=offset,meshlib_failure=reason)
        assert np.array_equal(cv[:len(v)],v) and np.array_equal(cf[:len(f)],f)
        return cv,cf,q
    raise RuntimeError(f"all non-destructive cap candidates failed: {reason}; {errors}")

class ClosedFDG(CrownFDG):
    # Isolate D from the production open-crown path: do not cut away the cap.
    def get_open_crown(self,vertices,faces,margin_line,*,cut_closed=True):
        assert closed_quality(vertices,faces)["watertight"],"D requires closed target"
        return np.asarray(vertices,np.float32),np.asarray(faces,np.int32)

def evaluate(v,f,m,dv,df):
    vv=dv.detach().cpu().numpy();ff=df.detach().cpu().numpy()
    q=closed_quality(vv,ff)
    geom=CrownFDG.get_roundtrip_geometry(v,f,m,dv,df)
    geom.pop("topology_pass",None)
    return {**geom,**q}

def main():
    root,digest,rows,unique=get_paths()
    project=Path(os.environ["TF_PROJECT"]);out=Path(os.environ["TF_RESULTS"]);out.mkdir(parents=True,exist_ok=True)
    assert torch.cuda.device_count()==1 and "RTX 4090" in torch.cuda.get_device_name(0)
    held=sorted([r for r in rows if r["split"]=="val" and r["slot"]==0],key=lambda r:(r["fdi"],r["source_index"]))
    assert len(held)==20
    report={"phase":"reconstruction","cases":[],"errors":[],"complete":False,"manifest_sha256":digest}
    def save():save_json(out/"report.json",report)
    save()
    vae=OfficialShapeVAE.from_pretrained(cache_dir=os.environ.get("HF_HOME")).cuda().eval()
    conv=ClosedFDG(FDGConfig(resolution=RESOLUTION))
    for j in (0,5,10):
        row=held[j];folder=out/f"case_{j//5+1:02d}_{row['fdi']}";folder.mkdir(exist_ok=True)
        item={"case":folder.name}
        report["cases"].append(item)
        try:
            with np.load(row["target"],allow_pickle=False) as t:v=t["vertices"];f=t["faces"];m=t["margin_line"]
            cv,cf,q=cap(v,f);item["cap"]=q
            write_ply(folder/"reference_open.ply",v,f);write_ply(folder/"reference_closed.ply",cv,cf)
            fdg=conv.get_fdg(cv,cf,m,cut_closed=False)
            native=conv.get_mesh(fdg);item["native_closed"]=evaluate(cv,cf,m,*native)
            coords,raw=vae.encode_fdg(fdg)
            decoded=vae.decode_latent(coords,raw,resolution=RESOLUTION,center_mm=fdg["center_mm"],scale_mm=fdg["scale_mm"])
            item["oracle_closed"]=evaluate(cv,cf,m,*decoded)
            with np.load(root/(row["cache_key"]+".npz"),allow_pickle=False) as z:
                op=vae.decode_latent(z["latent_coords"],z["latent"],resolution=RESOLUTION,center_mm=z["center_mm"],scale_mm=z["scale_mm"])
            item["oracle_open"]=evaluate(v,f,m,*op)
            modes=[("reference_open",v,f),("reference_closed",cv,cf)]
            for name,(dv,df) in (("native_closed",native),("oracle_closed",decoded),("oracle_open",op)):
                vv=dv.cpu().numpy();ff=df.cpu().numpy();write_ply(folder/(name+".ply"),vv,ff);modes.append((name,vv,ff))
            mid=(v.min(0)+v.max(0))/2;extent=max(np.ptp(v,axis=0).max()*1.5,1.)
            size=260;sheet=Image.new("RGB",(len(modes)*size,2*(size+26)),"white");draw=ImageDraw.Draw(sheet)
            for k,(name,vv,ff) in enumerate(modes):
                for a,angle in enumerate((45,225)):
                    y=a*(size+26);draw.text((k*size+6,y+5),name,fill="black")
                    sheet.paste(render(vv,ff,m,mid,extent,angle,size),(k*size,y+26))
            sheet.save(folder/"comparison.png")
            item["gate"]=bool(q["watertight"] and item["oracle_closed"]["largest_area_fraction"]>=.99 and item["oracle_closed"]["surface_p95_mm"]<=.15)
        except Exception as e:item["error"]=str(e);report["errors"].append({"case":folder.name,"error":str(e)})
        save();print("D_RECON",json.dumps(item,allow_nan=False),flush=True)
    if not all(x.get("gate",False) for x in report["cases"]):
        report["phase"]="reconstruction_gate_failed";save();raise RuntimeError("D reconstruction gate did not pass all three")
    # Fit one train-only crown, four condition variants sharing the same roll.
    # This is a feasibility test, not independent generalization.
    report["phase"]="single_case_fit";save()
    row=next(r for r in rows if r["split"]=="train" and r["slot"]==0)
    same=[r for r in rows if r["split"]=="train" and r["cache_key"]==row["cache_key"]][:4]
    assert len(same)==4
    with np.load(row["target"],allow_pickle=False) as t:v=t["vertices"];f=t["faces"];m=t["margin_line"]
    cv,cf,q=cap(v,f);fdg=conv.get_fdg(cv,cf,m,cut_closed=False)
    coords,raw=vae.encode_fdg(fdg);xyz=coords[:,1:].long().cpu().numpy()
    idx=(xyz[:,0]*16+xyz[:,1])*16+xyz[:,2]
    targets={row["cache_key"]:{**fdg,"index":idx,"latent":raw.float().cpu().numpy()}}
    conditions=[]
    for r in same:
        with np.load(r["file"],allow_pickle=False) as z:
            conditions.append((z["jaw_points"],z["jaw_labels"],z["margin_line"],int(z["jaw"]),int(z["target_position"])))
    vae.encoder.cpu();torch.cuda.empty_cache()
    state=torch.load(project/"outputs/regression/runs/v4-full50-geometry-47378099734/best.pt",map_location="cpu",weights_only=False)
    assert state["contract"]["manifest_sha256"]==digest
    mean=state["latent_mean"].cuda().float();std=state["latent_std"].cuda().float()
    random.seed(20261205);np.random.seed(20261205);torch.manual_seed(20261205);torch.cuda.manual_seed_all(20261205)
    model=LatentGenerator().cuda();model.load_state_dict(state["model"],strict=True);del state
    point=model.condition_encoder.point_encoder;original=point.forward
    def fp32_points(x,p):
        with torch.autocast(device_type="cuda",enabled=False):return original(x.float(),p.float())
    point.forward=fp32_points
    decoder=vae.decoder;decoder.set_resolution(RESOLUTION);patch_frozen_flex_gemm()
    for block in decoder.modules():
        if hasattr(block,"use_checkpoint"):block.use_checkpoint=False
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=.01,fused=True)
    torch.set_float32_matmul_precision("high")
    fit=out/"train_case";fit.mkdir(exist_ok=True);write_ply(fit/"reference_closed.ply",cv,cf)
    report["fit"]={"source_index":row["source_index"],"steps":300,"history":[],"source":"B best, original normalization","gate":False}
    batch,support,target,ts=get_batch(same,conditions,targets,np.arange(4))
    def inspect(step):
        model.eval()
        with torch.no_grad(),torch.autocast(device_type="cuda",dtype=torch.bfloat16):
            logits,pred=model(batch)
        x=metrics(logits,pred,support,target,mean,std);x["step"]=step
        try:
            c,p=model.get_sparse(logits[:1],pred[:1],mean,std)
            dv,df=vae.decode_latent(c,p,resolution=RESOLUTION,center_mm=fdg["center_mm"],scale_mm=fdg["scale_mm"])
            x["geometry"]=evaluate(cv,cf,m,dv,df)
            write_ply(fit/f"predicted_{step:03d}.ply",dv.cpu().numpy(),df.cpu().numpy())
        except Exception as e:x["decode_error"]=str(e)
        report["fit"]["history"].append(x);save();print("D_FIT",json.dumps(x,allow_nan=False),flush=True)
    inspect(0)
    for step in range(1,301):
        model.train();opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda",dtype=torch.bfloat16):logits,pred=model(batch)
        base,terms=supervised_loss(logits,pred,support,target,mean,std)
        geo,parts=geometry_batch(decoder,pred,mean,std,ts,support)
        loss=base+.1*geo
        assert torch.isfinite(loss)
        if step==1:
            grad=torch.autograd.grad(geo,pred,retain_graph=True)[0]
            assert torch.isfinite(grad).all() and grad.abs().sum()>0
            del grad
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
        if step in (1,50,100,200,300):
            report["fit"]["latest"]={"step":step,"loss":float(loss.detach()),**{k:float(v.detach()) for k,v in {**terms,**parts}.items()}}
            inspect(step)
    final=report["fit"]["history"][-1]
    g=final.get("geometry",{})
    report["fit"]["gate"]=bool(g.get("largest_area_fraction",0)>=.95 and g.get("surface_p95_mm",float("inf"))<=.5 and final["support_iou"]>=.9)
    report["phase"]="pilot_complete";report["complete"]=True;save()
    print("D_PILOT_COMPLETE",json.dumps({"reconstruction_pass":True,"fit_gate":report["fit"]["gate"],"final":final}),flush=True)
    if not report["fit"]["gate"]:raise RuntimeError("D fit gate not met; do not launch batch training")

if __name__=="__main__":main()
