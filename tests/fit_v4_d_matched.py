"""Matched open/closed target single-case fit, same starting checkpoint and input conditions."""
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


from tests.pilot_v4_d_watertight import cap,ClosedFDG,evaluate

def main():
    root,digest,rows,unique=get_paths()
    project=Path(os.environ["TF_PROJECT"]);out=Path(os.environ["TF_RESULTS"]);out.mkdir(parents=True,exist_ok=True)
    mode=os.environ["TF_D_TARGET_MODE"];assert mode in ("open","closed")
    steps=int(os.environ.get("TF_D_STEPS","2000"))
    assert torch.cuda.device_count()==1 and "RTX 4090" in torch.cuda.get_device_name(0)
    report={"phase":"single_case_fit","target_mode":mode,"errors":[],"complete":False,"manifest_sha256":digest}
    def save():save_json(out/"report.json",report)
    save()
    vae=OfficialShapeVAE.from_pretrained(cache_dir=os.environ.get("HF_HOME")).cuda().eval()
    conv=(ClosedFDG if mode=="closed" else CrownFDG)(FDGConfig(resolution=RESOLUTION))
    # Fit one train-only crown, four condition variants sharing the same roll.
    # This is a feasibility test, not independent generalization.
    report["phase"]="single_case_fit";save()
    row=next(r for r in rows if r["split"]=="train" and r["slot"]==0)
    same=[r for r in rows if r["split"]=="train" and r["cache_key"]==row["cache_key"]][:4]
    assert len(same)==4
    with np.load(row["target"],allow_pickle=False) as t:v=t["vertices"];f=t["faces"];m=t["margin_line"]
    if mode=="closed":cv,cf,q=cap(v,f)
    else:cv,cf=v,f
    fdg=conv.get_fdg(cv,cf,m,cut_closed=False)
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
    fit=out/"train_case";fit.mkdir(exist_ok=True);write_ply(fit/"reference_target.ply",cv,cf)
    report["fit"]={"source_index":row["source_index"],"steps":steps,"history":[],"source":"B best, original normalization","gate":False}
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
        report["fit"]["history"].append(x);save();print("D_MATCHED_FIT",json.dumps(x,allow_nan=False),flush=True)
    inspect(0)
    for step in range(1,steps+1):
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
        if step in (1,50,100,200,300,500,750,1000,1500,2000,steps):
            report["fit"]["latest"]={"step":step,"loss":float(loss.detach()),**{k:float(v.detach()) for k,v in {**terms,**parts}.items()}}
            inspect(step)
    final=report["fit"]["history"][-1]
    g=final.get("geometry",{})
    report["fit"]["gate"]=bool(g.get("largest_area_fraction",0)>=.95 and g.get("surface_p95_mm",float("inf"))<=.5 and final["support_iou"]>=.9)
    report["phase"]="pilot_complete";report["complete"]=True;save()
    print("D_MATCHED_COMPLETE",json.dumps({"target_mode":mode,"fit_gate":report["fit"]["gate"],"final":final}),flush=True)
    # Complete both arms even if their research gate fails.


if __name__=="__main__":main()
