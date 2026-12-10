"""Read-only end-to-end inference audit on the original 20 held-out cases.
No training, no reference-derived features in free generation, no mesh repair.
"""
import hashlib
import json
import os
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from trellis2 import models as native_models
from trellis2.models import SparseStructureDecoder
from trellis2.modules.sparse import SparseTensor
from src.utils import CrownFDG, FDGConfig
from src.trellis_shape_vae import OfficialShapeVAE
from src.native_flow import get_native_flow_config
from tests.prepare_v4_full50_cache import get_paths, save_json
from tests.train_native_structure_flow import ConditionalFlow, batch, ARGS, SEED, REVISION
from tests.train_native_shape_flow import ShapeFlow, summarize, STEP
from tests.audit_trellis_shape_vae import write_ply
from tests.audit_native_exported_geometry import audit

VARIANTS = {
    "original": ("native-structure-flow-47849579308", False),
    "compact": ("native-structure-flow-compact-48200501861", True),
    "geometry": ("native-structure-flow-geometry-48467646204", True),
}

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def load_flow(base, name, model, digest, stage, compact=False):
    path=base/name/"last.pt"
    report=json.loads((path.parent/"report.json").read_text())
    assert report["complete"] and report["epoch"]==50 and report["step"]==91000
    ck=torch.load(path,map_location="cpu",weights_only=False,mmap=True)
    ct=ck["contract"]
    assert ck["epoch"]==50 and ck["step"]==91000 and ct["manifest_sha256"]==digest and ct["revision"]==REVISION
    assert ct["flow"]==get_native_flow_config(stage,compact=compact)
    model.load_state_dict(ck["model"],strict=True)
    return model.cuda().eval().requires_grad_(False),ct,sha(path)

def overlap(p,q):
    tp=(p&q).sum().float()
    return dict(iou=float(tp/(p|q).sum().clamp_min(1)),precision=float(tp/p.sum().clamp_min(1)),recall=float(tp/q.sum().clamp_min(1)),pred_count=int(p.sum()),gt_count=int(q.sum()))

@torch.no_grad()
def structure(model,dec,cond,noise):
    c=model.encode(cond)
    x=noise.clone()
    for t in torch.linspace(1.,0.,26,device="cuda")[:-1]:
        with torch.autocast("cuda",dtype=torch.bfloat16):
            v=model.flow(x.contiguous(),t.expand(1)*1000,c)
            u=model.flow(x.contiguous(),t.expand(1)*1000,torch.zeros_like(c))
        x=x-.04*(u.float()+3*(v.float()-u.float()))
    assert torch.isfinite(x).all()
    with torch.autocast("cuda",dtype=torch.bfloat16):
        return dec(x)>0

@torch.no_grad()
def shape(model,vae,cond,support,noise,mean,std,center,scale):
    c=torch.nonzero(support[0,0],as_tuple=False).int()
    assert len(c)>0 and c.max()<16
    coords=torch.cat((torch.zeros_like(c[:,:1]),c),dim=1).contiguous()
    # Matched noise per spatial location across all support variants.
    x=SparseTensor(noise[c[:,0],c[:,1],c[:,2]].contiguous(),coords)
    token=model.encode(cond)
    for t in torch.linspace(1.,0.,13,device="cuda")[:-1]:
        with torch.autocast("cuda",dtype=torch.bfloat16):
            v=model.flow(x,t.expand(1)*1000,token)
            u=model.flow(x,t.expand(1)*1000,torch.zeros_like(token))
        x=x.replace(x.feats-(u.feats.float()+3*(v.feats.float()-u.feats.float()))/12)
    return vae.decode_latent(coords,x.feats.float()*std+mean,resolution=256,center_mm=center,scale_mm=scale)

@torch.no_grad()
def main():
    assert torch.cuda.device_count()==1
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    root,digest,rows,_=get_paths()
    held=[i for i,r in enumerate(rows) if r["split"]=="val" and r["slot"]==0]
    assert len(held)==20 and len({rows[i]["group"] for i in held})==20
    base=Path(os.environ["TF_PROJECT"])/"outputs/regression/runs"
    out=Path(os.environ["TF_RESULTS"]);out.mkdir(parents=True,exist_ok=False)
    sv=base/"native-structure-vae-47820886943/last.pt";svhash=sha(sv)
    ck=torch.load(sv,map_location="cpu",weights_only=False,mmap=True)
    assert ck["epoch"]==50 and ck["contract"]["manifest_sha256"]==digest
    dec=SparseStructureDecoder(out_channels=1,channels=[512,128,32],**ARGS)
    dec.load_state_dict(ck["decoder"],strict=True);dec=dec.cuda().eval().requires_grad_(False)
    del ck
    flows={};hashes={"structure_vae":svhash}
    for label,(name,compact) in VARIANTS.items():
        m,ct,h=load_flow(base,name,ConditionalFlow(compact=compact),digest,"structure",compact)
        assert ct["source_vae_sha256"]==svhash
        flows[label]=m;hashes[label]=h
    sm,ct,h=load_flow(base,"native-shape-flow-48470176394",ShapeFlow(),digest,"shape")
    assert ct["shape_source_step"]==STEP
    hashes["shape_flow"]=h
    mean=torch.tensor(ct["normalization_mean"],device="cuda");std=torch.tensor(ct["normalization_std"],device="cuda")
    assert mean.shape==std.shape==(32,) and (std>0).all()
    ckpath=base/"native-shape-scratch-47649062767"/"ckpts"/f"decoder_step{STEP:07d}.pt"
    assert sha(ckpath)==ct["source_sha256"]["decoder"]
    spec=json.loads((Path(os.environ["TF_OFFICIAL_ROOT"])/"configs/scvae/shape_vae_next_dc_f16c32_fp16.json").read_text())["models"]["decoder"]
    sd=getattr(native_models,spec["name"])(**spec["args"])
    sd.load_state_dict(torch.load(ckpath,map_location="cpu",weights_only=False,mmap=True),strict=True)
    vae=OfficialShapeVAE(nn.Identity(),sd.cuda())
    report={"complete":False,"manifest_sha256":digest,"weights":hashes,"shape_decoder_sha256":ct["source_sha256"]["decoder"],"shape_source_step":STEP,"sampler":{"structure_steps":25,"shape_steps":12,"cfg":3,"matched_spatial_noise":True},"frame":"input margin only, local mm","cases":[]}
    save_json(out/"report.json",report)
    for i in held:
        row=rows[i]
        folder=out/f'case_{int(row["source_index"])}_FDI{row["fdi"]}';folder.mkdir()
        with np.load(row["file"],allow_pickle=False) as a:
            assert int(a["source_index"])==int(row["source_index"]) and int(a["fdi"])==int(row["fdi"])
            data={k:torch.from_numpy(np.asarray(a[k])[None].copy()) for k in ("jaw_points","jaw_labels","margin_line","jaw","target_position")}
            margin=a["margin_line"].copy()
        cond=batch(data,[0])
        center,scale=CrownFDG(FDGConfig(resolution=256)).get_condition_frame(margin)
        g=torch.Generator(device="cuda").manual_seed(SEED+1+i)
        noise=torch.randn((1,8,16,16,16),generator=g,device="cuda")
        noise_shape=torch.randn((16,16,16,32),generator=g,device="cuda")
        item={"row":i,"folder":folder.name,"variants":{}}
        generated={}
        for label,m in flows.items():
            try:
                torch.cuda.synchronize();began=time.perf_counter()
                p=structure(m,dec,cond,noise)
                s=F.max_pool3d(p.float(),4,4)>0
                v,f=shape(sm,vae,cond,s,noise_shape,mean,std,center,scale)
                torch.cuda.synchronize()
                generated[label]=(p,v.cpu().numpy(),f.cpu().numpy(),time.perf_counter()-began)
            except Exception as e:
                item["variants"][label]={"error":str(e)}
        # Reference data first accessed AFTER all free-generation variants finish.
        with np.load(root/(row["cache_key"]+".npz"),allow_pickle=False) as a:
            xyz=torch.from_numpy(a["coords"].copy()).cuda().long()//4
            frame_error=float(np.linalg.norm(center-a["center_mm"]))
            scale_error=abs(scale-float(a["scale_mm"]))
        q=torch.zeros((1,1,64,64,64),device="cuda",dtype=torch.bool)
        q[0,0,xyz[:,0],xyz[:,1],xyz[:,2]]=True
        qs=F.max_pool3d(q.float(),4,4)>0
        with np.load(row["target"],allow_pickle=False) as a:
            gt=a["vertices"];gf=a["faces"];gt_margin=a["margin_line"]
        write_ply(folder/"reference.ply",gt,gf);np.save(folder/"margin.npy",margin)
        item["frame_center_difference_mm"]=frame_error;item["frame_scale_difference_mm"]=scale_error
        try:
            v,f=shape(sm,vae,cond,qs,noise_shape,mean,std,center,scale)
            generated["true_support"]=(q,v.cpu().numpy(),f.cpu().numpy(),None)
        except Exception as e:
            item["variants"]["true_support"]={"error":str(e)}
        for label,(p,v,f,seconds) in generated.items():
            try:
                write_ply(folder/(label+".ply"),v,f)
                np.savez_compressed(folder/(label+"_structure.npz"),pred64=p[0,0].cpu().numpy(),gt64=q[0,0].cpu().numpy())
                res=audit(gt,gf,gt_margin,v,f)
                item["variants"][label]={**res,"support64":overlap(p,q),"support16":overlap(F.max_pool3d(p.float(),4,4)>0,qs),"seconds":seconds}
            except Exception as e:
                item["variants"][label]={"error":str(e)}
        report["cases"].append(item)
        save_json(out/"report.json",report)
        print("JOINT_CASE",i,json.dumps({k:{kk:vv for kk,vv in v.items() if kk in ("surface_mean_mm","surface_p95_mm","support16","error")} for k,v in item["variants"].items()},allow_nan=False),flush=True)
    result={}
    for label in (*VARIANTS,"true_support"):
        good=[c["variants"][label] for c in report["cases"] if "surface_mean_mm" in c["variants"][label]]
        result[label]={"attempted":20,"valid":len(good),"failed":20-len(good)}
        if good:
            result[label].update(summarize(good))
            for size in (64,16):
                result[label][f"support{size}"]={k:float(np.mean([r[f"support{size}"][k] for r in good])) for k in ("iou","precision","recall","pred_count","gt_count")}
            if label!="true_support":result[label]["mean_seconds"]=float(np.mean([r["seconds"] for r in good]))
    report.update(complete=True,summary=result)
    save_json(out/"report.json",report)
    print("JOINT_COMPLETE",json.dumps(result,allow_nan=False),flush=True)
    assert all(v["valid"]==20 for v in result.values()),"One or more cases failed; see report"

if __name__=="__main__":
    main()
