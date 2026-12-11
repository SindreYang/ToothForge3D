"""Native Shape Flow: independently learn normalized shape features on true sparse support.
No pretrained Microsoft weights, no GT feature input at sampling, no mesh repair.
"""
import gc
import hashlib
import json
import os
import random
import time
import zipfile
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from trellis2 import models as native_models
from trellis2.modules.sparse import SparseTensor
from trellis2.utils.grad_clip_utils import AdaptiveGradClipper
from src.native_flow import build_native_flow, get_native_flow_config
from src.fdi_condition import build_shape_condition_encoder
from src.spatial_condition import SpatialConditionEncoder
from src.trellis_shape_vae import OfficialShapeVAE
from tests.prepare_v4_full50_cache import get_paths, save_json
from tests.train_native_structure_flow import batch, SEED, SIGMA, REVISION
from tests.audit_trellis_shape_vae import write_ply
from tests.audit_native_exported_geometry import audit

STEP=22750
EPOCHS=50
BS=2

class ShapeFlow(nn.Module):
    def __init__(self, *, spatial_condition=False):
        super().__init__()
        self.flow=build_native_flow("shape")
        self.condition=SpatialConditionEncoder() if spatial_condition else build_shape_condition_encoder(image_dim=768)
        self.proj=nn.Linear(512,1024)
        if not spatial_condition:
            point=self.condition.point_encoder
            original=point.forward
            def fp32_points(x,p):
                with torch.autocast(device_type="cuda",enabled=False):
                    return original(x.float(),p.float())
            point.forward=fp32_points

    def encode(self,cond):
        c=self.condition(**cond)
        tokens=torch.cat((c["global_condition"][:,None],c["tokens"]),dim=1)
        mask=torch.cat((torch.ones_like(c["mask"][:,:1]),c["mask"]),dim=1)
        return self.proj(tokens)*mask[...,None]

    def forward(self,x,t,cond,drop):
        return self.flow(x,t,self.encode(cond).masked_fill(drop[:,None,None],0))

def load_sources():
    base=Path(os.environ["TF_PROJECT"])/"outputs/regression/runs"
    root,digest,rows,unique=get_paths()
    prior=base/"native-shape-scratch-47649062767"
    p=json.loads((prior/"report.json").read_text())
    assert p["manifest_sha256"]==digest and p["revision"]==REVISION
    assert p["initialization"]=="random" and p["phase"]=="training_complete" and p["epoch"]==50
    ck=prior/"ckpts"
    paths={name:ck/f"{name}_step{STEP:07d}.pt" for name in ("encoder","decoder","encoder_ema0.9999","decoder_ema0.9999","misc","rng")}
    for path in paths.values():
        assert path.is_file() and path.stat().st_size>0
        with zipfile.ZipFile(path) as f:assert f.namelist()
    hashes={}
    for k in ("encoder","decoder"):
        with paths[k].open("rb") as f:hashes[k]=hashlib.file_digest(f,"sha256").hexdigest()
    print("SHAPE_FLOW_SOURCE",json.dumps({"step":STEP,"six_files":True,"hashes":hashes}),flush=True)
    spec=json.loads((Path(os.environ["TF_OFFICIAL_ROOT"])/"configs/scvae/shape_vae_next_dc_f16c32_fp16.json").read_text())
    def build(name):
        m=getattr(native_models,spec["models"][name]["name"])(**spec["models"][name]["args"])
        m.load_state_dict(torch.load(paths[name],map_location="cpu",mmap=True,weights_only=False),strict=True)
        return m.cuda().eval().requires_grad_(False)
    enc=build("encoder")
    cache={}
    supports=[]
    train_keys=[]
    with torch.no_grad():
        for key,row in unique.items():
            with np.load(root/(key+".npz"),allow_pickle=False) as a:
                xyz=torch.as_tensor(a["coords"],device="cuda",dtype=torch.int32)
                offsets=torch.as_tensor(a["dual_offsets"],device="cuda",dtype=torch.float32)
                flags=torch.as_tensor(a["intersected"],device="cuda",dtype=torch.bool)
                center=a["center_mm"].copy();scale=float(a["scale_mm"])
            sp=SparseTensor(offsets.contiguous(),torch.cat((torch.zeros_like(xyz[:,:1]),xyz),dim=1).contiguous())
            z=enc(sp,sp.replace(flags.contiguous()),sample_posterior=False)
            c=z.coords[:,1:].int();f=z.feats.float()
            assert len(c)>0 and f.shape==(len(c),32) and torch.isfinite(f).all() and c.min()>=0 and c.max()<16
            # 真实 Shape Encoder 支撑必须与 256->16 的原始 FDG 活跃块一致。
            keycode=lambda q:q[:,0]*256+q[:,1]*16+q[:,2]
            expected=torch.unique(keycode(xyz//16),sorted=True)
            actual=torch.sort(keycode(c)).values
            assert torch.equal(actual,expected),f"support mismatch {key}"
            cache[key]=(c.cpu(),f.cpu(),center,scale)
            supports.append(len(c))
            if row["split"]=="train":train_keys.append(key)
            if len(cache)%100==0:print("SHAPE_FLOW_ENCODE",len(cache),flush=True)
    assert len(cache)==880 and len(train_keys)==800
    # 官方 Shape Flow 使用通道归一化；只从本地训练集计算统计量。
    vals=torch.cat([cache[k][1] for k in train_keys])
    mean=vals.mean(0);std=vals.std(0,unbiased=False).clamp_min(1e-5)
    assert torch.isfinite(mean).all() and torch.isfinite(std).all()
    del vals,enc,sp,z,xyz,offsets,flags,c,f
    gc.collect();torch.cuda.empty_cache()
    dec=build("decoder")
    vae=OfficialShapeVAE(nn.Identity(),dec)
    inputs=[]
    for row in rows:
        with np.load(row["file"],allow_pickle=False) as a:
            assert int(a["source_index"])==int(row["source_index"]) and int(a["fdi"])==int(row["fdi"])
            inputs.append((a["jaw_points"],a["jaw_labels"],a["margin_line"],int(a["jaw"]),int(a["target_position"])))
    data={name:torch.from_numpy(np.stack([v[i] for v in inputs])).pin_memory() for i,name in enumerate(("jaw_points","jaw_labels","margin_line","jaw","target_position"))}
    train=[i for i,r in enumerate(rows) if r["split"]=="train"]
    held=[i for i,r in enumerate(rows) if r["split"]=="val" and r["slot"]==0]
    assert len(train)==3640 and len(held)==20
    print("SHAPE_FLOW_LATENTS",json.dumps({"cases":len(cache),"train_unique":len(train_keys),"tokens_min":min(supports),"tokens_max":max(supports),"tokens_mean":float(np.mean(supports)),"mean":mean.tolist(),"std":std.tolist()}),flush=True)
    return digest,hashes,rows,cache,data,train,held,mean.cuda(),std.cuda(),vae

def sparse_batch(rows,cache,ids,mean,std):
    cs=[];fs=[]
    for j,i in enumerate(ids):
        c,f,_,_=cache[rows[i]["cache_key"]]
        cs.append(torch.cat((torch.full_like(c[:,:1],j),c),dim=1))
        fs.append(f)
    coords=torch.cat(cs).cuda().int().contiguous()
    feats=(torch.cat(fs).cuda()-mean)/std
    return SparseTensor(feats.contiguous(),coords)

def loss_fn(model,x,cond):
    t=torch.rand(x.shape[0],device="cuda")
    tv=t[x.coords[:,0].long(),None]
    eps=torch.randn_like(x.feats)
    xt=x.replace(((1-tv)*x.feats+(SIGMA+(1-SIGMA)*tv)*eps).contiguous())
    target=(1-SIGMA)*eps-x.feats
    drop=torch.rand(x.shape[0],device="cuda")<.1
    with torch.autocast("cuda",dtype=torch.bfloat16):
        pred=model(xt,t*1000,cond,drop)
    assert pred.feats.shape==target.shape and torch.equal(pred.coords,x.coords)
    return F.mse_loss(pred.feats.float(),target)

def summarize(rows):
    return {"cases":len(rows),"surface_mean_mm":float(np.mean([r["surface_mean_mm"] for r in rows])),
            "surface_p95_mm":float(np.mean([r["surface_p95_mm"] for r in rows])),
            "margin_max_mm":float(np.mean([r["margin_to_surface"]["max_mm"] for r in rows])),
            "nonmanifold_edges":float(np.mean([r["topology"]["nonmanifold_edges"] for r in rows])),
            "single_component":sum(r["topology"]["components"]==1 for r in rows),
            "ideal_cases":sum(r["surface_mean_mm"]<=.03 and r["surface_p95_mm"]<=.05 and r["margin_to_surface"]["max_mm"]<=.10 for r in rows)}

@torch.no_grad()
def validate(model,vae,rows,cache,data,ids,mean,std,out,epoch,oracle=False):
    if model is not None:model.eval()
    g=torch.Generator(device="cuda").manual_seed(SEED+1)
    folder=out/("shape_vae_epoch50" if oracle else f"validation/epoch_{epoch:03d}")
    folder.mkdir(parents=True,exist_ok=True)
    results=[]
    for i in ids:
        row=rows[i];c,f,center,scale=cache[row["cache_key"]]
        c=c.cuda();coords=torch.cat((torch.zeros_like(c[:,:1]),c),dim=1).contiguous()
        if oracle:
            raw=f.cuda()
        else:
            # 仅提供真实支撑坐标和实际用户条件；不读取 f 作为生成输入。
            cond=model.encode(batch(data,[i]))
            x=SparseTensor(torch.randn((len(c),32),generator=g,device="cuda"),coords)
            for t in torch.linspace(1.,0.,13,device="cuda")[:-1]:
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    v=model.flow(x,t.expand(1)*1000,cond)
                    u=model.flow(x,t.expand(1)*1000,torch.zeros_like(cond))
                x=x.replace(x.feats-(u.feats.float()+3*(v.feats.float()-u.feats.float()))/12)
            raw=x.feats.float()*std+mean
            assert torch.isfinite(raw).all()
        v,faces=vae.decode_latent(coords,raw,resolution=256,center_mm=center,scale_mm=scale)
        with np.load(row["target"],allow_pickle=False) as a:
            gt=a["vertices"];gf=a["faces"];margin=a["margin_line"]
        vv=v.cpu().numpy();ff=faces.cpu().numpy()
        case=folder/f'case_{int(row["source_index"])}_FDI{row["fdi"]}'
        case.mkdir(exist_ok=True)
        write_ply(case/"reference.ply",gt,gf);write_ply(case/("native_vae.ply" if oracle else "shape_flow.ply"),vv,ff)
        np.save(case/"margin.npy",margin)
        res=audit(gt,gf,margin,vv,ff)
        results.append({"row":i,"folder":case.name,**res})
        print("SHAPE_FLOW_VALIDATION_CASE",epoch,i,json.dumps({"mean_mm":res["surface_mean_mm"],"p95_mm":res["surface_p95_mm"],"oracle":oracle}),flush=True)
    summary=summarize(results)
    save_json(folder/"report.json",{"complete":True,"mode":"vae_reconstruction" if oracle else "true_support_noise_generation","checkpoint_step":STEP,"epoch":epoch,"cases":results,"summary":summary})
    if model is not None:model.train()
    print("SHAPE_VAE_FINAL_AUDIT" if oracle else "SHAPE_FLOW_VALIDATION",json.dumps(summary),flush=True)
    return summary

def main(*, spatial_condition=False):
    assert torch.cuda.device_count()==1 and "4090" in torch.cuda.get_device_name(0)
    torch.manual_seed(SEED);random.seed(SEED);np.random.seed(SEED);torch.set_float32_matmul_precision("high")
    out=Path(os.environ["TF_RESULTS"]);out.mkdir(parents=True,exist_ok=True)
    digest,hashes,rows,cache,data,train,held,mean,std,vae=load_sources()
    oracle_path=out/"shape_vae_epoch50/report.json"
    if oracle_path.exists():
        oracle=json.loads(oracle_path.read_text());assert oracle["complete"] and oracle["checkpoint_step"]==STEP
        baseline=oracle["summary"]
    else:
        baseline=validate(None,vae,rows,cache,data,held,mean,std,out,0,True)
    torch.cuda.empty_cache()
    model=ShapeFlow(spatial_condition=spatial_condition).cuda()
    params=list(model.parameters());assert all(p.requires_grad for p in params)
    ema=[p.detach().clone() for p in params]
    opt=torch.optim.AdamW(params,lr=1e-4,weight_decay=.01,betas=(.9,.95),eps=1e-8,fused=True)
    clip=AdaptiveGradClipper(max_norm=1.,clip_percentile=95)
    contract={"manifest_sha256":digest,"revision":REVISION,"shape_source_step":STEP,"source_sha256":hashes,"initialization":"random","epochs":EPOCHS,"batch":BS,
              "flow":get_native_flow_config("shape"),"trainable":sum(p.numel() for p in params),"train":len(train),"held":len(held),
              "normalization_mean":mean.tolist(),"normalization_std":std.tolist(),
              "loss":"official sparse flow matching MSE, uniform t, sigma_min=1e-5, CFG dropout=.1",
              "support":"true 16^3 sparse encoder support; no true features at inference",
              "condition":"same FDI, margin, jaw points/labels as structure; no actual views",
              "memory":"fixed batch2, activation checkpointing; no elastic controller"}
    if spatial_condition:
        contract.update(experiment="spatial_condition_only",condition="same input FDI, margin, jaw points/labels; deterministic spatial bins and small MLPs",condition_parameters=sum(p.numel() for p in model.condition.parameters())+sum(p.numel() for p in model.proj.parameters()),flow_parameters=sum(p.numel() for p in model.flow.parameters()))
        train20=[];groups=set()
        for i in train:
            if rows[i]["slot"]==0 and rows[i]["group"] not in groups:
                train20.append(i);groups.add(rows[i]["group"])
            if len(train20)==20:break
        assert len(train20)==20
    path=out/"last.pt";start=0;step=0;history=[];best=float("inf")
    if path.exists():
        ck=torch.load(path,map_location="cpu",mmap=True,weights_only=False);assert ck["contract"]==contract
        model.load_state_dict(ck["model"],strict=True);opt.load_state_dict(ck["optimizer"]);clip.load_state_dict(ck["clip"])
        for a,b in zip(ema,ck["ema"]):a.copy_(b)
        start=ck["epoch"];step=ck["step"];history=ck["history"];best=ck["best"]
        assert step==start*(len(train)//BS)
        torch.set_rng_state(ck["cpu_rng"]);torch.cuda.set_rng_state(ck["cuda_rng"]);np.random.set_state(ck["numpy_rng"]);random.setstate(ck["python_rng"])
        del ck
        print("SHAPE_FLOW_RESUME",start,step,flush=True)
    report={**contract,"shape_vae_audit":baseline,"epoch":start,"step":step,"history":history,"complete":start>=EPOCHS}
    save_json(out/"report.json",report)
    print("SHAPE_FLOW_START",json.dumps({k:v for k,v in report.items() if k!="history"}),flush=True)
    for epoch in range(start+1,EPOCHS+1):
        ids=np.random.default_rng(SEED+epoch).permutation(train)
        began=time.perf_counter();sums=torch.zeros((),device="cuda");seen=0
        torch.cuda.reset_peak_memory_stats()
        for pos in range(0,len(ids),BS):
            ix=ids[pos:pos+BS].tolist();x=sparse_batch(rows,cache,ix,mean,std);cond=batch(data,ix)
            opt.zero_grad(set_to_none=True);loss=loss_fn(model,x,cond)
            assert torch.isfinite(loss)
            loss.backward();clip(params,error_if_nonfinite=True,foreach=True);opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(ema,params,.0001);sums+=loss.detach()*len(ix)
            step+=1;seen+=len(ix)
            if step==1 or step%20==0 or seen==len(ids):
                rec={"epoch":epoch,"step":step,"seen":seen,"loss":float(loss),"samples_per_second":seen/(time.perf_counter()-began),"peak_mib":torch.cuda.max_memory_allocated()/2**20}
                print("SHAPE_FLOW_PROGRESS",json.dumps(rec),flush=True);save_json(out/"report.json",{**report,"progress":rec})
        rec={"epoch":epoch,"step":step,"loss":float(sums/seen),"samples_per_second":seen/(time.perf_counter()-began),"peak_mib":torch.cuda.max_memory_allocated()/2**20}
        if epoch==1 or epoch%5==0:
            with torch.no_grad():
                rec["validation"]=validate(model,vae,rows,cache,data,held,mean,std,out,epoch)
                if spatial_condition:rec["train_validation"]=validate(model,vae,rows,cache,data,train20,mean,std,out/"train_eval",epoch)
        history.append(rec);score=rec.get("validation",{}).get("surface_mean_mm",float("inf"));improved=score<best;best=min(best,score)
        ck={"contract":contract,"model":model.state_dict(),"ema":ema,"optimizer":opt.state_dict(),"clip":clip.state_dict(),"epoch":epoch,"step":step,"history":history,"best":best,"cpu_rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state(),"numpy_rng":np.random.get_state(),"python_rng":random.getstate()}
        tmp=out/"last.tmp";torch.save(ck,tmp);tmp.replace(path)
        if improved:
            link=out/"best.tmp";link.unlink(missing_ok=True);os.link(path,link);link.replace(out/"best.pt")
        report.update(epoch=epoch,step=step,history=history,complete=epoch==EPOCHS)
        save_json(out/"report.json",report);print("SHAPE_FLOW_EPOCH",json.dumps(rec,allow_nan=False),flush=True)
    print("SHAPE_FLOW_COMPLETE",json.dumps({"epoch":report["epoch"],"step":report["step"]}),flush=True)

if __name__=="__main__":
    main()
