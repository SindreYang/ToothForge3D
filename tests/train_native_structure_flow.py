"""原生 TRELLIS.2 Structure Flow：独立训练阶段，不加载微软权重。
以已完成的本地 Structure VAE 普通权重编码真实 FDG；条件编码器和 Flow 从零联合训练。
真实输入仅 FDI、颈缘、牙弓点云；当前缓存无三视图，不伪造视图或冠尺寸。
"""
import copy
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from src.native_flow import build_native_flow, get_native_flow_config
from src.fdi_condition import build_shape_condition_encoder
from src.spatial_condition import SpatialConditionEncoder
from tests.prepare_v4_full50_cache import get_paths,save_json
from tests.train_native_structure_vae import ARGS,REVISION
from trellis2.models import SparseStructureEncoder,SparseStructureDecoder
from trellis2.utils.grad_clip_utils import AdaptiveGradClipper

SEED=20261207
EPOCHS=50
SIGMA=1e-5


class ConditionalFlow(nn.Module):
    def __init__(self, *, compact=False, spatial_condition=False):
        super().__init__()
        self.flow=build_native_flow("structure", compact=compact)
        self.condition=SpatialConditionEncoder() if spatial_condition else build_shape_condition_encoder(image_dim=768)
        self.proj=nn.Linear(512,1024)
        # PTv3 部分与已有真实牙弓实验保持 FP32，避免稀疏算子 AMP 类型不匹配。
        if not spatial_condition:
            point=self.condition.point_encoder
            original=point.forward
            def fp32_points(x,p):
                with torch.autocast(device_type="cuda",enabled=False):
                    return original(x.float(),p.float())
            point.forward=fp32_points

    def encode(self,batch):
        c=self.condition(**batch)
        tokens=torch.cat((c["global_condition"][:,None],c["tokens"]),dim=1)
        mask=torch.cat((torch.ones_like(c["mask"][:,:1]),c["mask"]),dim=1)
        return self.proj(tokens)*mask[...,None]

    def forward(self,x,t,batch,drop):
        c=self.encode(batch)
        return self.flow(x,t,c.masked_fill(drop[:,None,None],0))


def get_data():
    root,digest,rows,unique=get_paths()
    inv=json.loads((root/"inventory.json").read_text())
    assert inv["complete"] and inv["resolution"]==256 and inv["manifest_sha256"]==digest
    path=Path(os.environ["TF_PROJECT"])/"outputs/regression/runs/native-structure-vae-47820886943/last.pt"
    assert json.loads((path.parent/"report.json").read_text())["complete"]
    with path.open("rb") as f: source_hash=hashlib.file_digest(f,"sha256").hexdigest()
    ck=torch.load(path,map_location="cpu",weights_only=False,mmap=True)
    assert ck["epoch"]==50 and ck["contract"]["manifest_sha256"]==digest and ck["contract"]["initialization"]=="random"
    enc=SparseStructureEncoder(in_channels=1,channels=[32,128,512],**ARGS).cuda().eval()
    dec=SparseStructureDecoder(out_channels=1,channels=[512,128,32],**ARGS).cuda().eval()
    enc.load_state_dict(ck["encoder"],strict=True);dec.load_state_dict(ck["decoder"],strict=True)
    del ck
    # 官方 Structure Flow 配置没有 latent normalization，直接使用 posterior mean。
    keys=sorted(unique);mapping={k:i for i,k in enumerate(keys)}
    zs=[];occupancies=[]
    with torch.no_grad():
        for start in range(0,len(keys),8):
            x=np.zeros((len(keys[start:start+8]),1,64,64,64),np.uint8)
            for i,k in enumerate(keys[start:start+8]):
                with np.load(root/(k+".npz"),allow_pickle=False) as a:c=np.unique(a["coords"]//4,axis=0)
                assert len(c) and c.min()>=0 and c.max()<64
                x[i,0,c[:,0],c[:,1],c[:,2]]=1
            g=torch.from_numpy(x).cuda()
            with torch.autocast("cuda",dtype=torch.bfloat16):
                z=enc(g.float().contiguous(memory_format=torch.channels_last_3d),sample_posterior=False)
            assert z.shape[1:]==(8,16,16,16) and torch.isfinite(z).all()
            zs.append(z.float());occupancies.append(g)
    del enc
    z=torch.cat(zs);occ=torch.cat(occupancies)
    del zs,occupancies
    inputs=[]
    for row in rows:
        with np.load(row["file"],allow_pickle=False) as a:
            assert int(a["source_index"])==int(row["source_index"]) and int(a["fdi"])==int(row["fdi"])
            inputs.append((a["jaw_points"],a["jaw_labels"],a["margin_line"],int(a["jaw"]),int(a["target_position"])))
    data={name:torch.from_numpy(np.stack([v[i] for v in inputs])).pin_memory() for i,name in enumerate(("jaw_points","jaw_labels","margin_line","jaw","target_position"))}
    index=torch.tensor([mapping[r["cache_key"]] for r in rows],device="cuda")
    train=[i for i,r in enumerate(rows) if r["split"]=="train"]
    held=[i for i,r in enumerate(rows) if r["split"]=="val" and r["slot"]==0]
    assert len(train)==3640 and len(held)==20 and len(unique)==880
    return digest,source_hash,z,occ,dec,data,index,train,held


def batch(data,ids):
    result={k:v[ids].to("cuda",non_blocking=True) for k,v in data.items()}
    result["jaw"]=result["jaw"].long();result["target_position"]=result["target_position"].long()
    b=len(ids)
    result["view_features"]=torch.zeros(b,3,4,768,device="cuda")
    result["view_mask"]=torch.zeros(b,3,device="cuda",dtype=torch.bool)
    return result


def loss_fn(model,x,cond,*,decoder=None,occupancy=None,details=None):
    # 官方 logitNormal(mean=1,std=1)，sigma_min=1e-5，CFG p_uncond=0.1。
    t=(torch.randn(len(x),device="cuda")+1).sigmoid()
    tv=t[:,None,None,None,None];eps=torch.randn_like(x)
    xt=(1-tv)*x+(SIGMA+(1-SIGMA)*tv)*eps
    target=(1-SIGMA)*eps-x
    drop=torch.rand(len(x),device="cuda")<.1
    with torch.autocast("cuda",dtype=torch.bfloat16):
        pred=model(xt.contiguous(),t*1000,cond,drop)
    flow=F.mse_loss(pred.float(),target)
    if decoder is None:return flow
    # 精确恢复 x0；仅固定已训练解码器权重，保留对输入 latent 的反向传播。
    estimate=(1-SIGMA)*xt-(SIGMA+(1-SIGMA)*tv)*pred.float()
    with torch.autocast('cuda',dtype=torch.bfloat16):
        logits=decoder(estimate.contiguous())
    logits=logits.float();gt=occupancy.float()
    assert logits.shape==gt.shape and logits.requires_grad
    def dice(p,q):
        p,q=p.flatten(1),q.flatten(1)
        return 1-(2*(p*q).sum(1)+1)/(p.sum(1)+q.sum(1)+1)
    # 每例正负类各占一半，防止稀疏表面被背景淹没。
    pos=gt.flatten(1).sum(1).clamp_min(1);neg=(1-gt).flatten(1).sum(1).clamp_min(1)
    bce=.5*((F.softplus(-logits)*gt).flatten(1).sum(1)/pos+(F.softplus(logits)*(1-gt)).flatten(1).sum(1)/neg)
    d64=dice(logits.sigmoid(),gt)
    d16=dice(F.max_pool3d(logits,4,4).sigmoid(),F.max_pool3d(gt,4,4))
    # 无条件 CFG 样本仍保留原始 Flow 监督；几何项只约束有条件样本。
    mask=(~drop).float();denom=mask.sum().clamp_min(1)
    bce,d64,d16=[(v*mask).sum()/denom for v in (bce,d64,d16)]
    if details is not None:
        details.update(flow_mse=flow.detach(),bce64=bce.detach(),dice64=d64.detach(),dice16=d16.detach())
    return flow+.1*(bce+d64+d16)


@torch.no_grad()
def validate(model,dec,z,occ,data,index,held,out,epoch):
    # 仅从高斯噪声和用户条件生成；GT 不进入生成过程。
    model.eval()
    g=torch.Generator(device="cuda").manual_seed(SEED+1)
    results=[];folder=out/"validation"/f"epoch_{epoch:03d}";folder.mkdir(parents=True,exist_ok=True)
    for i in held:
        b=batch(data,[i]);c=model.encode(b)
        x=torch.randn((1,8,16,16,16),generator=g,device="cuda")
        for t in torch.linspace(1.,0.,26,device="cuda")[:-1]:
            with torch.autocast("cuda",dtype=torch.bfloat16):
                v=model.flow(x.contiguous(),t.expand(1)*1000,c)
                u=model.flow(x.contiguous(),t.expand(1)*1000,torch.zeros_like(c))
            # CFG=3，Euler 25 步；每次验证固定种子。
            x=x-.04*(u.float()+3*(v.float()-u.float()))
        with torch.autocast("cuda",dtype=torch.bfloat16):
            p=dec(x)>0
        q=occ[index[[i]]].bool()
        item={"row":i,"finite":bool(torch.isfinite(x).all()),"nonempty":bool(p.any())}
        for size in (64,16):
            a,b=p,q
            if size==16:a=F.max_pool3d(a.float(),4,4)>0;b=F.max_pool3d(b.float(),4,4)>0
            tp=(a&b).sum().float()
            item[str(size)]={"iou":float(tp/(a|b).sum().clamp_min(1)),"precision":float(tp/a.sum().clamp_min(1)),"recall":float(tp/b.sum().clamp_min(1))}
        np.savez_compressed(folder/f"{i}.npz",pred64=p[0,0].cpu().numpy(),gt64=q[0,0].cpu().numpy())
        results.append(item)
    model.train()
    return {"cases":len(results),"finite":sum(r["finite"] for r in results),"nonempty":sum(r["nonempty"] for r in results),
            **{str(s):{k:float(np.mean([r[str(s)][k] for r in results])) for k in ("iou","precision","recall")} for s in (64,16)}}


def main(*, compact=False, geometry=False, spatial_condition=False):
    assert not spatial_condition or (compact and not geometry)
    assert not geometry or compact
    assert torch.cuda.device_count()==1 and "L40S" in torch.cuda.get_device_name(0)
    torch.manual_seed(SEED);random.seed(SEED);np.random.seed(SEED)
    torch.set_float32_matmul_precision("high")
    out=Path(os.environ["TF_RESULTS"]);out.mkdir(parents=True,exist_ok=True)
    digest,source_hash,z,occ,dec,data,index,train,held=get_data()
    model=ConditionalFlow(compact=compact,spatial_condition=spatial_condition).cuda()
    if geometry:dec.eval().requires_grad_(False)
    # 保留已训练 VAE 作为本阶段固定数据编码/验收工具；所有 Flow 和条件网络参数可训练。
    params=list(model.parameters())
    assert all(p.requires_grad for p in params)
    ema=[p.detach().clone() for p in params]
    opt=torch.optim.AdamW(params,lr=1e-4,weight_decay=.01,betas=(.9,.95),eps=1e-8,fused=True)
    clip=AdaptiveGradClipper(max_norm=1.,clip_percentile=95)
    contract={"manifest_sha256":digest,"revision":REVISION,"source_vae_sha256":source_hash,"initialization":"random","epochs":EPOCHS,
              "flow":get_native_flow_config("structure", compact=compact),"trainable":sum(p.numel() for p in params),"train":len(train),"held":len(held),
              "loss":"official flow matching MSE, logitNormal(1,1), sigma_min=1e-5, CFG dropout=.1",
              "condition":"FDI, margin, jaw points/labels; no real view features or explicit dimensions; trainable existing condition encoder",
              "latent":"raw posterior mean; no normalization as in official structure flow config"}
    if compact:
        # 对照仅改变主干容量，固定原版 batch=2 与相同更新次数。
        contract.update(experiment="compact_structure_only", fixed_batch=2,
                        flow_parameters=sum(p.numel() for p in model.flow.parameters()),
                        condition_parameters=sum(p.numel() for p in model.condition.parameters())+sum(p.numel() for p in model.proj.parameters()))
        _,same_digest,rows,_=get_paths();assert same_digest==digest
        train20=[];seen_cases=set()
        for i in train:
            if rows[i]["slot"]==0 and rows[i]["source_index"] not in seen_cases:
                train20.append(i);seen_cases.add(rows[i]["source_index"])
            if len(train20)==20:break
        assert len(train20)==20
    if spatial_condition:
        contract.update(experiment="compact_spatial_condition_only",condition="same input FDI, margin, jaw points/labels; deterministic spatial bins and small MLPs")
    if geometry:
        contract.update(experiment="compact_geometry_supervision",geometry_weights={"bce64":.1,"dice64":.1,"dice16":.1},geometry_target="conditional only; exact x0 estimate; fixed differentiable local Structure Decoder")
    path=out/"last.pt";start=0;step=0;history=[];best=-1.
    if path.exists():
        ck=torch.load(path,map_location="cpu",weights_only=False,mmap=True)
        assert ck["contract"]==contract
        model.load_state_dict(ck["model"],strict=True);opt.load_state_dict(ck["optimizer"]);clip.load_state_dict(ck["clip"])
        for a,b in zip(ema,ck["ema"]):a.copy_(b)
        start=ck["epoch"];step=ck["step"];history=ck["history"];best=ck["best"];bs=ck["batch"];bench=ck["benchmarks"]
        torch.set_rng_state(ck["cpu_rng"]);torch.cuda.set_rng_state(ck["cuda_rng"]);np.random.set_state(ck["numpy_rng"]);random.setstate(ck["python_rng"])
        del ck
        print("SF_RESUME",start,step,bs,flush=True)
    elif compact:
        bs=2;bench=[]
    else:
        bench=[]
        # 真实前后向测吞吐，额外预留 Adam 二阶状态及验证所需空间。
        free,total=torch.cuda.mem_get_info()
        budget=min(torch.cuda.memory_allocated()+free-2*sum(p.numel()*p.element_size() for p in params)-2*1024**3,.86*total)
        for bs in (1,2,4,8,12,16):
            try:
                opt.zero_grad(set_to_none=True);torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
                ids=train[:bs];b=batch(data,ids);x=z[index[ids]]
                loss_fn(model,x,b).backward();opt.zero_grad(set_to_none=True)
                torch.cuda.synchronize();t=time.perf_counter()
                for _ in range(2):
                    loss_fn(model,x,b).backward();opt.zero_grad(set_to_none=True)
                torch.cuda.synchronize();peak=torch.cuda.max_memory_allocated()
                rec={"batch":bs,"samples_per_second":2*bs/(time.perf_counter()-t),"peak_mib":peak/2**20,"safe":peak<=budget}
                bench.append(rec);print("SF_BENCH",json.dumps(rec),flush=True)
                if not rec["safe"]:break
            except torch.cuda.OutOfMemoryError:
                print("SF_BENCH_OOM",bs,flush=True);break
            finally:
                opt.zero_grad(set_to_none=True);torch.cuda.empty_cache()
        safe=[r for r in bench if r["safe"]];assert safe
        bs=max(safe,key=lambda r:r["samples_per_second"])["batch"]
    report={**contract,"batch":bs,"benchmarks":bench,"epoch":start,"step":step,"history":history,"complete":start>=EPOCHS}
    save_json(out/"report.json",report)
    print("SF_START",json.dumps({k:v for k,v in report.items() if k!="history"}),flush=True)
    for epoch in range(start+1,EPOCHS+1):
        ids=np.random.default_rng(SEED+epoch).permutation(train)
        began=time.perf_counter();sums=torch.zeros((),device="cuda");seen=0
        geom_sums={k:torch.zeros((),device='cuda') for k in ('flow_mse','bce64','dice64','dice16')} if geometry else {}
        torch.cuda.reset_peak_memory_stats()
        for pos in range(0,len(ids),bs):
            ix=ids[pos:pos+bs].tolist();b=batch(data,ix);x=z[index[ix]]
            opt.zero_grad(set_to_none=True)
            details={}
            loss=loss_fn(model,x,b,decoder=dec if geometry else None,occupancy=occ[index[ix]] if geometry else None,details=details)
            if not torch.isfinite(loss):raise RuntimeError("nonfinite flow loss")
            loss.backward()
            if geometry and step==start*1820:
                assert all(p.grad is None for p in dec.parameters())
                assert any(p.grad is not None and bool(p.grad.abs().max()>0) for p in model.flow.parameters())
                print('SF_GEOMETRY_GRAD_OK',flush=True)
            clip(params,error_if_nonfinite=True,foreach=True);opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(ema,params,.0001);sums+=loss.detach()*len(ix)
                for k,v in details.items():geom_sums[k]+=v*len(ix)
            step+=1;seen+=len(ix)
            if step%20==0 or seen==len(ids):
                rec={"epoch":epoch,"step":step,"seen":seen,"loss":float(loss),"samples_per_second":seen/(time.perf_counter()-began),"peak_mib":torch.cuda.max_memory_allocated()/2**20}
                if geometry:rec["loss_parts"]={k:float(v) for k,v in details.items()}
                print("SF_PROGRESS",json.dumps(rec),flush=True)
                save_json(out/"report.json",{**report,"progress":rec})
        rec={"epoch":epoch,"step":step,"loss":float(sums/seen),"samples_per_second":seen/(time.perf_counter()-began),"peak_mib":torch.cuda.max_memory_allocated()/2**20}
        if geometry:rec["loss_parts"]={k:float(v/seen) for k,v in geom_sums.items()}
        if epoch==1 or epoch%5==0:
            rec["validation"]=validate(model,dec,z,occ,data,index,held,out,epoch)
            if compact:rec["train_validation"]=validate(model,dec,z,occ,data,index,train20,out/"train_eval",epoch)
        history.append(rec);score=rec.get("validation",{}).get("16",{}).get("iou",-1);improved=score>best;best=max(best,score)
        ck={"contract":contract,"model":model.state_dict(),"ema":ema,"optimizer":opt.state_dict(),"clip":clip.state_dict(),"epoch":epoch,"step":step,"batch":bs,"benchmarks":bench,"history":history,"best":best,"cpu_rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state(),"numpy_rng":np.random.get_state(),"python_rng":random.getstate()}
        tmp=out/"last.tmp";torch.save(ck,tmp);tmp.replace(path)
        if improved:
            link=out/"best.tmp";link.unlink(missing_ok=True);os.link(path,link);link.replace(out/"best.pt")
        report.update(epoch=epoch,step=step,history=history,complete=epoch==EPOCHS);save_json(out/"report.json",report)
        print("SF_EPOCH",json.dumps(rec,allow_nan=False),flush=True)
    print("SF_COMPLETE",json.dumps({"epoch":report["epoch"],"step":report["step"]}),flush=True)


if __name__=="__main__":
    main()
