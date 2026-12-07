"""原生 Structure VAE。仅复用 FDG 坐标，不读取既有预训练 latent 或权重。
沿用微软公开 SS-VAE 配置（Dice + 0.001 KL、AdamW、EMA、AdaptiveGradClipper），
训练循环适配单张 L40S：BF16 AMP、GPU 数据驻留、批量吞吐实测与原子断点。
"""
import copy
import gc
import json
import math
import os
import random
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from trellis2.models import SparseStructureEncoder, SparseStructureDecoder
from trellis2.utils.grad_clip_utils import AdaptiveGradClipper
from tests.prepare_v4_full50_cache import get_paths, save_json

REVISION="75fbf0183001ed9876c8dbb35de6b68552ee08bd"
EPOCHS=50
SEED=20261207
ARGS=dict(latent_channels=8,num_res_blocks=2,num_res_blocks_middle=2,use_fp16=False)


def data():
    root,digest,rows,unique=get_paths()
    inv=json.loads((root/"inventory.json").read_text())
    assert inv["complete"] and inv["resolution"]==256 and inv["manifest_sha256"]==digest
    keys=sorted(unique)
    # 同一几何的不同条件不重复训练无条件 VAE；每个病例保留四个旋转版本。
    train=[k for k in keys if unique[k]["split"]=="train"]
    val=[k for k in keys if unique[k]["split"]=="val"]
    held=sorted({r["cache_key"] for r in rows if r["split"]=="val" and r["slot"]==0})
    assert len(train)==800 and len(val)==80 and len(held)==20 and set(held)<=set(val)
    def build(ks):
        x=np.zeros((len(ks),1,64,64,64),dtype=np.uint8)
        for i,k in enumerate(ks):
            with np.load(root/(k+".npz"),allow_pickle=False) as a:
                c=a["coords"]
            assert c.ndim==2 and c.shape[1]==3 and len(c) and c.min()>=0 and c.max()<256
            c=np.unique(c//4,axis=0)
            x[i,0,c[:,0],c[:,1],c[:,2]]=1
        return torch.from_numpy(x).cuda()
    return digest,build(train),build(val),[val.index(k) for k in held]


def models():
    e=SparseStructureEncoder(in_channels=1,channels=[32,128,512],**ARGS).cuda()
    d=SparseStructureDecoder(out_channels=1,channels=[512,128,32],**ARGS).cuda()
    # AMP 负责低精度，参数与优化器保持 FP32。
    for m in (e,d):
        m.to(memory_format=torch.channels_last_3d)
        assert all(p.requires_grad for p in m.parameters())
    return e,d


def losses(e,d,x):
    x=x.float().contiguous(memory_format=torch.channels_last_3d)
    with torch.autocast("cuda",dtype=torch.bfloat16):
        z,mu,lv=e(x,sample_posterior=True,return_raw=True)
        logits=d(z)
    assert z.shape[1:]==(8,16,16,16) and logits.shape==x.shape
    # 官方 Dice 的全 batch 归约，FP32 避免大网格低精度求和溢出。
    y=logits.float().sigmoid()
    dice=1-(2*(y*x).sum()+1)/(y.sum()+x.sum()+1)
    mu,lv=mu.float(),lv.float()
    kl=.5*(mu.square()+lv.exp()-lv-1).mean()
    return dice+.001*kl,dice,kl


def tune(e,d,train,params):
    free,total=torch.cuda.mem_get_info()
    reserve=2*sum(p.numel()*p.element_size() for p in params)+1024**3
    budget=torch.cuda.memory_allocated()+free-reserve
    budget=min(budget,.86*total)
    timings=[]
    # 选择实际样本/秒最大且满足显存余量的批次，不强制填满显存。
    for bs in (4,8,12,16,24,32,48):
        try:
            e.zero_grad(set_to_none=True);d.zero_grad(set_to_none=True)
            torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
            for _ in range(2):
                loss,_,_=losses(e,d,train[:bs]);loss.backward()
                e.zero_grad(set_to_none=True);d.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            t=time.perf_counter()
            for _ in range(3):
                loss,_,_=losses(e,d,train[:bs]);loss.backward()
                e.zero_grad(set_to_none=True);d.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            peak=torch.cuda.max_memory_allocated()
            rec={"batch":bs,"samples_per_second":bs*3/(time.perf_counter()-t),"peak_mib":peak/2**20,"safe":peak<=budget}
            timings.append(rec);print("SS_BENCH",json.dumps(rec),flush=True)
            if not rec["safe"]:break
        except torch.cuda.OutOfMemoryError:
            print("SS_BENCH_OOM",bs,flush=True)
            break
        finally:
            e.zero_grad(set_to_none=True);d.zero_grad(set_to_none=True)
            gc.collect();torch.cuda.empty_cache()
    good=[r for r in timings if r["safe"]]
    assert good,"No safe batch"
    return max(good,key=lambda r:r["samples_per_second"])["batch"],timings


@torch.no_grad()
def validate(e,d,data,bs):
    e.eval();d.eval()
    vals={64:[],16:[]}
    for x in data.split(min(bs,8)):
        x=x.float().contiguous(memory_format=torch.channels_last_3d)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            z=e(x,sample_posterior=False)
            pred=d(z)>0
        for size in (64,16):
            a,b=pred,x.bool()
            if size==16:
                a=F.max_pool3d(a.float(),4,4)>0
                b=F.max_pool3d(b.float(),4,4)>0
            a,b=a.flatten(1),b.flatten(1)
            tp=(a&b).sum(1).float();npred=a.sum(1).float();ngt=b.sum(1).float()
            vals[size].append(torch.stack([tp/(npred+ngt-tp).clamp_min(1),tp/npred.clamp_min(1),tp/ngt.clamp_min(1),npred/ngt.clamp_min(1)],dim=1).cpu())
    e.train();d.train()
    return {str(k):dict(zip(("iou","precision","recall","occupancy_ratio"),torch.cat(v).mean(0).tolist())) for k,v in vals.items()}


def main():
    assert torch.cuda.device_count()==1 and "L40S" in torch.cuda.get_device_name(0)
    assert torch.cuda.is_bf16_supported()
    torch.manual_seed(SEED);np.random.seed(SEED);random.seed(SEED)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=True
    torch.set_float32_matmul_precision("high")
    out=Path(os.environ["TF_RESULTS"]);out.mkdir(parents=True,exist_ok=True)
    digest,train,val,held=data()
    e,d=models()
    params=list(e.parameters())+list(d.parameters())
    em,dm=copy.deepcopy(e).eval(),copy.deepcopy(d).eval()
    ema_params=list(em.parameters())+list(dm.parameters())
    for p in ema_params:p.requires_grad_(False)
    opt=torch.optim.AdamW(params,lr=1e-4,weight_decay=0.,fused=True)
    clip=AdaptiveGradClipper(max_norm=1.,clip_percentile=95)
    contract={"manifest_sha256":digest,"revision":REVISION,"initialization":"random","epochs":EPOCHS,
              "train":len(train),"val":len(val),"held":len(held),"input_resolution":64,"latent":[8,16,16,16],
              "occupancy":"max pool raw FDG coords 256 to 64; later pool decoder occupancy to 16",
              "loss":"official dice + 0.001 KL","precision":"bf16 autocast / fp32 master",
              "trainable":sum(p.numel() for p in params),"ema":.9999,"lr":1e-4}
    path=out/"last.pt"
    history=[];best=-1.;start=0;step=0
    if path.exists():
        ck=torch.load(path,map_location="cpu",weights_only=False)
        assert ck["contract"]==contract
        for m,k in ((e,"encoder"),(d,"decoder"),(em,"encoder_ema"),(dm,"decoder_ema")):m.load_state_dict(ck[k],strict=True)
        opt.load_state_dict(ck["optimizer"]);clip.load_state_dict(ck["clip"])
        bs=ck["batch"];timings=ck["timings"];history=ck["history"];best=ck["best"];start=ck["epoch"];step=ck["step"]
        torch.set_rng_state(ck["cpu_rng"]);torch.cuda.set_rng_state(ck["cuda_rng"])
        np.random.set_state(ck["numpy_rng"]);random.setstate(ck["python_rng"])
        del ck
        print("SS_RESUME",start,step,bs,flush=True)
    else:
        bs,timings=tune(e,d,train,params)
    report={**contract,"batch":bs,"benchmarks":timings,"epoch":start,"step":step,"history":history,"complete":start>=EPOCHS}
    save_json(out/"report.json",report)
    print("SS_START",json.dumps({k:v for k,v in report.items() if k!="history"}),flush=True)
    for epoch in range(start+1,EPOCHS+1):
        t=time.perf_counter();torch.cuda.reset_peak_memory_stats()
        sums=torch.zeros(3,device="cuda");seen=0
        for ids in torch.randperm(len(train),device="cuda").split(bs):
            opt.zero_grad(set_to_none=True)
            loss,di,kl=losses(e,d,train[ids])
            if not torch.isfinite(loss):raise RuntimeError("nonfinite training loss")
            loss.backward()
            clip(params,error_if_nonfinite=True,foreach=True)
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(ema_params,params,.0001)
                sums+=torch.stack([loss.detach(),di.detach(),kl.detach()])*len(ids)
            step+=1;seen+=len(ids)
            if step%20==0 or seen==len(train):
                rec={"epoch":epoch,"step":step,"seen":seen,"loss":float(loss),"dice":float(di),"kl":float(kl),"samples_per_second":seen/(time.perf_counter()-t),"peak_mib":torch.cuda.max_memory_allocated()/2**20}
                print("SS_PROGRESS",json.dumps(rec),flush=True)
                save_json(out/"report.json",{**report,"progress":rec})
        torch.cuda.synchronize()
        rec={"epoch":epoch,"step":step,"loss":(sums/seen).cpu().tolist(),"samples_per_second":seen/(time.perf_counter()-t),"peak_mib":torch.cuda.max_memory_allocated()/2**20}
        if epoch==1 or epoch%5==0:
            rec["validation"]=validate(e,d,val,bs)
            rec["held20"]=validate(e,d,val[held],bs)
            rec["ema_validation"]=validate(em,dm,val,bs)
        history.append(rec)
        score=rec.get("validation",{}).get("64",{}).get("iou",-1)
        improved=score>best
        best=max(best,score)
        ck={"contract":contract,"encoder":e.state_dict(),"decoder":d.state_dict(),"encoder_ema":em.state_dict(),"decoder_ema":dm.state_dict(),"optimizer":opt.state_dict(),"clip":clip.state_dict(),"epoch":epoch,"step":step,"batch":bs,"timings":timings,"history":history,"best":best,"cpu_rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state(),"numpy_rng":np.random.get_state(),"python_rng":random.getstate()}
        tmp=out/"last.tmp"
        torch.save(ck,tmp);tmp.replace(path)
        if improved:
            link=out/"best.tmp"
            link.unlink(missing_ok=True)
            os.link(path,link);link.replace(out/"best.pt")
        report.update(epoch=epoch,step=step,history=history,complete=epoch==EPOCHS)
        save_json(out/"report.json",report)
        print("SS_EPOCH",json.dumps(rec,allow_nan=False),flush=True)
    print("SS_COMPLETE",json.dumps({"epoch":report["epoch"],"step":report["step"],"final":history[-1]},allow_nan=False),flush=True)


if __name__=="__main__":
    main()
