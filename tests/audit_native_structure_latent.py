"""只读诊断已完成的原生 Structure VAE / Flow；不更新权重。
固定相同20个独立病例，另取20个训练病例诊断泛化差距。
"""
import json
import os
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt
from trellis2.models import SparseStructureEncoder
from tests.train_native_structure_flow import ConditionalFlow, get_data, batch, SEED, SIGMA, ARGS
from tests.prepare_v4_full50_cache import get_paths, save_json


def metrics(pred, gt):
    p,q=pred.bool(),gt.bool()
    result={}
    for size in (64,16):
        a,b=p,q
        if size==16:
            a=F.max_pool3d(a.float(),4,4)>0
            b=F.max_pool3d(b.float(),4,4)>0
        tp=(a&b).sum().float()
        result[str(size)]={"iou":float(tp/(a|b).sum().clamp_min(1)),
                           "precision":float(tp/a.sum().clamp_min(1)),
                           "recall":float(tp/b.sum().clamp_min(1)),
                           "occupancy_ratio":float(a.sum()/b.sum().clamp_min(1))}
    a=p[0,0].cpu().numpy();b=q[0,0].cpu().numpy()
    if a.any() and b.any():
        da=distance_transform_edt(~b)[a];db=distance_transform_edt(~a)[b]
        result["distance_voxels"]={"mean":float((da.mean()+db.mean())/2),
            "p95":float(max(np.quantile(da,.95),np.quantile(db,.95))),
            "precision_within_1":float((da<=1).mean()),"recall_within_1":float((db<=1).mean()),
            "precision_within_2":float((da<=2).mean()),"recall_within_2":float((db<=2).mean())}
    return result


def avg(rows):
    if not rows:return None
    return {k:{m:float(np.mean([r[k][m] for r in rows if k in r])) for m in rows[0][k]}
            for k in rows[0] if all(k in r for r in rows)}


def stats(x):
    v=x.float().permute(1,0,2,3,4).reshape(8,-1)
    mean=v.mean(1);std=v.std(1,unbiased=False)
    corr=torch.corrcoef(v)
    return {"mean":mean.cpu().tolist(),"std":std.cpu().tolist(),"correlation":corr.cpu().tolist(),
            "rms":float(v.square().mean().sqrt()),"abs_p99":torch.quantile(v[:,::17].abs(),.99,dim=1).cpu().tolist()}


@torch.no_grad()
def main():
    assert torch.cuda.device_count()==1 and "L40S" in torch.cuda.get_device_name(0)
    torch.manual_seed(SEED);torch.set_float32_matmul_precision("high")
    out=Path(os.environ["TF_RESULTS"]);out.mkdir(parents=True,exist_ok=False)
    root=Path(os.environ["TF_PROJECT"])/"outputs/regression/runs"
    digest,source_hash,z,occ,dec,data,index,train,held=get_data()
    _,d2,rows,_=get_paths();assert d2==digest
    ck=torch.load(root/"native-structure-flow-47849579308/last.pt",map_location="cpu",weights_only=False,mmap=True)
    assert ck["epoch"]==50 and ck["step"]==91000 and ck["contract"]["source_vae_sha256"]==source_hash and ck["contract"]["manifest_sha256"]==digest
    model=ConditionalFlow().cuda().eval();model.load_state_dict(ck["model"],strict=True);del ck
    ck=torch.load(root/"native-structure-vae-47820886943/last.pt",map_location="cpu",weights_only=False,mmap=True)
    assert ck["epoch"]==50
    enc=SparseStructureEncoder(in_channels=1,channels=[32,128,512],**ARGS).cuda().eval()
    enc.load_state_dict(ck["encoder"],strict=True);del ck
    dec.eval()
    tr=torch.unique(index[train]);va=torch.unique(index[[i for i,r in enumerate(rows) if r["split"]=="val"]])
    assert len(tr)==800 and len(va)==80
    st=stats(z[tr]);sv=stats(z[va])
    print("LATENT_DISTRIBUTION",json.dumps({"train":st,"val":sv},allow_nan=False),flush=True)
    std=torch.tensor(st["std"],device="cuda")[None,:,None,None,None]
    g=torch.Generator(device="cuda").manual_seed(SEED+1)
    noise_gen=torch.Generator(device="cuda").manual_seed(SEED+2)
    train20=[];seen=set()
    for i in train:
        if rows[i]["slot"]==0 and rows[i]["source_index"] not in seen:
            train20.append(i);seen.add(rows[i]["source_index"])
        if len(train20)==20:break
    assert len(train20)==20
    def decode(x):
        with torch.autocast("cuda",dtype=torch.bfloat16):
            p=dec(x)>0
        return p
    def sample(c,x,steps=25,cfg=3.):
        x=x.clone()
        for t in torch.linspace(1.,0.,steps+1,device="cuda")[:-1]:
            with torch.autocast("cuda",dtype=torch.bfloat16):
                v=model.flow(x.contiguous(),t.expand(1)*1000,c)
                if cfg!=1:
                    u=model.flow(x.contiguous(),t.expand(1)*1000,torch.zeros_like(c))
                    v=u.float()+cfg*(v.float()-u.float())
            x=x-v.float()/steps
        assert torch.isfinite(x).all()
        return x
    report={"manifest_sha256":digest,"source_vae_sha256":source_hash,"vae_epoch":50,"flow_epoch":50,
            "train_distribution":st,"val_distribution":sv,"cases":[],"complete":False}
    generated=[];truth=[];post_std=[];post_mean=[];lv_all=[]
    for group,ids in (("held",held),("train",train20)):
        for i in ids:
            gt=occ[index[[i]]].bool();mu=z[index[[i]]]
            with torch.autocast("cuda",dtype=torch.bfloat16):
                _,m,lv=enc(gt.float().contiguous(memory_format=torch.channels_last_3d),sample_posterior=False,return_raw=True)
            assert torch.allclose(m.float(),mu,atol=.03,rtol=.01)
            ps=(.5*lv.float()).exp();eps=torch.randn(mu.shape,generator=noise_gen,device="cuda")
            c=model.encode(batch(data,[i]))
            noise=torch.randn(mu.shape,generator=g,device="cuda")
            pred=sample(c,noise)
            p=decode(pred)
            rec={"group":group,"row":i,"source_index":int(rows[i]["source_index"]),"fdi":int(rows[i]["fdi"]),
                 "reconstruction":metrics(decode(mu),gt),"flow":metrics(p,gt),
                 "posterior_sample":metrics(decode(mu+ps*eps),gt),
                 "flow_latent_rmse":float((pred-mu).square().mean().sqrt()),
                 "flow_latent_channel_rmse":(pred-mu).square().mean((0,2,3,4)).sqrt().cpu().tolist(),
                 "noise_absolute":{},"noise_relative":{},"interpolation":{},"samplers":{}}
            if group=="held":
                generated.append(pred.cpu());truth.append(mu.cpu());post_std.append(ps.cpu());post_mean.append(m.float().cpu());lv_all.append(lv.float().cpu())
                saved=np.load(root/"native-structure-flow-47849579308/validation/epoch_050"/f"{i}.npz",allow_pickle=False)
                assert np.array_equal(saved["gt64"],gt[0,0].cpu().numpy())
                rec["original_flow"]=metrics(torch.from_numpy(saved["pred64"])[None,None].cuda(),gt)
                for sigma in (.01,.05,.1,.2,.5,1.):
                    rec["noise_absolute"][str(sigma)]=metrics(decode(mu+sigma*eps),gt)
                    rec["noise_relative"][str(sigma)]=metrics(decode(mu+sigma*std*eps),gt)
                for alpha in (.25,.5,.75):
                    rec["interpolation"][str(alpha)]=metrics(decode(mu+(pred-mu)*alpha),gt)
                for steps,cfg in ((25,1.),(25,2.),(25,5.),(50,3.),(100,3.)):
                    zz=sample(c,noise,steps,cfg)
                    rec["samplers"][f"{steps}_{cfg:g}"]=metrics(decode(zz),gt)
            report["cases"].append(rec)
            save_json(out/"report.json",report)
            print("LATENT_CASE",group,i,json.dumps({"vae":rec["reconstruction"]["64"],"flow":rec["flow"]["64"],"latent_rmse":rec["flow_latent_rmse"]},allow_nan=False),flush=True)
    h=[r for r in report["cases"] if r["group"]=="held"];t=[r for r in report["cases"] if r["group"]=="train"]
    assert len(h)==len(t)==20
    ps=torch.cat(post_std);m=torch.cat(post_mean);lv=torch.cat(lv_all)
    report["summary"]={
        "held":{k:avg([r[k] for r in h]) for k in ("reconstruction","flow","posterior_sample","original_flow")},
        "train":{k:avg([r[k] for r in t]) for k in ("reconstruction","flow","posterior_sample")},
        "posterior_std_channel_mean":ps.mean((0,2,3,4)).tolist(),
        "posterior_std_channel_median":ps.permute(1,0,2,3,4).reshape(8,-1).median(1).values.tolist(),
        "posterior_kl":float(.5*(m.square()+lv.exp()-lv-1).mean()),
        "generated_distribution":stats(torch.cat(generated)),"held_truth_distribution":stats(torch.cat(truth)),
        "flow_latent_rmse_mean":float(np.mean([r["flow_latent_rmse"] for r in h])),
        "flow_latent_channel_rmse_mean":np.mean([r["flow_latent_channel_rmse"] for r in h],axis=0).tolist(),
        **{k:{j:avg([r[k][j] for r in h]) for j in h[0][k]} for k in ("noise_absolute","noise_relative","interpolation","samplers")}}
    report["complete"]=True;save_json(out/"report.json",report)
    print("LATENT_SUMMARY",json.dumps(report["summary"],allow_nan=False),flush=True)


if __name__=="__main__":
    main()
