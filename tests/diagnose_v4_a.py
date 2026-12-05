"""Read-only A checkpoint diagnostics on the spare RTX4090.
Compare eval precision, BN batch statistics and train-mode stochasticity.
Neither checkpoint nor live training process is modified.
"""
import json, os, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from src.v4_latent import LatentGenerator,metrics,ARCHITECTURE,RESOLUTION
from src.trellis_shape_vae import OfficialShapeVAE,load_official_shape_model,DECODER_NAME
from tests.prepare_v4_full50_cache import get_paths,save_json
from tests.train_v4_full50 import get_batch,get_dataset
from tests.audit_trellis_shape_vae import measure,write_ply

def seed(n):
    random.seed(n);np.random.seed(n);torch.manual_seed(n);torch.cuda.manual_seed_all(n)

def main():
    root,digest,rows,unique=get_paths()
    project=Path(os.environ["TF_PROJECT"])
    src=project/"outputs/regression/runs/v4-full50-latent-47484779297"
    out=Path(os.environ["TF_RESULTS"]);out.mkdir(parents=True,exist_ok=True)
    # Atomic rename in training means each open reads one complete checkpoint.
    assert torch.cuda.device_count()==1 and "4090" in torch.cuda.get_device_name(0)
    targets,conditions=get_dataset(root,rows,unique)
    val=[i for i,r in enumerate(rows) if r["split"]=="val"]
    held=sorted([i for i in val if rows[i]["slot"]==0],key=lambda i:(rows[i]["fdi"],rows[i]["source_index"]))
    train=[i for i,r in enumerate(rows) if r["split"]=="train"]
    calibration=np.random.default_rng(20261205).choice(train,size=128,replace=False)
    assert len(held)==20 and len(val)==365
    decoder=load_official_shape_model(DECODER_NAME,cache_dir=os.environ.get("HF_HOME")).cuda().eval().requires_grad_(False)
    vae=OfficialShapeVAE(nn.Identity(),decoder)
    model=LatentGenerator().cuda().eval()
    point=model.condition_encoder.point_encoder
    original=point.forward
    def fp32_points(x,p):
        with torch.autocast(device_type="cuda",enabled=False):return original(x.float(),p.float())
    point.forward=fp32_points
    bn={n:m for n,m in model.named_modules() if isinstance(m,nn.modules.batchnorm._BatchNorm)}
    result={"checkpoints":{},"train_calibration_conditions":128,"validation_conditions":365}
    def save():save_json(out/"report.json",result)
    def evaluate(mean,std,amp,mode,indices):
        # BN training uses batch statistics only, no persistent changes.
        model.eval()
        if mode=="bn_batch":
            for m in bn.values():m.train()
        accum={};tokens=[];max_logit=0.;finite=True
        with torch.no_grad():
            for pos in range(0,len(indices),4):
                ids=indices[pos:pos+4]
                seed(20261205+pos)
                batch,support,target,_=get_batch(rows,conditions,targets,ids)
                with torch.autocast(device_type="cuda",dtype=torch.bfloat16,enabled=amp):
                    logits,pred=model(batch)
                if not torch.isfinite(logits).all() or not torch.isfinite(pred).all():
                    finite=False;break
                max_logit=max(max_logit,float(logits.float().abs().max()))
                tokens.extend((logits.float()>0).sum(1).cpu().tolist())
                for j in range(len(ids)):
                    for k,v in metrics(logits[j:j+1],pred[j:j+1],support[j:j+1],target[j:j+1],mean,std).items():
                        accum[k]=accum.get(k,0.)+v
        return {"finite":finite,"cases":len(tokens),"max_abs_logit":max_logit,
                "empty_predictions":sum(x==0 for x in tokens),
                "mean_predicted_tokens":float(np.mean(tokens)) if tokens else None,
                **({k:v/len(tokens) for k,v in accum.items()} if tokens else {})}
    def bn_stats():
        ans={}
        for n,m in bn.items():
            if m.running_var is None:continue
            v=m.running_var.detach().float();mu=m.running_mean.detach().float()
            ans[n]={"finite":bool(torch.isfinite(v).all() and torch.isfinite(mu).all()),
                    "var_min":float(v.min()),"var_max":float(v.max()),
                    "var_below_1e-6":int((v<1e-6).sum()),"mean_abs_max":float(mu.abs().max()),
                    "batches":int(m.num_batches_tracked)}
        return ans
    def restore_buffers(buffers):
        with torch.no_grad():
            for n,b in model.named_buffers():
                if n in buffers:b.copy_(buffers[n])
        model.eval()
    def infer(mean,std,tag):
        model.eval();rr=[];errors=[]
        folder=out/tag;folder.mkdir(exist_ok=True)
        for i in held:
            try:
                seed(20261205+i)
                batch,_,_,ts=get_batch(rows,conditions,targets,[i])
                with torch.no_grad(),torch.autocast(device_type="cuda",dtype=torch.bfloat16,enabled=True):
                    logits,pred=model(batch)
                coords,feat=model.get_sparse(logits,pred,mean,std)
                t=ts[0]
                dv,df=vae.decode_latent(coords,feat,resolution=RESOLUTION,center_mm=t["center_mm"],scale_mm=t["scale_mm"])
                with np.load(rows[i]["target"],allow_pickle=False) as z:
                    geom=measure(z["vertices"],z["faces"],z["margin_line"],dv,df)
                write_ply(folder/f'case_{rows[i]["source_index"]}.ply',dv.cpu().numpy(),df.cpu().numpy())
                rr.append({"case":int(rows[i]["source_index"]),**geom})
            except Exception as e:errors.append({"case":int(rows[i]["source_index"]),"error":str(e)})
        return {"cases":len(rr),"errors":errors,"rows":rr,
                "mean_surface_p95_mm":float(np.mean([x["surface_p95_mm"] for x in rr])) if rr else None,
                "mean_margin_max_mm":float(np.mean([x["margin_to_surface_max_mm"] for x in rr])) if rr else None,
                "topology_pass":sum(x["topology_pass"] for x in rr)}
    for name in ("best","last"):
        checkpoint=src/(name+".pt")
        state=torch.load(checkpoint,map_location="cpu",weights_only=False)
        assert state["contract"]["architecture"]==ARCHITECTURE and state["contract"]["mode"]=="latent" and state["contract"]["manifest_sha256"]==digest
        model.load_state_dict(state["model"],strict=True)
        mean=state["latent_mean"].cuda().float();std=state["latent_std"].cuda().float()
        epoch=int(state["epoch"]);del state
        buffers={n:b.detach().clone() for n,b in model.named_buffers()}
        data={"epoch":epoch,"bn_stats":bn_stats(),"eval_bf16":evaluate(mean,std,True,"eval",val),
              "eval_fp32":evaluate(mean,std,False,"eval",val)}
        data["bn_batch_fp32"]=evaluate(mean,std,False,"bn_batch",val)
        restore_buffers(buffers)
        data["raw_geometry"]=infer(mean,std,name+"_raw")
        # Recalibrate BN exclusively with 128 TRAIN conditions; no optimizer,
        # no validation statistics, dropout stays disabled, no weight changes.
        model.eval()
        for m in bn.values():m.reset_running_stats();m.momentum=None;m.train()
        with torch.no_grad():
            for pos in range(0,len(calibration),4):
                seed(20261205+pos)
                batch,_,_,_=get_batch(rows,conditions,targets,calibration[pos:pos+4])
                model(batch)
        model.eval()
        data["calibrated_bn_stats"]=bn_stats()
        data["calibrated_eval_fp32"]=evaluate(mean,std,False,"eval",val)
        data["calibrated_eval_bf16"]=evaluate(mean,std,True,"eval",val)
        data["calibrated_geometry"]=infer(mean,std,name+"_bn_calibrated")
        restore_buffers(buffers)
        result["checkpoints"][name]=data;save()
        print("A_DIAGNOSTIC",name,json.dumps({k:({x:y for x,y in v.items() if x not in ("rows","errors")} if isinstance(v,dict) else v) for k,v in data.items() if k not in ("bn_stats","calibrated_bn_stats")},allow_nan=False),flush=True)
    print("A_DIAGNOSTIC_COMPLETE",flush=True)

if __name__=="__main__":main()
