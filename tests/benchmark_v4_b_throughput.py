"""Measure end-to-end B-arm training throughput, not synthetic GPU FLOPS."""
import gc,json,os,random
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from src.v4_latent import LatentGenerator,RESOLUTION
from src.v4_direct_geometry import patch_frozen_flex_gemm
from src.trellis_shape_vae import load_official_shape_model,DECODER_NAME
from tests.prepare_v4_full50_cache import get_paths,save_json
from tests.train_v4_full50 import get_dataset,get_batch,geometry_batch,support_loss

def main():
    root,digest,rows,unique=get_paths()
    project=Path(os.environ["TF_PROJECT"])
    out=Path(os.environ["TF_RESULTS"]);out.mkdir(parents=True,exist_ok=True)
    source=project/"outputs/regression/runs/v4-full50-geometry-47378099734/best.pt"
    state=torch.load(source,map_location="cpu",weights_only=False)
    assert state["contract"]["mode"]=="geometry" and state["contract"]["manifest_sha256"]==digest
    mean=state["latent_mean"].cuda().float();std=state["latent_std"].cuda().float()
    # Limit benchmark RAM reads to a deterministic representative real subset.
    train=[i for i,r in enumerate(rows) if r["split"]=="train"]
    selected=np.random.default_rng(20261205).choice(train,size=1024,replace=False)
    rows=[rows[i] for i in selected]
    unique={r["cache_key"]:r for r in rows}
    targets,conditions=get_dataset(root,rows,unique)
    torch.set_float32_matmul_precision("high")
    amp=torch.cuda.is_bf16_supported()
    assert amp
    patch_frozen_flex_gemm()
    decoder=load_official_shape_model(DECODER_NAME,cache_dir=os.environ.get("HF_HOME")).cuda().eval().requires_grad_(False)
    decoder.set_resolution(RESOLUTION)
    gpu=torch.cuda.get_device_name(0)
    candidates=[(4,True),(4,False),(8,False),(16,False),(24,False),(32,False),(8,True),(16,True),(24,True),(32,True)]
    if "L40S" in gpu:candidates.extend([(48,True),(48,False),(64,True)])
    report={"gpu":gpu,"checkpoint_epoch":int(state["epoch"]),"manifest_sha256":digest,"results":[]}
    def save():save_json(out/"report.json",report)
    for batchsize,checkpoint in candidates:
        model=opt=None
        row={"batch_size":batchsize,"decoder_activation_checkpoint":checkpoint}
        try:
            gc.collect();torch.cuda.empty_cache()
            for block in decoder.modules():
                if hasattr(block,"use_checkpoint"):block.use_checkpoint=checkpoint
            random.seed(20261205);np.random.seed(20261205);torch.manual_seed(20261205);torch.cuda.manual_seed_all(20261205)
            model=LatentGenerator().cuda();model.load_state_dict(state["model"],strict=True);model.train()
            point=model.condition_encoder.point_encoder
            original=point.forward
            def fp32_points(x,p):
                with torch.autocast(device_type="cuda",enabled=False):return original(x.float(),p.float())
            point.forward=fp32_points
            opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=.01,fused=True)
            steps=20;warmup=4;times=[]
            order=np.random.default_rng(20261205).permutation(len(rows))
            torch.cuda.reset_peak_memory_stats()
            for step in range(steps+warmup):
                ids=np.take(order,np.arange(step*batchsize,(step+1)*batchsize)%len(order))
                torch.cuda.synchronize();start=perf_counter()
                batch,support,target,ts=get_batch(rows,conditions,targets,ids)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
                    logits,pred=model(batch)
                struct,_=support_loss(logits,support)
                geo,_=geometry_batch(decoder,pred,mean,std,ts,support)
                loss=struct+geo
                if step==0:
                    g=torch.autograd.grad(geo,pred,retain_graph=True)[0]
                    assert torch.isfinite(g).all() and g.abs().sum()>0
                    del g
                assert torch.isfinite(loss)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                torch.cuda.synchronize()
                if step>=warmup:times.append(perf_counter()-start)
            reserved=torch.cuda.max_memory_reserved()/2**20
            total=torch.cuda.get_device_properties(0).total_memory/2**20
            row.update(status="ok",steps=steps,samples_per_second=steps*batchsize/sum(times),
                       median_step_seconds=float(np.median(times)),p95_step_seconds=float(np.quantile(times,.95)),
                       peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,peak_reserved_mib=reserved,
                       total_mib=total,loss=float(loss.detach()),safe_headroom=reserved<=total*.85)
        except torch.cuda.OutOfMemoryError as e:
            row.update(status="oom",error=str(e)[:300])
        except Exception as e:
            row.update(status="error",error=str(e))
        finally:
            # Drop autograd references between candidates, including failed allocations.
            model=opt=original=point=batch=support=target=ts=logits=pred=struct=geo=loss=None
            gc.collect();torch.cuda.empty_cache()
        report["results"].append(row);save()
        print("B_THROUGHPUT",json.dumps(row,allow_nan=False),flush=True)
    valid=[r for r in report["results"] if r["status"]=="ok" and r["safe_headroom"]]
    if not valid:raise RuntimeError("no numerically valid configuration with VRAM headroom")
    report["recommended"]=max(valid,key=lambda r:r["samples_per_second"])
    save();print("B_THROUGHPUT_BEST",json.dumps(report["recommended"]),flush=True)

if __name__=="__main__":main()
