"""Sequential 200-epoch B5-C/D comparison, frozen VAE, fixed 200/20 split."""
import gc
import hashlib
import json
import os
import random
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from src.v5_hybrid import HybridGenerator, distribution_loss
from tests.fit_v4_b3_guided import (
    get_paths, save_json, RESOLUTION, load_official_shape_model, DECODER_NAME,
    OfficialShapeVAE, patch_frozen_flex_gemm, get_batch, write_ply, metrics,
    evaluate, free_topology, support_loss, save_checkpoint, cameras, loss_views, WEIGHTS,
)
from tests.fit_v4_b3_nvdiffrast import render, gate
from tests.train_v4_b4_late50 import guided_geometry_multi
from tests.train_v4_bc50 import get_dataset
from tests.eval_v4_b4b_weights import summarize

BATCH, EPOCHS, SEED = 8, 200, 20261206
FLOW_STEPS = 8
WEIGHT = dict(latent=1., mean=.1, std=.1, covariance=.01, geometry=.1, views=.1, flow_endpoint=.25, background_flow=.05)

def main():
    mode = os.environ["TF_B5_MODE"]
    assert mode in ("c", "d")
    assert torch.cuda.device_count() == 1 and "RTX 4090" in torch.cuda.get_device_name(0)
    torch.set_float32_matmul_precision("high")
    root, digest, rows, unique = get_paths()
    assert digest == "58647014ce10d0fa33fb1486cea7933b05b471996c126fc639345d27cfba2126"
    inventory = json.loads((root / "inventory.json").read_text())
    stats = json.loads((root / "statistics.json").read_text())
    assert inventory["complete"] and not inventory["errors"] and len(inventory["targets"]) == 880
    for key in ("manifest_sha256", "policy", "resolution", "weight_revision", "encoder_config_revision"):
        assert inventory[key] == stats[key]
    assert inventory["manifest_sha256"] == digest
    project = Path(os.environ["TF_PROJECT"])
    out = Path(os.environ["TF_RESULTS"])
    out.mkdir(parents=True, exist_ok=True)
    source = project / "outputs/regression/runs/v4-full50-geometry-47378099734/best.pt"
    with source.open("rb") as stream:
        source_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    assert source_sha == "a19083927166fd28669598a8559676d539f2b3dcfacec820448b083a2fe72b11"
    train = [i for i,r in enumerate(rows) if r["split"] == "train"]
    val = [i for i,r in enumerate(rows) if r["split"] == "val"]
    held = [i for i in val if rows[i]["slot"] == 0]
    assert (len(train),len(val),len(held)) == (3640,365,20)
    steps = len(train)//BATCH
    contract = dict(mode=mode, seed=SEED, epochs=EPOCHS, batch=BATCH, steps=steps,
                    manifest_sha256=digest, source_sha256=source_sha,
                    commit=os.environ["GITHUB_SHA"], weights=WEIGHT, lr=1e-4,
                    flow_steps=FLOW_STEPS, decoder_revision="75fbf0183001ed9876c8dbb35de6b68552ee08bd",
                    geometry_scope="two rotating samples per batch, frozen official decoder with GT routing")
    cp = out / "last.pt"
    report = dict(contract=contract, complete=False, phase="initialize", history=[], errors=[])
    if cp.is_file():
        resume = torch.load(cp, map_location="cpu", weights_only=False)
        assert resume["contract"] == contract, "checkpoint contract mismatch"
        assert resume["epoch"] >= 1
        if resume["epoch"] == EPOCHS+1:
            assert resume["next_step"] == 0 and resume["report"]["history"][-1]["epoch"] == EPOCHS
            report = resume["report"]
            assert report["history"][-1]["geometry"]["cases"] == 20
            report.update(complete=True,phase="complete")
            save_json(out/"report.json",report)
            print("B5_ALREADY_COMPLETE",mode,flush=True)
            return
    else:
        resume = None
    gate()
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    initial = torch.load(source,map_location="cpu",weights_only=False)
    assert initial["contract"]["manifest_sha256"] == digest
    mean = initial["latent_mean"].cuda().float(); std = initial["latent_std"].cuda().float()
    assert torch.equal(mean.cpu(),torch.tensor(stats["mean"],dtype=torch.float32))
    assert torch.equal(std.cpu(),torch.tensor(stats["std"],dtype=torch.float32))
    model = HybridGenerator(mode).cuda()
    mismatch = model.load_state_dict(initial["model"],strict=False)
    assert not mismatch.unexpected_keys and mismatch.missing_keys
    assert all(n.startswith(("local.","local_norm.","mix_logit","flow_")) for n in mismatch.missing_keys), mismatch
    del initial
    point = model.condition_encoder.point_encoder
    original = point.forward
    def fp32_points(x,p):
        with torch.autocast(device_type="cuda",enabled=False):
            return original(x.float(),p.float())
    point.forward = fp32_points
    decoder = load_official_shape_model(DECODER_NAME,cache_dir=os.environ["HF_HOME"]).cuda().eval().requires_grad_(False)
    decoder.set_resolution(RESOLUTION)
    vae = OfficialShapeVAE(torch.nn.Identity(),decoder)
    patch_frozen_flex_gemm()
    for block in decoder.modules():
        if hasattr(block,"use_checkpoint"):block.use_checkpoint=True
    assert not any(p.requires_grad for p in decoder.parameters())
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params,lr=1e-4,weight_decay=.01,fused=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EPOCHS,eta_min=1e-6)
    scale = 256.; overflows = 0; stable = 0
    start_epoch = 1; start_step = 0; running = {}; best = None
    if resume is not None:
        model.load_state_dict(resume["model"],strict=True)
        opt.load_state_dict(resume["optimizer"]); scheduler.load_state_dict(resume["scheduler"])
        start_epoch = resume["epoch"]; start_step = resume["next_step"]; running = resume["running"]; best = resume["best"]
        report = resume["report"]; scale = resume["scale"]; overflows = resume["overflows"]; stable = resume["stable"]
        random.setstate(resume["rng"]["python"]);np.random.set_state(resume["rng"]["numpy"])
        torch.set_rng_state(resume["rng"]["torch"]);torch.cuda.set_rng_state(resume["rng"]["cuda"])
        del resume; gc.collect()
    targets,conditions = get_dataset(root,rows,unique)
    report.update(phase="train", trainable_parameters=sum(p.numel() for p in params),
                  frozen_decoder_parameters=sum(p.numel() for p in decoder.parameters()),
                  resume_epoch=start_epoch,resume_step=start_step)
    def save():save_json(out/"report.json",report)
    def persist(epoch,next_step,running):
        save_checkpoint(cp,dict(contract=contract,model=model.state_dict(),optimizer=opt.state_dict(),
            scheduler=scheduler.state_dict(),epoch=epoch,next_step=next_step,running=running,best=best,
            report=report,scale=scale,stable=stable,overflows=overflows,latent_mean=mean.cpu(),latent_std=std.cpu(),
            rng=dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state())))
    save()
    print("B5_SETUP",json.dumps({k:report[k] for k in ("contract","trainable_parameters","frozen_decoder_parameters","resume_epoch","resume_step")}),flush=True)
    cam = cameras()
    @torch.no_grad()
    def reference(i,t):
        with np.load(rows[i]["target"],allow_pickle=False) as a:
            v = torch.as_tensor(a["vertices"],device="cuda",dtype=torch.float32)
            f = torch.as_tensor(a["faces"],device="cuda",dtype=torch.long)
        center = torch.as_tensor(t["center_mm"],device="cuda",dtype=torch.float32)
        return render((v-center)/t["scale_mm"],f,cam,False)
    @torch.no_grad()
    def validate(epoch):
        model.eval(); items=[]; errors=[]; isolated=[]
        folder = out/"validation"/f"epoch_{epoch:03d}"; folder.mkdir(parents=True,exist_ok=True)
        for j,i in enumerate(held):
            try:
                batch,support,target,ts = get_batch(rows,conditions,targets,[i])
                t=ts[0]
                torch.cuda.synchronize(); started=time.perf_counter()
                with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
                    logits,fused,cond=model.encode(batch)
                    if mode=="c": pred=model.latent(fused)
                    else:
                        rng=torch.Generator(device="cuda").manual_seed(SEED+j)
                        noise=torch.randn((1,4096,32),device="cuda",generator=rng)
                        pred=model.sample(fused,cond,noise,FLOW_STEPS)
                c,z=model.get_sparse(logits,pred,mean,std)
                dv,df=vae.decode_latent(c,z,resolution=RESOLUTION,center_mm=t["center_mm"],scale_mm=t["scale_mm"])
                torch.cuda.synchronize(); ms=(time.perf_counter()-started)*1000
                with np.load(rows[i]["target"],allow_pickle=False) as a:
                    v,f,m=a["vertices"],a["faces"],a["margin_line"]
                    geom=evaluate(v,f,m,dv,df)
                topo=free_topology(model,decoder,logits,pred,mean,std,t)
                item={**geom,"topology":topo,**metrics(logits,pred,support,target,mean,std),"inference_ms":ms}
                write_ply(folder/f"case_{j+1:02d}_FDI{rows[i]['fdi']}.ply",dv.cpu().numpy(),df.cpu().numpy())
                items.append(item)
                gt_logits=torch.where(support,20.,-20.)
                c,z=model.get_sparse(gt_logits,pred,mean,std)
                ov,of=vae.decode_latent(c,z,resolution=RESOLUTION,center_mm=t["center_mm"],scale_mm=t["scale_mm"])
                iso=evaluate(v,f,m,ov,of)
                isolated.append(dict(p95=iso["surface_p95_mm"],area=iso["largest_area_fraction"]))
            except Exception as e:
                errors.append({"case":j+1,"type":type(e).__name__})
                if isinstance(e,torch.cuda.OutOfMemoryError):torch.cuda.empty_cache()
        result={**summarize(items,20),"errors":errors,
                "gt_support_cases":len(isolated),
                "gt_support_p95_mm":float(np.mean([x["p95"] for x in isolated])) if isolated else None,
                "gt_support_area":float(np.mean([x["area"] for x in isolated])) if isolated else None}
        print("B5_VALIDATION",mode,epoch,json.dumps(result,allow_nan=False),flush=True)
        return result
    for epoch in range(start_epoch,EPOCHS+1):
        order=np.random.default_rng(SEED+epoch).permutation(train)
        begin=start_step if epoch==start_epoch else 0
        if not begin:running={}
        started=time.perf_counter();torch.cuda.reset_peak_memory_stats()
        for step in range(begin,steps):
            ids=order[step*BATCH:(step+1)*BATCH]
            batch,support,target,ts=get_batch(rows,conditions,targets,ids)
            j=(step+epoch)%4
            chosen=[j,j+4]
            gts=[reference(int(ids[k]),ts[k]) for k in chosen]
            target_norm=torch.where(support[...,None],(target.float()-mean)/std,0.)
            # Keep flow noise and time fixed on overflow retry.
            noise=torch.randn_like(target_norm) if mode=="d" else None
            t=torch.rand(BATCH,device="cuda") if mode=="d" else None
            for retry in range(8):
                model.train(); opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda",dtype=torch.bfloat16):
                    logits,fused,cond=model.encode(batch)
                    if mode=="c":
                        pred=model.latent(fused).float()
                    else:
                        xt=(1-t[:,None,None])*noise+t[:,None,None]*target_norm
                        velocity=model.velocity(xt,t,fused,cond).float()
                        pred=xt+(1-t[:,None,None])*velocity
                base,terms=support_loss(logits,support)
                latent=F.smooth_l1_loss(pred[support],target_norm[support],beta=.1)
                moment=distribution_loss(pred,target_norm,support)
                terms.update(latent=latent,mean=moment[0],std=moment[1],covariance=moment[2])
                loss=base+WEIGHT["mean"]*moment[0]+WEIGHT["std"]*moment[1]+WEIGHT["covariance"]*moment[2]
                if mode=="c":loss=loss+WEIGHT["latent"]*latent
                else:
                    true_velocity=target_norm-noise
                    flow=F.mse_loss(velocity[support],true_velocity[support])
                    background=F.mse_loss(velocity[~support],true_velocity[~support])
                    terms.update(flow=flow,background_flow=background)
                    loss=loss+flow+WEIGHT["background_flow"]*background+WEIGHT["flow_endpoint"]*latent
                geo,gterms,meshes=guided_geometry_multi(decoder,pred[chosen],mean,std,[ts[k] for k in chosen],support[chosen],(0,1))
                terms.update(gterms)
                views={}
                for (v,f),gt in zip(meshes,gts,strict=True):
                    _,vt=loss_views(render(v,f,cam,True),gt)
                    for key,value in vt.items():views[key]=views.get(key,0)+value/2
                terms.update(views)
                loss=loss+WEIGHT["geometry"]*geo+WEIGHT["views"]*sum(WEIGHTS[k]*v for k,v in views.items())
                assert torch.isfinite(loss),"nonfinite loss"
                (loss*scale).backward()
                active=[p for p in params if p.grad is not None]
                for p in active:p.grad.div_(scale)
                if active and bool(torch.stack([torch.isfinite(p.grad).all() for p in active]).all()):
                    norm=torch.nn.utils.clip_grad_norm_(active,1.,error_if_nonfinite=True)
                    if epoch==1 and step==0:
                        keys={"support":model.structure.weight,"fusion":model.mix_logit,
                              "conv":model.local[0].weight,"latent_or_flow":model.latent[-1].weight if mode=="c" else model.flow_output.weight}
                        grad={k:float(p.grad.float().norm()) if p.grad is not None else 0. for k,p in keys.items()}
                        assert all(v>0 for v in grad.values()),grad
                        print("B5_GRADIENT_OK",mode,json.dumps(grad),flush=True)
                    opt.step();stable+=1
                    if stable>=100:scale=min(256.,scale*2);stable=0
                    break
                overflows+=1;stable=0;scale/=2
                print("B5_OVERFLOW",mode,epoch,step,retry,scale,flush=True)
                assert scale>=.015625
                del loss,geo,gterms,meshes,vt,views,terms
            else:raise RuntimeError("gradient overflow retries exhausted")
            values={"loss":float(loss.detach()),**{k:float(v.detach()) for k,v in terms.items()}}
            for k,v in values.items():running[k]=running.get(k,0.)+v
            if step==0 or (step+1)%25==0 or step+1==steps:
                report["latest"]=dict(epoch=epoch,step=step+1,steps_per_epoch=steps,**values,
                    peak_mib=torch.cuda.max_memory_allocated()/2**20,reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                    overflow_count=overflows,loss_scale=scale,gradient_norm=float(norm),
                    alpha=float(model.mix_logit.detach().sigmoid().mean()),elapsed_seconds=time.perf_counter()-started)
                save();print("B5_PROGRESS",mode,json.dumps(report["latest"],allow_nan=False),flush=True)
            if step==0 or (step+1)%100==0:persist(epoch,step+1,running)
        scheduler.step()
        item={"epoch":epoch,"train":{k:v/steps for k,v in running.items()},"seconds":time.perf_counter()-started}
        if epoch==1 or epoch%5==0:
            geom=validate(epoch);item["geometry"]=geom
            if geom["cases"]==20 and not geom["errors"]:
                score=[-geom["qualified_cases"],geom["mean_surface_p95_mm"],geom["mean_margin_max_mm"],-geom["recall_quads"]]
                if best is None or score<best:
                    best=score
                    save_checkpoint(out/"best.pt",dict(contract=contract,model=model.state_dict(),epoch=epoch,
                        latent_mean=mean.cpu(),latent_std=std.cpu(),geometry=geom,selection_score=best))
        report["history"].append(item)
        report["latest"]={**item,"step":steps,"steps_per_epoch":steps}
        save();persist(epoch+1,0,{})
        print("B5_EPOCH",mode,json.dumps({k:v for k,v in item.items() if k!="geometry"}),flush=True)
    assert report["history"][-1]["geometry"]["cases"]==20 and not report["history"][-1]["geometry"]["errors"]
    report.update(phase="complete",complete=True);save();print("B5_COMPLETE",mode,flush=True)

if __name__=="__main__":
    main()
