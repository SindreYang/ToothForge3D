"""Single training-crown fitting gate for V4. No validation cases are fitted."""
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from src.v4_direct_geometry import prepare_geometry, geometry_loss, patch_frozen_flex_gemm
from torch.nn import functional as F
from src.utils import CrownFDG,FDGConfig
from src.v4_latent import LatentGenerator,ARCHITECTURE,RESOLUTION,make_targets,supervised_loss,metrics
from src.trellis_shape_vae import OfficialShapeVAE,MODEL_REVISION
from tests.prepare_v4_z_augmentations import process_group,init_worker
from tests.audit_trellis_shape_vae import measure,write_ply


def save_json(path,report):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report,indent=2,allow_nan=False))
    tmp.replace(path)


def load_one_training_case(project,db,out):
    from sindre.lmdb import Reader
    raw=(project/"datasets/augmented_manifest.json").read_bytes()
    digest=hashlib.sha256(raw).hexdigest()
    meta=json.loads(db.with_suffix(".json").read_text())
    assert meta["manifest_sha256"]==digest
    mapping={int(e["source_index"]):int(e["index"]) for e in meta["records"]}
    assert len(mapping)==220 and len(set(mapping.values()))==220
    rows=[r for r in json.loads(raw) if r["mode"]=="full" and r["split"]=="train" and int(r["fdi"])==16]
    assert len(rows)==50
    row=min(rows,key=lambda x:int(x["source_index"]))
    idx=int(row["source_index"])
    init_worker(str(project/"outputs/regression/runs/46387404988-1/molar6"))
    with Reader(str(db)) as reader:
        entries=process_group((row,1,reader[mapping[idx]],mapping[idx],str(out/"data"),digest))
    assert len(entries)==1 and entries[0]["split"]=="train"
    entry=entries[0]
    with np.load(entry["target"],allow_pickle=False) as t:
        v=t["vertices"].copy();f=t["faces"].copy();m=t["margin_line"].copy()
    with np.load(entry["file"],allow_pickle=False) as a:
        assert int(a["source_index"])==idx and int(a["fdi"])==16
        points=a["jaw_points"].copy();labels=a["jaw_labels"].copy();line=a["margin_line"].copy()
        jaw=int(a["jaw"]);pos=int(a["target_position"])
    assert np.array_equal(line,m) and points.shape==(4096,6) and m.shape==(128,3)
    batch=dict(view_features=torch.zeros(1,3,4,768,device="cuda"),
               view_mask=torch.zeros(1,3,device="cuda",dtype=torch.bool),
               margin_line=torch.as_tensor(line,device="cuda")[None],
               jaw_points=torch.as_tensor(points,device="cuda")[None],
               jaw_labels=torch.as_tensor(labels,device="cuda")[None],
               jaw=torch.tensor([jaw],device="cuda",dtype=torch.long),
               target_position=torch.tensor([pos],device="cuda",dtype=torch.long))
    return entry,batch,v,f,m,digest


def main():
    assert torch.cuda.device_count()==1 and "RTX 4090" in torch.cuda.get_device_name(0)
    project=Path(os.environ["TF_PROJECT"]);db=Path(os.environ["TF_DB"])
    out=Path(os.environ["TF_RESULTS"]);out.mkdir(parents=True,exist_ok=True)
    steps=int(os.environ.get("TF_V4_FIT_STEPS","300"))
    assert 20<=steps<=2000
    torch.manual_seed(20261204);torch.cuda.manual_seed_all(20261204)
    torch.set_float32_matmul_precision("high")
    amp=torch.cuda.is_bf16_supported()
    report={"architecture":ARCHITECTURE,"model_revision":MODEL_REVISION,"resolution":RESOLUTION,
            "experiment":"single_training_case_geometry_direct","latent_supervision":False,"gpu":torch.cuda.get_device_name(0),"steps":steps,"amp":"bf16" if amp else "fp32",
            "history":[],"complete":False,"errors":[]}
    def save():save_json(out/"report.json",report)
    try:
        entry,batch,v,f,m,digest=load_one_training_case(project,db,out)
        report.update(case=entry,manifest_sha256=digest);save()
        converter=CrownFDG(FDGConfig(resolution=RESOLUTION))
        fdg=converter.get_fdg(v,f,m,cut_closed=False)
        vae=OfficialShapeVAE.from_pretrained(cache_dir=os.environ.get("HF_HOME")).cuda().eval()
        coords,raw=vae.encode_fdg(fdg)
        raw=raw.float()
        support,target=make_targets(coords,raw)
        # Statistics exclusively from this training crown. Full-data runs must
        # recompute statistics over unique training targets, not this pilot.
        mean=raw.mean(0);std=raw.std(0,unbiased=False).clamp_min(.01)
        np.savez_compressed(out/"target_latent.npz",coords=coords.cpu().numpy(),
                            features=raw.cpu().numpy(),mean=mean.cpu().numpy(),std=std.cpu().numpy())
        write_ply(out/"reference.ply",v,f)
        baseline=converter.get_mesh(fdg)
        write_ply(out/"fdg_reference.ply",baseline[0].cpu().numpy(),baseline[1].cpu().numpy())
        report["fdg_baseline"]=measure(v,f,m,*baseline)
        del baseline
        dv,df=vae.decode_latent(coords,raw,resolution=RESOLUTION,
                                center_mm=fdg["center_mm"],scale_mm=fdg["scale_mm"])
        write_ply(out/"vae_oracle.ply",dv.cpu().numpy(),df.cpu().numpy())
        report["vae_oracle"]=measure(v,f,m,dv,df)
        del dv,df,coords,raw
        report["latent_tokens"]=int(support.sum())
        save()
        print("V4_FIT_ORACLE",json.dumps(report["vae_oracle"]),flush=True)
        # The VAE is not used in backpropagation and does not occupy GPU memory
        # during the optimization loop.
        vae.encoder.cpu()
        decoder=vae.decoder.eval().requires_grad_(False)
        decoder.set_resolution(RESOLUTION)
        # Checkpoint frozen decoder blocks to reduce activation memory.
        for block in decoder.modules():
            if hasattr(block,"use_checkpoint"):block.use_checkpoint=True
        patch_frozen_flex_gemm()
        report["frozen_flex_gemm_gradient_check"]=True;save()
        geometry=prepare_geometry(fdg,support)
        torch.cuda.empty_cache()
        model=LatentGenerator().cuda().train()
        # PTv3 sparse convolution remains FP32 until its BF16 path passes
        # numerical acceptance. All other supported operations use autocast.
        point=model.condition_encoder.point_encoder
        original=point.forward
        def fp32_points(x,p):
            with torch.autocast(device_type="cuda",enabled=False):
                return original(x.float(),p.float())
        point.forward=fp32_points
        opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.01)
        report["parameters"]=sum(p.numel() for p in model.parameters())
        report["point_encoder_precision"]="fp32"
        started=perf_counter();torch.cuda.reset_peak_memory_stats()
        for step in range(1,steps+1):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda",dtype=torch.bfloat16,enabled=amp):
                logits,pred=model(batch)
            logits=logits.float()
            bce=.5*(F.softplus(-logits[support]).mean()+F.softplus(logits[~support]).mean())
            prob=logits.sigmoid()
            dice=1-(2*(prob*support).sum()+1)/(prob.sum()+support.sum()+1)
            direct,terms=geometry_loss(decoder,pred,mean,std,geometry)
            loss=bce+.5*dice+direct
            terms.update(support_bce=bce,support_dice=dice)
            if step==1:
                g=torch.autograd.grad(direct,pred,retain_graph=True)[0]
                assert torch.isfinite(g).all() and g.abs().sum()>0,"geometry gradients do not reach latent prediction"
                report["geometry_gradient_norm"]=float(g.float().norm());save()
                print("V4_GEOMETRY_GRADIENT_OK",report["geometry_gradient_norm"],flush=True)
            assert bool(torch.isfinite(loss)),"nonfinite loss"
            loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            if step==1 or step%20==0 or step==steps:
                item={"step":step,"loss":float(loss.detach()),**{k:float(x.detach()) for k,x in terms.items()},
                      **metrics(logits,pred,support,target,mean,std),"grad_norm":float(grad),
                      "peak_allocated_mib":torch.cuda.max_memory_allocated()/2**20,
                      "peak_reserved_mib":torch.cuda.max_memory_reserved()/2**20,
                      "seconds":perf_counter()-started}
                report["history"].append(item);save()
                print("V4_FIT_PROGRESS",json.dumps(item,allow_nan=False),flush=True)
        model.eval()
        with torch.no_grad(),torch.autocast(device_type="cuda",dtype=torch.bfloat16,enabled=amp):
            logits,pred=model(batch)
        report["fit_metrics"]=metrics(logits,pred,support,target,mean,std)
        pc,pf=model.get_sparse(logits,pred,mean,std)
        report["predicted_tokens"]=len(pc)
        # Save model and fit metrics before independent mesh decoding, so a
        # decoder error cannot erase the evidence of latent fitting.
        tmp=out/"fit.tmp"
        torch.save(dict(model=model.state_dict(),architecture=ARCHITECTURE,latent_supervision=False,steps=steps,
                        latent_mean=mean.cpu(),latent_std=std.cpu(),resolution=RESOLUTION,
                        model_revision=MODEL_REVISION,manifest_sha256=digest,
                        case_source_index=entry["source_index"],pilot_only=True),tmp)
        tmp.replace(out/"fit.pt")
        np.savez_compressed(out/"predicted_latent.npz",coords=pc.cpu().numpy(),features=pf.cpu().numpy())
        save()
        del model,opt,logits,pred,point,original,fp32_points,geometry,g,direct,terms,loss
        torch.cuda.empty_cache()
        dv,df=vae.decode_latent(pc,pf,resolution=RESOLUTION,
                                center_mm=fdg["center_mm"],scale_mm=fdg["scale_mm"])
        write_ply(out/"fitted_crown.ply",dv.cpu().numpy(),df.cpu().numpy())
        report["fitted_geometry"]=measure(v,f,m,dv,df)
        # Research gate for a single crown, never a generalization/clinical gate.
        report["latent_fit_gate"]=bool(report["fit_metrics"]["support_iou"]>=.95
                                        and report["fit_metrics"]["latent_normalized_mae"]<=.15)
        report["complete"]=True;save()
        print("V4_FIT_COMPLETE",json.dumps({k:v for k,v in report.items() if k!="history"},allow_nan=False),flush=True)
        # Latent MAE is evaluation-only in the geometry arm; do not gate it on matching the teacher code.
        if report["fit_metrics"]["support_iou"]<.95:raise RuntimeError("single-case sparse support gate not reached")
    except Exception as exc:
        report["errors"].append(str(exc));save();raise


if __name__=="__main__":main()
