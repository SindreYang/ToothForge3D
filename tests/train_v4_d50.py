"""B/C continuation: same B-best start, fixed data and 50 extra epochs; raw mesh connectivity gate."""
import json, os, random
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from torch.nn import functional as F
from src.v4_latent import LatentGenerator, ARCHITECTURE, RESOLUTION, supervised_loss, metrics
from src.v4_direct_geometry import patch_frozen_flex_gemm
from src.trellis_shape_vae import OfficialShapeVAE, load_official_shape_model, DECODER_NAME
from tests.prepare_v4_d_cache import get_paths,save_json
from tests.audit_v4_d_cut import crop_crown
from tests.audit_trellis_shape_vae import measure,write_ply
from tests.diagnose_v4_b_mesh import connectivity
import hashlib

SEED=20261204
BATCH=4
EPOCHS=50

def get_dataset(root,rows,unique):
    # Load once into host memory; no compressed NPZ reads during epochs.
    targets={}
    for key in unique:
        with np.load(root/(key+".npz"),allow_pickle=False) as z:
            coords=z["latent_coords"].astype(np.int64)
            xyz=coords[:,1:]
            idx=(xyz[:,0]*16+xyz[:,1])*16+xyz[:,2]
            assert (coords[:,0]==0).all() and (xyz>=0).all() and (xyz<16).all()
            assert len(np.unique(idx))==len(idx)
            targets[key]={"index":idx,"latent":z["latent"],"coords":z["coords"],
                          "dual_offsets":z["dual_offsets"],"intersected":z["intersected"],
                          "center_mm":z["center_mm"],"scale_mm":float(z["scale_mm"])}
    conditions=[]
    for row in rows:
        with np.load(row["file"],allow_pickle=False) as z:
            assert int(z["source_index"])==int(row["source_index"])
            assert int(z["roll_index"])==int(row["roll_index"])
            assert int(z["fdi"])==int(row["fdi"])
            conditions.append((z["jaw_points"],z["jaw_labels"],z["margin_line"],
                               int(z["jaw"]),int(z["target_position"])))
    return targets,conditions

def get_batch(rows,conditions,targets,indices):
    samples=[conditions[i] for i in indices]
    b=len(indices)
    def transfer(x):
        return torch.as_tensor(x).pin_memory().to("cuda",non_blocking=True)
    batch=dict(jaw_points=transfer(np.stack([s[0] for s in samples])),
               jaw_labels=transfer(np.stack([s[1] for s in samples])),
               margin_line=transfer(np.stack([s[2] for s in samples])),
               jaw=transfer(np.array([s[3] for s in samples],np.int64)),
               target_position=transfer(np.array([s[4] for s in samples],np.int64)),
               view_features=torch.zeros(b,3,4,768,device="cuda"),
               view_mask=torch.zeros(b,3,device="cuda",dtype=torch.bool))
    ts=[targets[rows[i]["cache_key"]] for i in indices]
    support=np.zeros((b,4096),np.bool_)
    target=np.zeros((b,4096,32),np.float32)
    for i,t in enumerate(ts):
        support[i,t["index"]]=True
        target[i,t["index"]]=t["latent"]
    return batch,transfer(support),transfer(target),ts

def geometry_batch(decoder,pred,mean,std,ts,support):
    # Batch the same official coordinate-derived routing, rather than decode
    # each crown separately. Routing is target geometry only, not latent values.
    from trellis2.modules.sparse import SparseTensor,SparseSpatial2Channel
    from trellis2.models.sc_vaes.sparse_unet_vae import SparseUnetVaeDecoder
    with torch.no_grad():
        coords=torch.as_tensor(np.concatenate([np.c_[np.full(len(t["coords"]),i,np.int32),t["coords"]]
                              for i,t in enumerate(ts)]),device="cuda",dtype=torch.int32)
        offsets=torch.as_tensor(np.concatenate([t["dual_offsets"] for t in ts]),device="cuda",dtype=torch.float32)
        flags=torch.as_tensor(np.concatenate([t["intersected"] for t in ts]),device="cuda",dtype=torch.float32)
        h=SparseTensor(torch.zeros((len(coords),1),device="cuda"),coords)
        guides=[]
        down=SparseSpatial2Channel(2).train()
        for _ in range(4):
            h=down(h);guides.append(h.get_spatial_cache("subdivision").clone())
            h=h.replace(torch.zeros((len(h.coords),1),device="cuda"))
        xyz=h.coords.long()
        batch=xyz[:,0];idx=(xyz[:,1]*16+xyz[:,2])*16+xyz[:,3]
        assert len(idx)==int(support.sum()) and support[batch,idx].all()
    z=h.replace(pred[batch,idx].float()*std+mean)
    with torch.autocast(device_type="cuda",enabled=False):
        decoded,subdivisions=SparseUnetVaeDecoder.forward(decoder,z,return_subs=True)
        assert torch.equal(decoded.coords,coords),"batched decoder coordinate mismatch"
        feats=decoded.feats.float()
        vertices=(1+2*decoder.voxel_margin)*feats[:,:3].sigmoid()-decoder.voxel_margin
        offset=F.smooth_l1_loss(vertices,offsets,beta=.1)
        flag=F.binary_cross_entropy_with_logits(feats[:,3:6],flags)
        assert len(subdivisions)==len(guides)==4
        sub=sum(F.binary_cross_entropy_with_logits(s.feats.float(),g.float())
                for s,g in zip(subdivisions,reversed(guides)))/4
    return offset+flag+sub,{"geometry_offset":offset,"geometry_intersection":flag,"geometry_subdivision":sub}

def support_loss(logits,support):
    logits=logits.float()
    bce=.5*(F.softplus(-logits[support]).mean()+F.softplus(logits[~support]).mean())
    prob=logits.sigmoid()
    dice=1-(2*(prob*support).sum()+1)/(prob.sum()+support.sum()+1)
    return bce+.5*dice,{"support_bce":bce,"support_dice":dice}

def save_checkpoint(path,state):
    tmp=path.with_suffix(".tmp");torch.save(state,tmp);tmp.replace(path)

def main():
    mode="joint"
    gpu=torch.cuda.get_device_name(0)
    assert torch.cuda.device_count()==1 and "RTX 4090" in gpu
    out=Path(os.environ["TF_RESULTS"]);out.mkdir(parents=True,exist_ok=True)
    root,digest,rows,unique=get_paths()
    inv=json.loads((root/"inventory.json").read_text())
    stats=json.loads((root/"statistics.json").read_text())
    assert inv["complete"] and not inv["errors"] and len(inv["targets"])==880
    for k in ("manifest_sha256","policy","resolution","weight_revision","encoder_config_revision"):
        assert inv[k]==stats[k]
    assert inv["manifest_sha256"]==digest
    report={"experiment":mode,"architecture":ARCHITECTURE,"manifest_sha256":digest,"gpu":gpu,
            "epochs":EPOCHS,"batch_size":BATCH,"history":[],"errors":[],"complete":False,"phase":"load_cache"}
    def save():save_json(out/"report.json",report)
    save()
    try:
        targets,conditions=get_dataset(root,rows,unique)
        train=[i for i,r in enumerate(rows) if r["split"]=="train"]
        val=[i for i,r in enumerate(rows) if r["split"]=="val"]
        held=[i for i in val if rows[i]["slot"]==0]
        assert len(train)==3640 and len(val)==365 and len(held)==20 and len(train)%BATCH==0
        mean=torch.tensor(stats["mean"],device="cuda",dtype=torch.float32)
        std=torch.tensor(stats["std"],device="cuda",dtype=torch.float32)
        assert mean.shape==std.shape==(32,) and torch.isfinite(mean).all() and (std>=.01).all()
        amp=torch.cuda.is_bf16_supported()
        torch.set_float32_matmul_precision("high")
        # A loads decoder on CPU and moves it to GPU only for geometry evaluation.
        decoder=load_official_shape_model(DECODER_NAME,cache_dir=os.environ.get("HF_HOME")).eval().requires_grad_(False)
        vae=OfficialShapeVAE(torch.nn.Identity(),decoder)
        decoder.cuda();decoder.set_resolution(RESOLUTION)
        patch_frozen_flex_gemm()
        for block in decoder.modules():
            if hasattr(block,"use_checkpoint"):block.use_checkpoint=False
        random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
        model=LatentGenerator().cuda()
        point=model.condition_encoder.point_encoder
        original=point.forward
        def fp32_points(x,p):
            with torch.autocast(device_type="cuda",enabled=False):return original(x.float(),p.float())
        point.forward=fp32_points
        source=Path(os.environ["TF_PROJECT"])/"outputs/regression/runs/v4-full50-geometry-47378099734/best.pt"
        assert source.is_file()
        with source.open("rb") as stream:
            source_digest=hashlib.file_digest(stream,"sha256").hexdigest()
        initial=torch.load(source,map_location="cpu",weights_only=False)
        assert initial["contract"]["mode"]=="geometry" and initial["contract"]["manifest_sha256"]==digest
        assert initial["contract"]["architecture"]==ARCHITECTURE
        mean=initial["latent_mean"].cuda().float();std=initial["latent_std"].cuda().float()
        model.load_state_dict(initial["model"],strict=True)
        source_epoch=int(initial["epoch"]);del initial
        opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=.01,fused=True)
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EPOCHS,eta_min=1e-5)
        start=1;best=None
        contract={"architecture":ARCHITECTURE,"manifest_sha256":digest,"mode":"watertight_joint","cache_policy":inv["policy"],
                  "batch":BATCH,"epochs":EPOCHS,"commit":os.environ.get("GITHUB_SHA","local"),
                  "source_sha256":source_digest,"source_epoch":source_epoch,
                  "geometry_weight":1.0 if mode=="geometry" else 0.1,
                  "latent_weight":0.0 if mode=="geometry" else 1.0}
        checkpoint=out/"last.pt"
        if checkpoint.is_file():
            state=torch.load(checkpoint,map_location="cpu",weights_only=False)
            assert state["contract"]==contract,"checkpoint experiment mismatch"
            model.load_state_dict(state["model"],strict=True);opt.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            start=state["epoch"]+1;best=state["best"];report["history"]=state["history"]
            torch.set_rng_state(state["torch_rng"]);torch.cuda.set_rng_state(state["cuda_rng"])
            random.setstate(state["python_rng"]);np.random.set_state(state["numpy_rng"])
            del state
        report.update(source_epoch=source_epoch,source_sha256=source_digest,geometry_weight=contract["geometry_weight"],latent_weight=contract["latent_weight"],amp="bf16" if amp else "fp32",parameters=sum(p.numel() for p in model.parameters()),
                      train_conditions=len(train),val_conditions=len(val),phase="train",start_epoch=start)
        save()
        for epoch in range(start,EPOCHS+1):
            order=np.random.default_rng(SEED+epoch).permutation(train)
            model.train();started=perf_counter();sums={};torch.cuda.reset_peak_memory_stats()
            for step,pos in enumerate(range(0,len(order),BATCH),1):
                indices=order[pos:pos+BATCH]
                batch,support,target,ts=get_batch(rows,conditions,targets,indices)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda",dtype=torch.bfloat16,enabled=amp):
                    logits,pred=model(batch)
                if mode=="joint":
                    base,terms=supervised_loss(logits,pred,support,target,mean,std)
                else:
                    base,terms=support_loss(logits,support)
                geo,parts=geometry_batch(decoder,pred,mean,std,ts,support)
                loss=base+contract["geometry_weight"]*geo;terms.update(parts)
                if epoch==1 and step==1:
                    g=torch.autograd.grad(geo,pred,retain_graph=True)[0]
                    assert torch.isfinite(g).all() and g.abs().sum()>0
                    report["geometry_gradient_norm"]=float(g.float().norm());del g
                if not torch.isfinite(loss):raise RuntimeError("nonfinite train loss")
                loss.backward()
                grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                # Accumulate on device; synchronize only at reporting intervals.
                for k,v in {"loss":loss,**terms}.items():
                    sums[k]=sums.get(k,0)+v.detach().float()
                if step==1 or step%100==0 or pos+BATCH>=len(order):
                    report["latest"]={"epoch":epoch,"step":step,"steps_per_epoch":len(order)//BATCH,
                                      "loss":float(loss.detach()),**metrics(logits,pred,support,target,mean,std),
                                      "peak_allocated_mib":torch.cuda.max_memory_allocated()/2**20,
                                      "peak_reserved_mib":torch.cuda.max_memory_reserved()/2**20,
                                      "seconds":perf_counter()-started}
                    save();print("V4_D_PROGRESS",json.dumps(report["latest"],allow_nan=False),flush=True)
            scheduler.step()
            item={"epoch":epoch,"train":{k:float(v/(len(order)//BATCH)) for k,v in sums.items()},
                  "seconds":perf_counter()-started,"peak_allocated_mib":torch.cuda.max_memory_allocated()/2**20}
            model.eval()
            # Both arms use identical support/latent diagnostics, never use held-out targets as input.
            vmetrics={};empty_predictions=0
            with torch.no_grad():
                for pos in range(0,len(val),BATCH):
                    ids=val[pos:pos+BATCH]
                    batch,support,target,ts=get_batch(rows,conditions,targets,ids)
                    with torch.autocast(device_type="cuda",dtype=torch.bfloat16,enabled=amp):
                        logits,pred=model(batch)
                    empty_predictions+=int((~(logits.float()>0).any(1)).sum())
                    for j in range(len(ids)):
                        for k,v in metrics(logits[j:j+1],pred[j:j+1],support[j:j+1],target[j:j+1],mean,std).items():
                            vmetrics[k]=vmetrics.get(k,0.)+v
            item["val"]={k:v/len(val) for k,v in vmetrics.items()}
            item["val"]["empty_predictions"]=empty_predictions
            if epoch==1 or epoch%5==0:
                decoder.cuda();geometry_rows=[];errors=[]
                with torch.no_grad():
                    for i in held:
                        try:
                            batch,_,_,ts=get_batch(rows,conditions,targets,[i])
                            with torch.autocast(device_type="cuda",dtype=torch.bfloat16,enabled=amp):
                                logits,pred=model(batch)
                            coords,features=model.get_sparse(logits,pred,mean,std)
                            t=ts[0]
                            dv,df=vae.decode_latent(coords,features,resolution=RESOLUTION,
                                                    center_mm=t["center_mm"],scale_mm=t["scale_mm"])
                            with np.load(rows[i]["target"],allow_pickle=False) as z:
                                geom=measure(z["vertices"],z["faces"],z["margin_line"],dv,df)
                                ref_v=z["vertices"];ref_f=z["faces"];margin=z["margin_line"]
                            vv=dv.cpu().numpy();ff=df.cpu().numpy()
                            connected=connectivity(vv,ff)
                            entry={"source_index":rows[i]["source_index"],**geom,**connected}
                            geometry_rows.append(entry)
                            folder=out/"validation"/f"epoch_{epoch:03d}";folder.mkdir(parents=True,exist_ok=True)
                            write_ply(folder/f'{rows[i]["source_index"]}.ply',vv,ff)
                            # Raw output is retained; cropping is separately scored, never used to hide fragments.
                            try:
                                cv,cf,cut=crop_crown(vv,ff,margin,ref_v,ref_f)
                                entry["crop"]=cut
                                write_ply(folder/f'{rows[i]["source_index"]}_cropped.ply',cv,cf)
                            except Exception as exc:entry["crop"]={"pass":False,"error":str(exc)}
                        except Exception as e:
                            errors.append({"source_index":rows[i]["source_index"],"error":str(e)})
                            if isinstance(e,torch.cuda.OutOfMemoryError):torch.cuda.empty_cache()
                item["geometry"]={"cases":len(geometry_rows),"errors":errors,"rows":geometry_rows,
                                  "mean_surface_p95_mm":float(np.mean([x["surface_p95_mm"] for x in geometry_rows])) if geometry_rows else None,
                                  "mean_margin_max_mm":float(np.mean([x["margin_to_surface_max_mm"] for x in geometry_rows])) if geometry_rows else None,
                                  "topology_pass":sum(x["topology_pass"] for x in geometry_rows),
                                  "mean_components":float(np.mean([x["components"] for x in geometry_rows])) if geometry_rows else None,
                                  "mean_largest_area_fraction":float(np.mean([x["largest_area_fraction"] for x in geometry_rows])) if geometry_rows else None,
                                  "mean_faces":float(np.mean([x["faces"] for x in geometry_rows])) if geometry_rows else None,
                                  "single_component":sum(x["components"]==1 for x in geometry_rows),
                                  "crop_pass":sum(x.get("crop",{}).get("pass",False) for x in geometry_rows),
                                  "continuous_cases":sum(x["largest_area_fraction"]>=.95 for x in geometry_rows)}
                print("V4_D_GEOMETRY",mode,epoch,json.dumps({k:v for k,v in item["geometry"].items() if k!="rows"},allow_nan=False),flush=True)
            report["history"].append(item);report["latest"]={"epoch":epoch,**item};save()
            geom=item.get("geometry",{})
            # Prioritize actual connected surfaces over a low distance on fragments.
            score=[-geom["crop_pass"],-geom["continuous_cases"],-geom["mean_largest_area_fraction"],geom["mean_surface_p95_mm"]] if geom.get("cases")==20 else None
            improved=score is not None and (best is None or score<best)
            if improved:best=score
            state={"contract":contract,"model":model.state_dict(),"optimizer":opt.state_dict(),
                   "scheduler":scheduler.state_dict(),"epoch":epoch,"history":report["history"],"best":best,
                   "latent_mean":mean.cpu(),"latent_std":std.cpu(),"torch_rng":torch.get_rng_state(),
                   "cuda_rng":torch.cuda.get_rng_state(),"python_rng":random.getstate(),"numpy_rng":np.random.get_state()}
            save_checkpoint(checkpoint,state)
            if improved:save_checkpoint(out/"best.pt",{"contract":contract,"model":model.state_dict(),"epoch":epoch,
                                                       "latent_mean":mean.cpu(),"latent_std":std.cpu(),"surface_p95_mm":geom["mean_surface_p95_mm"],"geometry":geom,"selection_score":best})
            print("V4_D_EPOCH",json.dumps({k:v for k,v in item.items() if k!="geometry"}),flush=True)
        report["complete"]=True;report["phase"]="complete";save()
        print("V4_D_COMPLETE",mode,EPOCHS,flush=True)
    except Exception as e:
        report["errors"].append(str(e));save();raise

if __name__=="__main__":main()
