"""B4-C full generator + TRELLIS.2 VAE joint training; target FDG only in reconstruction branch."""
import os,json,random,time,hashlib,gc
from pathlib import Path
import numpy as np
import torch
from tests.fit_v4_b3_guided import (get_paths,save_json,LatentGenerator,RESOLUTION,
    load_official_shape_model,DECODER_NAME,OfficialShapeVAE,patch_frozen_flex_gemm,
    get_batch,cameras,images,write_ply,metrics,evaluate,loss_views,guided_geometry,
    free_topology,support_loss,save_checkpoint,WEIGHTS,SUB_WEIGHT,VIEWS,SIZE)
from tests.fit_v4_b3_nvdiffrast import render,gate
from tests.train_v4_bc50 import get_dataset
from src.trellis_shape_vae import ENCODER_NAME
from torch.nn import functional as F

VAE_MICROBATCH=8
VAE_WEIGHT=1.
KL_WEIGHT=1e-6
ALIGN_WEIGHT=.1

BATCH=8
EPOCHS=50
SEED=20261205


def guided_geometry_multi(decoder,pred,mean,std,ts,support,indices):
    from torch.nn import functional as F
    from trellis2.modules.sparse import SparseTensor,SparseSpatial2Channel
    from trellis2.models.sc_vaes.sparse_unet_vae import SparseUnetVaeDecoder
    from o_voxel.convert import flexible_dual_grid_to_mesh
    with torch.no_grad():
        coords=torch.as_tensor(np.concatenate([np.c_[np.full(len(t["coords"]),i,np.int32),t["coords"]]
                              for i,t in enumerate(ts)]),device="cuda",dtype=torch.int32)
        offsets=torch.as_tensor(np.concatenate([t["dual_offsets"] for t in ts]),device="cuda",dtype=torch.float32)
        flags=torch.as_tensor(np.concatenate([t["intersected"] for t in ts]),device="cuda",dtype=torch.bool)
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
        decoded,subs=SparseUnetVaeDecoder.forward(decoder,z,return_subs=True)
        assert torch.equal(decoded.coords,coords),"guided coordinate mismatch"
        feats=decoded.feats.float()
        verts=(1+2*decoder.voxel_margin)*feats[:,:3].sigmoid()-decoder.voxel_margin
        terms={"geometry_offset":F.smooth_l1_loss(verts,offsets,beta=.1),
               "geometry_intersection":F.binary_cross_entropy_with_logits(feats[:,3:6],flags.float())}
        assert len(subs)==len(guides)==4
        for i,(sub,guide) in enumerate(zip(subs,reversed(guides))):
            assert sub.feats.shape==guide.shape
            terms[f"subdivision_{32*2**i}"]=F.binary_cross_entropy_with_logits(sub.feats.float(),guide.float())
        terms["geometry_subdivision"]=torch.stack([terms[f"subdivision_{32*2**i}"] for i in range(4)]).mean()
        total=WEIGHTS["geometry_offset"]*terms["geometry_offset"]+WEIGHTS["geometry_intersection"]*terms["geometry_intersection"]+SUB_WEIGHT*sum(terms[f"subdivision_{32*2**i}"] for i in range(4))
        meshes=[]
        for index in indices:
            take=coords[:,0]==index
            pv,pf=flexible_dual_grid_to_mesh(coords[take,1:].contiguous(),verts[take].contiguous(),flags[take].contiguous(),
                     F.softplus(feats[take,6:7]).clamp_min(1e-6).contiguous(),
                     aabb=[[-.5]*3,[.5]*3],grid_size=RESOLUTION,train=True)
            assert pf.numel()>0 and torch.isfinite(pv).all(),"empty/nonfinite guided mesh"
            used,inv=torch.unique(pf.reshape(-1).long(),sorted=True,return_inverse=True)
            meshes.append((pv[used],inv.reshape(-1,3)))
        return total,terms,meshes


def vae_backward(encoder,decoder,ts,support,selected,gts,cam,mean,std,loss_scale,microbatch):
    """Auxiliary VAE reconstruction, never feed target mesh to generator.
    Eight samples per optimizer step; sequential VAE microbatches limit VRAM.
    Detached online posterior means supervise conditional generator features.
    """
    from trellis2.modules.sparse import SparseTensor
    teacher=torch.zeros((len(ts),4096,32),device="cuda",dtype=torch.float32)
    sums={}
    for begin in range(0,len(ts),microbatch):
        chunk=ts[begin:begin+microbatch]
        sub=support[begin:begin+len(chunk)]
        coords=torch.as_tensor(np.concatenate([np.c_[np.full(len(t["coords"]),j,np.int32),t["coords"]] for j,t in enumerate(chunk)]),device="cuda",dtype=torch.int32)
        off=torch.as_tensor(np.concatenate([t["dual_offsets"] for t in chunk]),device="cuda",dtype=torch.float32)
        flags=torch.as_tensor(np.concatenate([t["intersected"] for t in chunk]),device="cuda",dtype=torch.bool)
        x=SparseTensor(off,coords)
        z,mu,logvar=encoder(x,x.replace(flags),sample_posterior=True,return_raw=True)
        assert torch.isfinite(z.feats).all() and torch.isfinite(mu).all() and torch.isfinite(logvar).all(),"nonfinite posterior"
        c=z.coords.long();b=c[:,0];idx=(c[:,1]*16+c[:,2])*16+c[:,3]
        assert len(idx)==int(sub.sum()) and sub[b,idx].all(),"encoder latent support mismatch"
        dense=torch.zeros((len(chunk),4096,32),device="cuda",dtype=torch.float32)
        dense[b,idx]=(z.feats.float()-mean)/std
        teacher[begin+b,idx]=(mu.detach().float()-mean)/std
        local=[j-begin for j in selected if begin<=j<begin+len(chunk)]
        # Reconstruct every sample, render the same rotating 2/8 samples.
        geo,parts,meshes=guided_geometry_multi(decoder,dense,mean,std,chunk,sub,local)
        frac=len(chunk)/len(ts)
        kl=.5*(mu.float().square()+logvar.float().exp()-logvar.float()-1).mean()
        assert torch.isfinite(kl),"nonfinite KL"
        total=frac*(geo+KL_WEIGHT*kl)
        for k,w in parts.items():sums["vae_"+k]=sums.get("vae_"+k,0.)+frac*float(w.detach())
        sums["vae_kl"]=sums.get("vae_kl",0.)+frac*float(kl.detach())
        for j,(vv,ff) in zip(local,meshes,strict=True):
            _,vt=loss_views(render(vv,ff,cam,True),gts[selected.index(begin+j)])
            for k,w in vt.items():
                total=total+WEIGHTS[k]*w/len(selected)
                sums["vae_"+k]=sums.get("vae_"+k,0.)+float(w.detach())/len(selected)
        assert torch.isfinite(total),"nonfinite VAE loss"
        (VAE_WEIGHT*total*loss_scale).backward()
        sums["vae_loss"]=sums.get("vae_loss",0.)+VAE_WEIGHT*float(total.detach())
        del x,z,mu,logvar,dense,geo,parts,meshes,total,kl
    return teacher,sums

def main():
    arm="full_vae"
    expected_gpu="L40S"
    assert torch.cuda.device_count()==1 and expected_gpu in torch.cuda.get_device_name(0)
    gate()
    root,digest,rows,unique=get_paths()
    project=Path(os.environ["TF_PROJECT"]);out=Path(os.environ["TF_RESULTS"]);out.mkdir(parents=True,exist_ok=True)
    inv=json.loads((root/"inventory.json").read_text())
    stats=json.loads((root/"statistics.json").read_text())
    assert inv["complete"] and not inv["errors"] and len(inv["targets"])==880
    for k in ("manifest_sha256","policy","resolution","weight_revision","encoder_config_revision"):assert inv[k]==stats[k]
    assert inv["manifest_sha256"]==digest
    train=[i for i,r in enumerate(rows) if r["split"]=="train"]
    val=[i for i,r in enumerate(rows) if r["split"]=="val"]
    held=[i for i in val if rows[i]["slot"]==0]
    assert len(train)==3640 and len(val)==365 and len(held)==20 and len(train)%BATCH==0
    steps_per_epoch=len(train)//BATCH
    official=json.loads((Path(os.environ["TF_OFFICIAL_ROOT"])/"configs/scvae/shape_vae_next_dc_f16c32_fp16.json").read_text())["trainer"]["args"]
    for k,w in {"lambda_vertice":.01,"lambda_intersected":.1,"lambda_subdiv":.1,"lambda_mask":1,"lambda_depth":10,"lambda_normal":1}.items():assert official[k]==w
    checkpoint=out/"last.pt"
    if os.environ.get("TF_B4_RESUME_REQUIRED")=="1":assert checkpoint.is_file(),"required checkpoint not found"
    report={"phase":"load_cache","mode":arm,"epochs":EPOCHS,"steps_per_epoch":steps_per_epoch,"batch":BATCH,
            "train_cases":200,"validation_cases":20,"train_conditions":len(train),"validation_conditions":len(val),
            "history":[],"errors":[],"complete":False,"manifest_sha256":digest,
            "weights":{**WEIGHTS,"subdivision_each":SUB_WEIGHT,"support_bce":1.,"support_dice":.5},
            "view_scope":"two rotating samples per batch8, 16 fixed views each; view losses averaged"}
    def save():save_json(out/"report.json",report)
    if not checkpoint.is_file():save()
    targets,conditions=get_dataset(root,rows,unique)
    print("B4_MULTI_CACHE_READY",len(targets),len(conditions),flush=True)
    source=project/"outputs/regression/runs/v4-full50-geometry-47378099734/best.pt"
    with source.open("rb") as stream:source_sha=hashlib.file_digest(stream,"sha256").hexdigest()
    state=torch.load(source,map_location="cpu",weights_only=False)
    assert state["contract"]["manifest_sha256"]==digest
    mean=state["latent_mean"].cuda().float();std=state["latent_std"].cuda().float()
    random.seed(20261205);np.random.seed(20261205);torch.manual_seed(20261205);torch.cuda.manual_seed_all(20261205)
    model=LatentGenerator().cuda();model.load_state_dict(state["model"],strict=True);del state
    point=model.condition_encoder.point_encoder;original=point.forward
    def fp32_points(x,p):
        with torch.autocast(device_type="cuda",enabled=False):return original(x.float(),p.float())
    point.forward=fp32_points
    decoder=load_official_shape_model(DECODER_NAME,cache_dir=os.environ.get("HF_HOME")).cuda().eval().requires_grad_(False)
    decoder.set_resolution(RESOLUTION);vae=OfficialShapeVAE(torch.nn.Identity(),decoder)
    patch_frozen_flex_gemm()
    # eval controls coordinate-routing return semantics, not parameter gradients.
    # Preserve pretrained FP16 compute, with independent FP32 AdamW masters.
    for block in decoder.modules():
        if hasattr(block,"use_checkpoint"):block.use_checkpoint=True
    encoder=load_official_shape_model(ENCODER_NAME,cache_dir=os.environ.get("HF_HOME")).cuda().train().requires_grad_(True)
    for block in encoder.modules():
        if hasattr(block,"use_checkpoint"):block.use_checkpoint=True
    decoder.requires_grad_(True)
    trainable=[("decoder."+n,p) for n,p in decoder.named_parameters()]+[("encoder."+n,p) for n,p in encoder.named_parameters()]
    assert trainable and decoder.blocks[2][-1].to_subdiv.weight.requires_grad and decoder.blocks[3][-1].to_subdiv.weight.requires_grad
    masters=[torch.nn.Parameter(p.detach().float().clone()) for _,p in trainable]
    mp=list(model.parameters())
    opt=torch.optim.AdamW([{"params":mp,"lr":1e-4,"weight_decay":.01},
                           {"params":masters,"lr":1e-5,"weight_decay":0.}],fused=True)
    names=[n for n,p in trainable]
    contract={"arm":arm,"source_sha256":source_sha,"manifest_sha256":digest,"epochs":EPOCHS,"batch":BATCH,
              "renderer":"B3-NV","vae_weight":VAE_WEIGHT,"kl_weight":KL_WEIGHT,"align_weight":ALIGN_WEIGHT,"vae_microbatch":VAE_MICROBATCH,"encoder_name":ENCODER_NAME,"decoder_revision":"75fbf0183001ed9876c8dbb35de6b68552ee08bd",
              "trainable_names":names,"model_lr":1e-4,"decoder_lr":1e-5,
              "commit":os.environ.get("GITHUB_SHA","local"),"render_conditions_per_batch":2,"view_weights":WEIGHTS,"seed":SEED}

    assert torch.equal(mean.cpu(),torch.tensor(stats["mean"],dtype=torch.float32))
    assert torch.equal(std.cpu(),torch.tensor(stats["std"],dtype=torch.float32))
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EPOCHS,eta_min=0.)
    microbatch=VAE_MICROBATCH
    start_epoch=1;start_step=0;loss_scale=16.;stable_steps=0;overflow_count=0;best=None;running={};view_seen={k:False for k in ("view_mask","view_depth","view_normal")}
    if checkpoint.is_file():
        state=torch.load(checkpoint,map_location="cpu",weights_only=False)
        old=state["contract"]
        if old!=contract:
            assert old.get("commit")=="046fe754b4e148859a563306ab66f8726f03ac97" and old.get("vae_microbatch")==2,"unexpected checkpoint migration"
            assert {k:v for k,v in old.items() if k not in ("commit","vae_microbatch")}=={k:v for k,v in contract.items() if k not in ("commit","vae_microbatch")},"checkpoint experiment mismatch"
            print("B4_MICROBATCH_MIGRATION",old["vae_microbatch"],VAE_MICROBATCH,state["epoch"],state["next_step"],flush=True)
        else:
            microbatch=int(state.get("active_microbatch",VAE_MICROBATCH))
        model.load_state_dict(state["model"],strict=True);decoder.load_state_dict(state["decoder"],strict=True);encoder.load_state_dict(state["encoder"],strict=True)
        for master,value in zip(masters,state["masters"],strict=True):master.data.copy_(value)
        opt.load_state_dict(state["optimizer"]);scheduler.load_state_dict(state["scheduler"])
        start_epoch=state["epoch"];start_step=state["next_step"];running=state["running"];best=state["best"]
        loss_scale=state["loss_scale"];stable_steps=state["stable_steps"];overflow_count=state["overflow_count"]
        random.setstate(state["rng"]["python"]);np.random.set_state(state["rng"]["numpy"]);torch.set_rng_state(state["rng"]["torch"]);torch.cuda.set_rng_state(state["rng"]["cuda"])
        report=state["report"];view_seen=report.get("view_gradient_seen",view_seen);del state
    report.update(phase="train",contract={k:v for k,v in contract.items() if k!="trainable_names"},
                  trainable_decoder_parameters=sum(p.numel() for p in decoder.parameters()),total_decoder_parameters=sum(p.numel() for p in decoder.parameters()),trainable_encoder_parameters=sum(p.numel() for p in encoder.parameters()),generator_parameters=sum(p.numel() for p in model.parameters()),
                  resume_epoch=start_epoch,resume_step=start_step,active_microbatch=microbatch)
    save();print("B4_MULTI_SETUP",json.dumps({k:report[k] for k in ("contract","trainable_decoder_parameters","trainable_encoder_parameters","generator_parameters","resume_epoch","resume_step")}),flush=True)
    torch.set_float32_matmul_precision("high")
    cam=cameras()
    def persist(epoch,next_step,running):
        save_checkpoint(checkpoint,{"contract":contract,"model":model.state_dict(),"decoder":decoder.state_dict(),"encoder":encoder.state_dict(),
            "masters":[p.detach() for p in masters],"optimizer":opt.state_dict(),"scheduler":scheduler.state_dict(),
            "epoch":epoch,"next_step":next_step,"active_microbatch":microbatch,"running":running,"best":best,"report":report,
            "loss_scale":loss_scale,"stable_steps":stable_steps,"overflow_count":overflow_count,
            "latent_mean":mean.cpu(),"latent_std":std.cpu(),
            "rng":{"python":random.getstate(),"numpy":np.random.get_state(),"torch":torch.get_rng_state(),"cuda":torch.cuda.get_rng_state()}})
    @torch.no_grad()
    def reference(i,t):
        with np.load(rows[i]["target"],allow_pickle=False) as a:
            v=torch.as_tensor(a["vertices"],device="cuda",dtype=torch.float32)
            f=torch.as_tensor(a["faces"],device="cuda",dtype=torch.long)
        center=torch.as_tensor(t["center_mm"],device="cuda",dtype=torch.float32)
        return render((v-center)/t["scale_mm"],f,cam,False)
    @torch.no_grad()
    def validate(epoch):
        model.eval();decoder.eval();items=[];errors=[]
        for i in held:
            try:
                batch,support,target,ts=get_batch(rows,conditions,targets,[i])
                with torch.autocast(device_type="cuda",dtype=torch.bfloat16):logits,pred=model(batch)
                t=ts[0]
                c,z=model.get_sparse(logits,pred,mean,std)
                dv,df=vae.decode_latent(c,z,resolution=RESOLUTION,center_mm=t["center_mm"],scale_mm=t["scale_mm"])
                with np.load(rows[i]["target"],allow_pickle=False) as a:geom=evaluate(a["vertices"],a["faces"],a["margin_line"],dv,df)
                topo=free_topology(model,decoder,logits,pred,mean,std,t)
                item={"source_index":int(rows[i]["source_index"]),**geom,"topology":topo,**metrics(logits,pred,support,target,mean,std)}
                items.append(item)
                folder=out/"validation"/f"epoch_{epoch:03d}";folder.mkdir(parents=True,exist_ok=True)
                write_ply(folder/f'{rows[i]["source_index"]}.ply',dv.cpu().numpy(),df.cpu().numpy())
            except Exception as e:
                errors.append({"source_index":int(rows[i]["source_index"]),"error":str(e)})
                if isinstance(e,torch.cuda.OutOfMemoryError):torch.cuda.empty_cache()
        def avg(k):return float(np.mean([x[k] for x in items])) if items else None
        def rec(k):return float(np.mean([x["topology"][k]["recall"] for x in items])) if items else None
        result={"cases":len(items),"errors":errors,"rows":items,"continuous_cases":sum(x["largest_area_fraction"]>=.99 for x in items),
                "single_component":sum(x["components"]==1 for x in items),"mean_largest_area_fraction":avg("largest_area_fraction"),
                "mean_surface_p95_mm":avg("surface_p95_mm"),"mean_margin_max_mm":avg("margin_to_surface_max_mm"),
                "mean_nonmanifold_edges":avg("nonmanifold_edges"),"mean_boundary_edges":avg("boundary_edges"),
                "recall_128":rec("128"),"recall_256":rec("256"),"recall_quads":rec("quads"),
                "qualified_cases":sum(x["largest_area_fraction"]>=.99 and x["surface_p95_mm"]<=.15 and x["margin_to_surface_max_mm"]<=.3 and x["topology"]["128"]["recall"]>=.95 and x["topology"]["256"]["recall"]>=.9 and x["topology"]["quads"]["recall"]>=.85 for x in items)}
        print("B4_MULTI_VALIDATION",epoch,json.dumps({k:v for k,v in result.items() if k!="rows"},allow_nan=False),flush=True)
        return result
    # Baseline on exactly the same held-out cases.
    if start_epoch==1 and start_step==0 and not report["history"]:
        report["baseline"]=validate(0);save()
    for epoch in range(start_epoch,EPOCHS+1):
        order=np.random.default_rng(SEED+epoch).permutation(train)
        begin=start_step if epoch==start_epoch else 0
        if begin==0:running={}
        started=time.perf_counter();torch.cuda.reset_peak_memory_stats();step_times=[]
        for step in range(begin,steps_per_epoch):
            step_started=time.perf_counter()
            ids=order[step*BATCH:(step+1)*BATCH]
            batch,support,target,ts=get_batch(rows,conditions,targets,ids)
            # Same fraction of samples rendered as B4-B (1/4); two disjoint
            # conditions per batch, rotate their offsets deterministically.
            j0=(step+epoch)%4
            selected=(j0,j0+4)
            gts=[reference(int(ids[j]),ts[j]) for j in selected]
            for attempt in range(8):
                model.train();encoder.train();decoder.eval();opt.zero_grad(set_to_none=True);decoder.zero_grad(set_to_none=True);encoder.zero_grad(set_to_none=True)
                rng=torch.cuda.get_rng_state()
                while True:
                    oom=False
                    try:
                        teacher,aux=vae_backward(encoder,decoder,ts,support,selected,gts,cam,mean,std,loss_scale,microbatch)
                    except torch.cuda.OutOfMemoryError:
                        oom=True
                    if not oom:break
                    if microbatch<=2:raise RuntimeError("VAE OOM even at proven microbatch2")
                    # No optimizer step has run. Discard all partial gradients.
                    encoder.zero_grad(set_to_none=True);decoder.zero_grad(set_to_none=True);opt.zero_grad(set_to_none=True)
                    gc.collect();torch.cuda.empty_cache();torch.cuda.set_rng_state(rng)
                    microbatch//=2
                    report["active_microbatch"]=microbatch
                    print("B4_MICROBATCH_FALLBACK",epoch,step+1,microbatch,flush=True)
                    torch.cuda.reset_peak_memory_stats()
                with torch.autocast(device_type="cuda",dtype=torch.bfloat16):logits,pred=model(batch)
                base,terms=support_loss(logits,support)
                geo,parts,meshes=guided_geometry_multi(decoder,pred,mean,std,ts,support,selected)
                terms.update(parts)
                vterms={}
                for (vv,ff),gt in zip(meshes,gts,strict=True):
                    imgs=render(vv,ff,cam,True)
                    _,vt=loss_views(imgs,gt)
                    for k,w in vt.items():vterms[k]=vterms.get(k,0)+w/len(selected)
                    if epoch==1 and step==0 and attempt==0:
                        assert float(imgs[0].detach()[imgs[3]].mean())>.9
                terms.update(vterms)
                align=F.smooth_l1_loss(pred.float()[support],teacher[support],beta=.1)
                terms["latent_alignment"]=align
                loss=base+geo+sum(WEIGHTS[k]*w for k,w in vterms.items())+ALIGN_WEIGHT*align
                assert torch.isfinite(loss)
                if epoch==1 and step<25 and not all(view_seen.values()):
                    gradients={}
                    for k,w in vterms.items():
                        if view_seen[k]:continue
                        vg=torch.autograd.grad(w,[v for v,_ in meshes],retain_graph=True,allow_unused=True)
                        vertex_finite=all(g is None or bool(torch.isfinite(g).all()) for g in vg)
                        vertex_norm=sum(float(g.float().norm()) for g in vg if g is not None)
                        assert vertex_finite,(k,"nonfinite vertex gradient")
                        g=torch.autograd.grad(w*loss_scale,pred,retain_graph=True)[0]
                        finite=bool(torch.isfinite(g).all())
                        norm_value=float(g.float().norm()/loss_scale) if finite else None
                        gradients[k]={"vertex_norm":vertex_norm,"latent_norm":norm_value,"scale":loss_scale,"finite":finite}
                        if finite and norm_value>0 and vertex_norm>0:view_seen[k]=True
                    report["view_gradient_norms"]=gradients
                    report["view_gradient_seen"]=view_seen.copy()
                    print("B4_MULTI_VIEW_DIAGNOSTIC",epoch,step+1,json.dumps(gradients),flush=True)
                    if step==24:assert all(view_seen.values()),view_seen
                (loss*loss_scale).backward()
                for p in mp:
                    if p.grad is not None:p.grad.div_(loss_scale)
                for (_,p),master in zip(trainable,masters,strict=True):master.grad=None if p.grad is None else p.grad.detach().float().div_(loss_scale)
                active=[p for p in mp+masters if p.grad is not None]
                if bool(torch.stack([torch.isfinite(p.grad).all() for p in active]).all()):
                    first=epoch==1 and step==0
                    if first:
                        heads={n:m for n,m in zip(names,masters,strict=True) if (n.startswith(("decoder.blocks.2.","decoder.blocks.3.")) and n.endswith("to_subdiv.weight")) or n=="encoder.to_latent.weight"}
                        assert len(heads)==3 and all(m.grad is not None and m.grad.abs().sum()>0 for m in heads.values())
                        before={n:m.detach().clone() for n,m in heads.items()}
                    norm=torch.nn.utils.clip_grad_norm_(active,1.,error_if_nonfinite=True);opt.step()
                    with torch.no_grad():
                        for (_,p),master in zip(trainable,masters,strict=True):p.copy_(master)
                    if first:
                        changes={n:float((m-before[n]).detach().abs().max()) for n,m in heads.items()}
                        assert all(x>0 for x in changes.values())
                        report["decoder_head_updates"]=changes
                        print("B4_MULTI_GRADIENT_OK",json.dumps({"view":report["view_gradient_norms"],"decoder_updates":changes}),flush=True)
                    stable_steps+=1
                    if stable_steps>=100:loss_scale=min(loss_scale*2,256.);stable_steps=0
                    break
                overflow_count+=1;stable_steps=0;loss_scale/=2
                print("B4_MULTI_OVERFLOW",epoch,step,attempt,loss_scale,flush=True)
                assert loss_scale>=.015625
                del loss,geo,parts,meshes,imgs,vt,terms,vterms
            else:raise RuntimeError("gradient overflow retries exhausted")
            step_times.append(time.perf_counter()-step_started)
            report["active_microbatch"]=microbatch
            values={"loss":float(loss.detach())+aux["vae_loss"],"generator_loss":float(loss.detach()),**{k:float(w.detach()) for k,w in terms.items()},**aux}
            for k,w in values.items():running[k]=running.get(k,0.)+w
            if step==begin or (step+1)%25==0 or step+1==steps_per_epoch:
                report["latest"]={"epoch":epoch,"step":step+1,"steps_per_epoch":steps_per_epoch,**values,
                    "peak_mib":torch.cuda.max_memory_allocated()/2**20,"reserved_mib":torch.cuda.max_memory_reserved()/2**20,
                    "overflow_count":overflow_count,"loss_scale":loss_scale,"gradient_norm":float(norm),
                    "elapsed_seconds":time.perf_counter()-started,"active_microbatch":microbatch,"mean_step_seconds":float(np.mean(step_times[-25:])),"samples_per_second":BATCH/float(np.mean(step_times[-25:]))}
                save();print("B4_MULTI_PROGRESS",json.dumps(report["latest"],allow_nan=False),flush=True)
            if (step+1)%100==0 or step==0:persist(epoch,step+1,running)
        scheduler.step()
        item={"epoch":epoch,"train":{k:w/steps_per_epoch for k,w in running.items()},"seconds":time.perf_counter()-started}
        if epoch==1 or epoch%5==0:
            geom=validate(epoch);item["geometry"]=geom
            if geom["cases"]==20:
                score=[-geom["qualified_cases"],-geom["continuous_cases"],geom["mean_surface_p95_mm"],geom["mean_margin_max_mm"]]
                if best is None or score<best:
                    best=score
                    save_checkpoint(out/"best.pt",{"contract":contract,"model":model.state_dict(),"decoder":decoder.state_dict(),"encoder":encoder.state_dict(),
                        "epoch":epoch,"latent_mean":mean.cpu(),"latent_std":std.cpu(),"geometry":geom,"selection_score":best})
        report["history"].append(item);report["latest"]={**item,"step":steps_per_epoch,"steps_per_epoch":steps_per_epoch};save()
        persist(epoch+1,0,{})
        print("B4_MULTI_EPOCH",json.dumps({k:v for k,v in item.items() if k!="geometry"}),flush=True)
    report["complete"]=True;report["phase"]="complete";save()

if __name__=="__main__":main()
