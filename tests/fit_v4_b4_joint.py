"""B4-B late blocks and B4-C full decoder joint fitting, matched B3-NV supervision."""
import os,json,random,time,hashlib
from pathlib import Path
import numpy as np
import torch
from tests.fit_v4_b3_guided import (get_paths,save_json,LatentGenerator,RESOLUTION,
    load_official_shape_model,DECODER_NAME,OfficialShapeVAE,patch_frozen_flex_gemm,
    get_batch,cameras,images,write_ply,metrics,evaluate,loss_views,guided_geometry,
    free_topology,support_loss,save_checkpoint,WEIGHTS,SUB_WEIGHT,VIEWS,SIZE)
from tests.fit_v4_b3_nvdiffrast import render,gate

def main():
    arm=os.environ["TF_B4_ARM"];assert arm in ("late","full")
    expected_gpu="RTX 4090" if arm=="late" else "L40S"
    renderer_label="B3-NV stable barycentric nvdiffrast; trainable decoder"
    validate_mask=True
    gate()
    root,digest,rows,unique=get_paths()
    project=Path(os.environ["TF_PROJECT"]);out=Path(os.environ["TF_RESULTS"]);out.mkdir(parents=True,exist_ok=True)
    assert torch.cuda.device_count()==1 and expected_gpu in torch.cuda.get_device_name(0)
    steps=int(os.environ.get("TF_B4_STEPS","2000"));mode=arm
    official=json.loads((Path(os.environ["TF_OFFICIAL_ROOT"])/"configs/scvae/shape_vae_next_dc_f16c32_fp16.json").read_text())["trainer"]["args"]
    for key,value in {"lambda_vertice":.01,"lambda_intersected":.1,"lambda_subdiv":.1,"lambda_mask":1,"lambda_depth":10,"lambda_normal":1}.items():assert official[key]==value,(key,official[key],value)
    report={"phase":"init","mode":mode,"steps":steps,"views":VIEWS,"size":SIZE,"history":[],"complete":False,"errors":[],"weights":{**WEIGHTS,"subdivision_each":SUB_WEIGHT,"support_bce":1.,"support_dice":.5},"loss_contract":"B2 formulas; official shared weights; no new KL/SSIM/LPIPS","renderer":renderer_label,"gpu":torch.cuda.get_device_name(0),"batch":4}
    def save():save_json(out/"report.json",report)
    checkpoint=out/"last.pt"
    previous=json.loads((out/"report.json").read_text()) if checkpoint.is_file() else None
    if previous is None:save()
    row=next(r for r in rows if r["split"]=="train" and r["slot"]==0)
    same=[r for r in rows if r["split"]=="train" and r["cache_key"]==row["cache_key"]][:4]
    assert len(same)==4
    with np.load(row["target"],allow_pickle=False) as t:v=t["vertices"];f=t["faces"];m=t["margin_line"]
    with np.load(root/(row["cache_key"]+".npz"),allow_pickle=False) as t:
        fdg={k:t[k] for k in ("coords","dual_offsets","intersected","center_mm","scale_mm","resolution")}
        xyz=t["latent_coords"][:,1:].astype(np.int64)
        fdg["index"]=(xyz[:,0]*16+xyz[:,1])*16+xyz[:,2];fdg["latent"]=t["latent"]
    targets={row["cache_key"]:fdg};conditions=[]
    for r in same:
        with np.load(r["file"],allow_pickle=False) as z:
            conditions.append((z["jaw_points"],z["jaw_labels"],z["margin_line"],int(z["jaw"]),int(z["target_position"])))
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
    for name,p in decoder.named_parameters():
        p.requires_grad_(arm=="full" or name.startswith(("blocks.2.","blocks.3.","blocks.4.","output_layer.")))
    trainable=[(n,p) for n,p in decoder.named_parameters() if p.requires_grad]
    assert trainable and decoder.blocks[2][-1].to_subdiv.weight.requires_grad and decoder.blocks[3][-1].to_subdiv.weight.requires_grad
    masters=[torch.nn.Parameter(p.detach().float().clone()) for _,p in trainable]
    mp=list(model.parameters())
    opt=torch.optim.AdamW([{"params":mp,"lr":1e-4,"weight_decay":.01},
                           {"params":masters,"lr":1e-5,"weight_decay":0.}],fused=True)
    names=[n for n,p in trainable]
    contract={"arm":arm,"source_sha256":source_sha,"manifest_sha256":digest,"steps":steps,"batch":4,
              "renderer":"B3-NV","decoder_revision":"75fbf0183001ed9876c8dbb35de6b68552ee08bd",
              "trainable_names":names,"model_lr":1e-4,"decoder_lr":1e-5,
              "commit":os.environ.get("GITHUB_SHA","local")}
    start=0;loss_scale=16.;stable_steps=0;overflow_count=0
    if checkpoint.is_file():
        state=torch.load(checkpoint,map_location="cpu",weights_only=False)
        assert state["contract"]==contract,"checkpoint contract mismatch"
        model.load_state_dict(state["model"],strict=True);decoder.load_state_dict(state["decoder"],strict=True)
        for master,value in zip(masters,state["masters"],strict=True):master.data.copy_(value)
        opt.load_state_dict(state["optimizer"])
        start=int(state["step"]);loss_scale=float(state["loss_scale"]);stable_steps=int(state["stable_steps"]);overflow_count=int(state["overflow_count"])
        random.setstate(state["rng"]["python"]);np.random.set_state(state["rng"]["numpy"]);torch.set_rng_state(state["rng"]["torch"]);torch.cuda.set_rng_state(state["rng"]["cuda"])
        report=previous;report["history"]=[x for x in report["history"] if x["step"]<=start]
        del state
    report.update(contract={k:v for k,v in contract.items() if k!="trainable_names"},trainable_decoder_parameters=sum(p.numel() for _,p in trainable),
                  total_decoder_parameters=sum(p.numel() for p in decoder.parameters()),generator_parameters=sum(p.numel() for p in mp),
                  decoder_precision="official mixed FP16/FP32 compute; FP32 masters and dynamic loss scaling",resume_step=start,batch=4)
    print("B4_SETUP",json.dumps({k:report[k] for k in ("contract","trainable_decoder_parameters","total_decoder_parameters","generator_parameters","resume_step")}),flush=True)
    save()
    torch.set_float32_matmul_precision("high")
    batch,support,target,ts=get_batch(same,conditions,targets,np.arange(4))
    center=torch.as_tensor(fdg["center_mm"],device="cuda",dtype=torch.float32);scale=float(fdg["scale_mm"])
    rv=(torch.as_tensor(v,device="cuda",dtype=torch.float32)-center)/scale
    rf=torch.as_tensor(f,device="cuda",dtype=torch.long)
    cam=cameras()
    with torch.no_grad():gt=render(rv,rf,cam,False)
    images(out/"reference_views",gt);write_ply(out/"reference.ply",v,f)
    report.update(phase="train",source_index=row["source_index"],manifest_sha256=digest,normal_orientation="unsigned cosine, common object frame",view_scope="all 16 on one rotating condition of batch4; GT topology for render only; free inference separately")
    def inspect(step):
        model.eval()
        with torch.no_grad(),torch.autocast(device_type="cuda",dtype=torch.bfloat16):logits,pred=model(batch)
        x=metrics(logits,pred,support,target,mean,std);x["step"]=step
        try:
            c,p=model.get_sparse(logits[:1],pred[:1],mean,std)
            dv,df=vae.decode_latent(c,p,resolution=RESOLUTION,center_mm=fdg["center_mm"],scale_mm=scale)
            x["geometry"]=evaluate(v,f,m,dv,df)
            folder=out/f"step_{step:04d}";folder.mkdir(exist_ok=True)
            write_ply(folder/"predicted.ply",dv.cpu().numpy(),df.cpu().numpy())
            with torch.no_grad():imgs=render((dv-center)/scale,df,cam,False);lv,terms=loss_views(imgs,gt)
            images(folder/"views",imgs);x["view_metrics"]={k:float(w) for k,w in terms.items()}
        except Exception as e:x["decode_error"]=str(e)
        # Separate free and guided validation; do not hide free mesh failures.
        with torch.no_grad():
            try:
                _,_,(gv,gf),td=guided_geometry(decoder,pred,mean,std,ts,support,0,False,True)
                gv=gv*scale+center
                folder=out/f"step_{step:04d}";folder.mkdir(exist_ok=True)
                write_ply(folder/"guided.ply",gv.cpu().numpy(),gf.cpu().numpy())
                x["guided_geometry"]=evaluate(v,f,m,gv,gf)
                x["guided_topology"]=td
            except Exception as e:x["guided_error"]=str(e)
            try:x["free_topology"]=free_topology(model,decoder,logits,pred,mean,std,fdg)
            except Exception as e:x["free_topology_error"]=str(e)
        report["history"].append(x);save();print("B4_FIT",json.dumps(x,allow_nan=False),flush=True)
    if not report["history"]:inspect(start)
    assert "guided_geometry" in report["history"][-1] and "free_topology" in report["history"][-1], report["history"][-1]
    timings=[]
    for step in range(start+1,steps+1):
        torch.cuda.synchronize();started=time.perf_counter()
        for attempt in range(8):
            model.train();decoder.eval();opt.zero_grad(set_to_none=True);decoder.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda",dtype=torch.bfloat16):logits,pred=model(batch)
            base,terms=support_loss(logits,support)
            geo,parts,(vv,ff),_=guided_geometry(decoder,pred,mean,std,ts,support,(step-1)%4)
            loss=base+geo;terms.update(parts)
            if True:
                imgs=render(vv,ff,cam,True)
                if step==start+1 and attempt==0:
                    info={"vertices":len(vv),"faces":len(ff),"gt_pixels":int(gt[3].sum()),"pred_pixels":int(imgs[3].sum()),"overlap_pixels":int((imgs[3]&gt[3]).sum()),"pred_soft_mask_sum":float(imgs[0].detach().sum())}
                    info["inside_alpha_mean"]=float(imgs[0].detach()[imgs[3]].mean()) if imgs[3].any() else 0.
                    if validate_mask:assert info["inside_alpha_mean"]>.90,info
                    report["first_render"]=info;save();print("B3_RENDER_GATE",json.dumps(info),flush=True)
                    assert info["gt_pixels"]>0 and info["overlap_pixels"]>0,"guided hard surface must overlap target"
                view,vt=loss_views(imgs,gt);loss=loss+sum(WEIGHTS[k]*w for k,w in vt.items());terms.update(vt)
                if step==start+1 and attempt==0:
                    grads={}
                    for name,term in vt.items():
                        if validate_mask:
                            vg=torch.autograd.grad(term,vv,retain_graph=True)[0]
                            print("B3_VERTEX_GRAD",name,"finite",int(torch.isfinite(vg).sum()),"total",vg.numel(),"norm",float(torch.nan_to_num(vg.float()).norm()),flush=True)
                            del vg
                        g=torch.autograd.grad(term,pred,retain_graph=True)[0]
                        print("B3_LATENT_GRAD",name,"finite",int(torch.isfinite(g).sum()),"total",g.numel(),"norm",float(torch.nan_to_num(g.float()).norm()),flush=True)
                        assert torch.isfinite(g).all() and g.abs().sum()>0,f"no finite gradient: {name}"
                        grads[name]=float(g.float().norm());del g
                    report["view_gradient_norms"]=grads
                    print("B3_VIEW_GRADIENT_OK",json.dumps(grads),flush=True)
            assert torch.isfinite(loss)
            (loss*loss_scale).backward()
            for p in mp:
                if p.grad is not None:p.grad.div_(loss_scale)
            for (_,p),master in zip(trainable,masters,strict=True):
                master.grad=None if p.grad is None else p.grad.detach().float().div_(loss_scale)
            active=[p for p in mp+masters if p.grad is not None]
            finite=torch.stack([torch.isfinite(p.grad).all() for p in active]).all()
            if bool(finite):
                if step==start+1:
                    by_name=dict(zip(names,masters,strict=True))
                    heads={}
                    for level in (2,3):
                        key=f"blocks.{level}.{len(decoder.blocks[level])-1}.to_subdiv.weight"
                        g=by_name[key].grad
                        assert g is not None and g.abs().sum()>0,key
                        heads[key]=float(g.norm())
                    assert all(p.grad is None for p in decoder.parameters() if not p.requires_grad)
                    report["decoder_head_gradient_norms"]=heads
                    report["decoder_parameters_with_grad"]=sum(p.numel() for p in masters if p.grad is not None)
                    before={k:by_name[k].detach().clone() for k in heads}
                norm=torch.nn.utils.clip_grad_norm_(active,1.,error_if_nonfinite=True)
                opt.step()
                with torch.no_grad():
                    for (_,p),master in zip(trainable,masters,strict=True):p.copy_(master)
                if step==start+1:
                    changes={k:float((by_name[k]-old).detach().abs().max()) for k,old in before.items()}
                    assert all(x>0 for x in changes.values()),changes
                    report["decoder_head_updates"]=changes
                    print("B4_DECODER_GRADIENT_OK",json.dumps({"heads":heads,"updates":changes,"parameters":report["decoder_parameters_with_grad"]}),flush=True)
                stable_steps+=1
                if stable_steps>=100:loss_scale=min(loss_scale*2,256.);stable_steps=0
                break
            overflow_count+=1;stable_steps=0;loss_scale/=2
            print("B4_GRAD_OVERFLOW",step,attempt,loss_scale,flush=True)
            assert loss_scale>=.015625,"persistent nonfinite gradients"
            del loss,geo,parts,vv,ff,imgs,vt,terms
        else:raise RuntimeError("gradient overflow retries exhausted")
        torch.cuda.synchronize();timings.append(time.perf_counter()-started)
        if step==start+1 or step%25==0 or step==steps:
            report["latest"]={"step":step,"loss":float(loss.detach()),**{k:float(w.detach()) for k,w in terms.items()},"peak_mib":torch.cuda.max_memory_allocated()/2**20,"reserved_mib":torch.cuda.max_memory_reserved()/2**20,"loss_scale":loss_scale,"overflow_count":overflow_count,"gradient_norm":float(norm),"mean_step_seconds":float(np.mean(timings[-25:]))};save()
            print("B4_PROGRESS",json.dumps(report["latest"]),flush=True)
        if step in (1,100,300,500,1000,1500,2000,steps):
            inspect(step)
        if step%100==0 or step==steps:
            save_checkpoint(checkpoint,{"model":model.state_dict(),"decoder":decoder.state_dict(),"masters":[p.detach() for p in masters],"step":step,"optimizer":opt.state_dict(),"latent_mean":mean.cpu(),"latent_std":std.cpu(),"mode":mode,"contract":contract,"loss_scale":loss_scale,"stable_steps":stable_steps,"overflow_count":overflow_count,"rng":{"python":random.getstate(),"numpy":np.random.get_state(),"torch":torch.get_rng_state(),"cuda":torch.cuda.get_rng_state()}})
    report["complete"]=True;report["phase"]="complete";save()
    print("B4_COMPLETE",mode,json.dumps(report["history"][-1]),flush=True)

if __name__=="__main__":main()
