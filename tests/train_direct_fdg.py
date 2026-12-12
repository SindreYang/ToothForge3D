"""Shape 阶段直接 FDG 预测训练；与原 Shape Flow 使用相同独立病例及16³真实支撑。"""
import json
import os
import random
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from src.direct_fdg import DirectFDG
from src.utils import CrownFDG, FDGConfig
from tests.prepare_v4_full50_cache import get_paths,save_json
from tests.train_native_structure_flow import batch,SEED,REVISION
from tests.train_native_shape_flow import summarize
from tests.audit_native_exported_geometry import audit
from tests.audit_trellis_shape_vae import write_ply
from trellis2.utils.grad_clip_utils import AdaptiveGradClipper

BS=2
EPOCHS=50
RESOLUTIONS=(16,32,64,128,256)


class DirectFDGTraining:
    """原始 FDG 真值作为监督，不作为高分辨率自由推理输入。"""

    def __init__(self, *, interpolation="none"):
        self.interpolation=interpolation
        root,digest,self.rows,unique=get_paths()
        self.out=Path(os.environ["TF_RESULTS"]);self.out.mkdir(parents=True,exist_ok=True)
        inventory=json.loads((root/"inventory.json").read_text())
        assert inventory["complete"] and inventory["manifest_sha256"]==digest and inventory["resolution"]==256
        self.cache={}
        for key,row in unique.items():
            with np.load(root/(key+".npz"),allow_pickle=False) as a:
                c=a["coords"].astype(np.int64)
                offsets=a["dual_offsets"].astype(np.float32)
                flags=a["intersected"].astype(np.float32)
                center=a["center_mm"].copy();scale=float(a["scale_mm"])
            assert c.ndim==2 and c.shape[1]==3 and c.min()>=0 and c.max()<256
            assert np.isfinite(offsets).all() and offsets.shape==flags.shape==c.shape and np.isin(flags,[0,1]).all()
            keys={}
            for r in RESOLUTIONS:
                q=c//(256//r)
                k=(q[:,0]*r+q[:,1])*r+q[:,2]
                keys[r]=torch.from_numpy(np.unique(k))
            k=(c[:,0]*256+c[:,1])*256+c[:,2]
            order=np.argsort(k)
            assert np.array_equal(k[order],keys[256].numpy())
            self.cache[key]=(keys,torch.from_numpy(offsets[order]),torch.from_numpy(flags[order]),center,scale)
            if len(self.cache)%200==0:print("DIRECT_FDG_CACHE",len(self.cache),flush=True)
        assert len(self.cache)==880
        inputs=[]
        for row in self.rows:
            with np.load(row["file"],allow_pickle=False) as a:
                assert int(a["source_index"])==int(row["source_index"]) and int(a["fdi"])==int(row["fdi"])
                inputs.append((a["jaw_points"],a["jaw_labels"],a["margin_line"],int(a["jaw"]),int(a["target_position"])))
        self.data={name:torch.from_numpy(np.stack([v[i] for v in inputs])).pin_memory()
                   for i,name in enumerate(("jaw_points","jaw_labels","margin_line","jaw","target_position"))}
        del inputs
        self.train=[i for i,r in enumerate(self.rows) if r["split"]=="train"]
        self.held=[i for i,r in enumerate(self.rows) if r["split"]=="val" and r["slot"]==0]
        self.train20=[];seen=set()
        for i in self.train:
            row=self.rows[i]
            if row["slot"]==0 and row["group"] not in seen:
                self.train20.append(i);seen.add(row["group"])
            if len(self.train20)==20:break
        assert len(self.train)==3640 and len(self.held)==len(self.train20)==20
        torch.manual_seed(SEED)
        self.model=DirectFDG(interpolation=interpolation).cuda()
        self.params=list(self.model.parameters())
        self.opt=torch.optim.AdamW(self.params,lr=1e-4,weight_decay=.01,betas=(.9,.95),eps=1e-8,fused=True)
        self.clip=AdaptiveGradClipper(max_norm=1.,clip_percentile=95)
        self.fdg=CrownFDG(FDGConfig(resolution=256))
        self.contract={"experiment":"attention_unet3d_direct_fdg_v1","stage":"shape","manifest_sha256":digest,"revision":REVISION,
                       "initialization":"random","epochs":EPOCHS,"batch":BS,"train":len(self.train),"held":len(self.held),
                       "parameters":sum(p.numel() for p in self.params),"resolutions":list(RESOLUTIONS),
                       "support":"true 16^3 only at inference; higher levels predicted without GT",
                       "training":"teacher-forced active parents, candidate occupancy BCE + Dice at 32/64/128/256; L1 offsets and BCE intersection flags on true active256",
                       "loss_weights":{"occupancy_mean":1.,"offset_l1":1.,"intersection_bce":1.},
                       "shape_vae":False,"repair":False,"threshold":.5,"geometry":"raw FDG offsets (unbounded) and intersection logits",
                       "condition":"same 4 FDI and real margin/jaw spatial grid as attention U-Net"}
        if interpolation!="none":
            self.contract.update(experiment="attention_unet3d_direct_fdg_grid_sample_v1",interpolation=interpolation,
                                 grid_scales=[16] if interpolation=="single" else [4,8,16],
                                 grid_feature_channels=[32] if interpolation=="single" else [8,8,16],
                                 grid_sampling="trilinear at child centers, XYZ to ZYX, align_corners=False, border, FP32",
                                 fusion="32 sampled channels + 32 parent channels, residual MLP at every level")
        self.path=self.out/"last.pt";self.epoch=self.step=0;self.history=[];self.best=float("inf")
        if self.path.exists():
            ck=torch.load(self.path,map_location="cpu",mmap=True,weights_only=False)
            assert ck["contract"]==self.contract
            self.model.load_state_dict(ck["model"],strict=True);self.opt.load_state_dict(ck["optimizer"]);self.clip.load_state_dict(ck["clip"])
            self.epoch,self.step,self.history,self.best=ck["epoch"],ck["step"],ck["history"],ck["best"]
            assert self.step==self.epoch*(len(self.train)//BS)
            torch.set_rng_state(ck["cpu_rng"]);torch.cuda.set_rng_state(ck["cuda_rng"])
            np.random.set_state(ck["numpy_rng"]);random.setstate(ck["python_rng"])
            del ck
            print("DIRECT_FDG_RESUME",self.epoch,self.step,flush=True)

    def targets(self,ids):
        """拼接不同病例的稀疏索引与几何真值；整数索引保持全局排序。"""
        records=[self.cache[self.rows[i]["cache_key"]] for i in ids]
        keys={r:torch.cat([a[0][r]+b*r**3 for b,a in enumerate(records)]).cuda() for r in RESOLUTIONS}
        offsets=torch.cat([a[1] for a in records]).cuda()
        flags=torch.cat([a[2] for a in records]).cuda()
        return keys,offsets,flags

    def get_loss(self,ids):
        cond=batch(self.data,ids);keys,offsets,flags=self.targets(ids)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            levels,coords,pred_offsets,pred_flags=self.model(cond,keys[16],keys)
        losses={}
        for r,level in levels.items():
            logits=level["logits"];gt=level["active"].float();p=logits.sigmoid()
            losses[f"occ{r}"]=F.binary_cross_entropy_with_logits(logits,gt)+1-(2*(p*gt).sum()+1)/(p.sum()+gt.sum()+1)
        assert set(levels)=={32,64,128,256}
        last=levels[256];loc=last["target_index"][last["active"]]
        assert torch.equal(self.model.get_keys(coords,256),keys[256][loc])
        losses["offset_l1"]=F.l1_loss(pred_offsets,offsets[loc])
        losses["intersection_bce"]=F.binary_cross_entropy_with_logits(pred_flags,flags[loc])
        total=sum(losses[f"occ{r}"] for r in RESOLUTIONS[1:])/4+losses["offset_l1"]+losses["intersection_bce"]
        return total,losses

    @torch.no_grad()
    def validate(self,ids,epoch,split):
        """只给16³真值支撑，所有细分及偏移均自由预测；失败例不得忽略。"""
        self.model.eval();folder=self.out/split/f"epoch_{epoch:03d}";folder.mkdir(parents=True,exist_ok=True)
        results=[];valid=[]
        for i in ids:
            row=self.rows[i];keys,_,_,_,_=self.cache[row["cache_key"]]
            cond=batch(self.data,[i])
            result={"row":i,"fdi":int(row["fdi"]),"valid":False,"occupancy":{}}
            try:
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    levels,coords,offsets,flags=self.model(cond,keys[16].cuda())
                for r in RESOLUTIONS[1:]:
                    truth=keys[r].numpy()
                    p=levels[r]["keys"][levels[r]["active"]].cpu().numpy() if r in levels else np.empty(0,np.int64)
                    assert len(np.unique(p))==len(p)
                    tp=len(np.intersect1d(p,truth,assume_unique=True))
                    result["occupancy"][str(r)]={"iou":tp/max(1,len(p)+len(truth)-tp),"precision":tp/max(1,len(p)),
                                                 "recall":tp/max(1,len(truth)),"predicted":len(p),"target":len(truth)}
                assert 256 in levels and len(coords)>0,"empty predicted FDG"
                assert torch.isfinite(offsets).all() and torch.isfinite(flags).all()
                center,scale=self.fdg.get_condition_frame(cond["margin_line"][0].cpu().numpy())
                fdg={"coords":coords[:,1:].int(),"dual_offsets":offsets,"intersected":flags>0,
                     "resolution":256,"center_mm":center,"scale_mm":scale}
                v,f=self.fdg.get_mesh(fdg)
                assert len(f)>0 and torch.isfinite(v).all(),"empty/invalid mesh"
                with np.load(row["target"],allow_pickle=False) as a:
                    gt,gf,margin=a["vertices"],a["faces"],a["margin_line"]
                vv,ff=v.cpu().numpy(),f.cpu().numpy()
                case=folder/f'case_{int(row["source_index"])}_FDI{row["fdi"]}'
                case.mkdir(exist_ok=True)
                write_ply(case/"reference.ply",gt,gf);write_ply(case/"direct_fdg.ply",vv,ff)
                np.save(case/"margin.npy",margin)
                metrics=audit(gt,gf,margin,vv,ff)
                result.update(valid=True,geometry=metrics)
                valid.append(metrics)
            except torch.cuda.OutOfMemoryError:
                raise
            except Exception as e:
                result["error"]=str(e)
                print("DIRECT_FDG_VALIDATION_ERROR",epoch,split,i,type(e).__name__,str(e),flush=True)
            if self.interpolation!="none":
                # 真值256³支撑仅用于单独的输出头诊断；不进入上述自由生成。
                k,off,gt=self.targets([i])
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    _,c,p,f=self.model(cond,k[16],k)
                loc=torch.searchsorted(k[256],self.model.get_keys(c,256))
                assert torch.equal(k[256][loc],self.model.get_keys(c,256))
                g=gt[loc].bool();pred=f>0
                result["head_diagnostics"]={"offset_l1_voxel":float((p-off[loc]).abs().mean()),
                                             "flag_accuracy":float((pred==g).float().mean()),
                                             "flag_precision":float((pred&g).sum()/pred.sum().clamp_min(1)),
                                             "flag_recall":float((pred&g).sum()/g.sum().clamp_min(1))}
            results.append(result)
        summary={"attempted":len(ids),"valid":len(valid),"failed":len(ids)-len(valid),
                 **(summarize(valid) if valid else {"cases":0,"surface_mean_mm":None,"surface_p95_mm":None,"margin_max_mm":None,"ideal_cases":0})}
        if self.interpolation!="none":
            summary["head_diagnostics"]={k:float(np.mean([a["head_diagnostics"][k] for a in results])) for k in results[0]["head_diagnostics"]}
        summary["occupancy"]={}
        for r in RESOLUTIONS[1:]:
            available=[a["occupancy"][str(r)] for a in results if str(r) in a["occupancy"]]
            summary["occupancy"][str(r)]={"evaluated":len(available),**{k:float(np.mean([a[k] for a in available])) for k in ("iou","precision","recall","predicted","target")}} if available else {"evaluated":0}
        save_json(folder/"report.json",{"complete":True,"epoch":epoch,"split":split,"summary":summary,"cases":results})
        self.model.train()
        return summary

    def report(self,progress=None):
        value={**self.contract,"epoch":self.epoch,"step":self.step,"history":self.history,"complete":self.epoch==EPOCHS}
        if progress is not None:value["progress"]=progress
        save_json(self.out/"report.json",value)

    def run(self):
        self.report()
        print("DIRECT_FDG_START",json.dumps({**self.contract,"epoch":self.epoch,"step":self.step}),flush=True)
        for epoch in range(self.epoch+1,EPOCHS+1):
            self.model.train();ids=np.random.default_rng(SEED+epoch).permutation(self.train)
            started=time.perf_counter();total=torch.zeros((),device="cuda");parts={};seen=0
            torch.cuda.reset_peak_memory_stats()
            for offset in range(0,len(ids),BS):
                ix=ids[offset:offset+BS].tolist()
                self.opt.zero_grad(set_to_none=True);loss,details=self.get_loss(ix)
                assert torch.isfinite(loss)
                loss.backward()
                if self.step==0:
                    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in self.params)
                    print("DIRECT_FDG_REAL_BATCH_OK",float(loss),flush=True)
                self.clip(self.params,error_if_nonfinite=True,foreach=True);self.opt.step()
                total+=loss.detach()*len(ix);seen+=len(ix);self.step+=1
                for k,v in details.items():parts[k]=parts.get(k,torch.zeros((),device="cuda"))+v.detach()*len(ix)
                if self.step==1 or self.step%20==0 or seen==len(ids):
                    progress={"epoch":epoch,"step":self.step,"seen":seen,"loss":float(loss),
                              "loss_parts":{k:float(v.detach()) for k,v in details.items()},
                              "samples_per_second":seen/(time.perf_counter()-started),"peak_mib":torch.cuda.max_memory_allocated()/2**20}
                    self.report(progress);print("DIRECT_FDG_PROGRESS",json.dumps(progress,allow_nan=False),flush=True)
            rec={"epoch":epoch,"step":self.step,"loss":float(total/seen),"loss_parts":{k:float(v/seen) for k,v in parts.items()},
                 "samples_per_second":seen/(time.perf_counter()-started),"peak_mib":torch.cuda.max_memory_allocated()/2**20}
            improved=False
            if epoch==1 or epoch%5==0:
                rec["validation"]=self.validate(self.held,epoch,"validation")
                rec["train_validation"]=self.validate(self.train20,epoch,"train_eval")
                if rec["validation"]["valid"]==20:
                    score=rec["validation"]["surface_mean_mm"];improved=score<self.best
                    if improved:self.best=score
            self.history.append(rec);self.epoch=epoch
            ck={"contract":self.contract,"model":self.model.state_dict(),"optimizer":self.opt.state_dict(),"clip":self.clip.state_dict(),
                "epoch":epoch,"step":self.step,"history":self.history,"best":self.best,
                "cpu_rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state(),
                "numpy_rng":np.random.get_state(),"python_rng":random.getstate()}
            tmp=self.out/"last.tmp";torch.save(ck,tmp);tmp.replace(self.path)
            if improved:
                link=self.out/"best.tmp";link.unlink(missing_ok=True);os.link(self.path,link);link.replace(self.out/"best.pt")
            self.report();print("DIRECT_FDG_EPOCH",json.dumps(rec,allow_nan=False),flush=True)
        print("DIRECT_FDG_COMPLETE",json.dumps({"epoch":self.epoch,"step":self.step}),flush=True)


if __name__=="__main__":
    interpolation=os.environ.get("TF_GRID_INTERPOLATION","none")
    expected="L40S" if interpolation=="single" else "4090"
    assert torch.cuda.device_count()==1 and expected in torch.cuda.get_device_name(0)
    torch.manual_seed(SEED);random.seed(SEED);np.random.seed(SEED)
    torch.set_float32_matmul_precision("high")
    DirectFDGTraining(interpolation=interpolation).run()
