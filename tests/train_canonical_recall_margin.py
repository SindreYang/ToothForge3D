"""Stage 4: controlled ten-epoch recall/margin-local experiment.
Same bank, seed, architecture and optimizer LRs as stage 3; source best is read-only.
Local occupancy and margin-region terms are surrogates, NOT differentiable mesh
topology or an exact boundary-to-line loss. No template or post-repair in metrics.
"""
import hashlib
import json
import os
from collections import Counter,defaultdict
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
import torch.nn.functional as F
from tests.train_canonical_augmentations import AugmentedTraining,AugmentedCases,DiskCases,compact
from tests.prepare_canonical_full import POLICY,FDIS
from tests.prepare_canonical_augmentations import AUG_POLICY
from tests.molar6_fdg_data import AUG_RUN,save_atomic
from tests.run_wide_fdg_500 import WideFDGModel,create_light_fdg_model,CrownFDGLoss

EPOCHS=10
N=3640
HEAD_LR=5e-5
BACKBONE_LR=1e-5

class RecallMarginPilot(AugmentedTraining):
    @staticmethod
    def tversky(logits,target):
        p=logits.sigmoid()
        tp=(p*target).sum()
        fp=(p*(1-target)).sum()
        fn=((1-p)*target).sum()
        return 1-(tp+1)/(tp+.4*fp+.6*fn+1)

    def loss(self,model,generator):
        cache=model.encode(self.condition)
        coords=self.query(model,cache,generator)
        parts=[model.predict_at_coords(cache,p[None]) for p in coords.split(8192)]
        out={k:torch.cat([p[k][0] for p in parts]) for k in parts[0]}
        n=len(self.gt)
        coarse=cache["coarse_logits"].float()
        cl=CrownFDGLoss._safe_bce(coarse,self.batch["coarse_target"].float(),20.)+CrownFDGLoss._dice(coarse,self.batch["coarse_target"].float())
        fine=out["fine_logits"].float();ft=torch.zeros_like(fine);ft[:n]=1
        fl=.6*F.softplus(-fine[:n]).mean()+.4*F.softplus(fine[n:]).mean()+.5*self.tversky(fine,ft)
        flags=out["intersected_logits"].float();truth=self.flags.float()
        pos=(F.softplus(-flags[:n])*truth).sum()/truth.sum().clamp_min(1)
        neg=(F.softplus(flags[:n])*(1-truth)).sum()/(1-truth).sum().clamp_min(1)
        il=.9*pos+.55*neg+.5*self.tversky(flags[:n],truth)+.2*F.softplus(flags[n:]).mean()
        offsets=out["dual_offsets"][:n].float()
        ol=F.smooth_l1_loss(offsets,self.offsets.float(),beta=.1)
        edge,normal,_,_=self.geometry_terms(offsets)
        size=F.smooth_l1_loss(cache["predicted_size"].float(),self.batch["size"].float(),beta=.2)
        with torch.no_grad():
            center,scale=self.converter.get_condition_frame(self.sample["margin_line"].numpy())
            center=torch.as_tensor(center,device=offsets.device,dtype=torch.float32)
            line=self.batch["margin_line"][0].float()
            gt_mm=((self.gt.float()+self.offsets.float())/self.mc.resolution-.5)*scale+center
            dist=torch.cdist(gt_mm[None],line[None])[0].min(dim=1).values
            near=dist<=.6
            if not bool(near.any()):raise ValueError("no reference FDG cells near margin")
        mt=truth[near]
        margin_offset=F.smooth_l1_loss(offsets[near],self.offsets[near].float(),beta=.1)
        margin_recall=F.softplus(-fine[:n][near]).mean()
        margin_flags=(F.softplus(-flags[:n][near])*mt).sum()/mt.sum().clamp_min(1)
        margin=margin_offset+.5*margin_recall+.5*margin_flags
        # GT-edge endpoint joint occupancy surrogate, not predicted topology.
        a,b=self.geom_edges.T
        local_connect=torch.maximum(F.softplus(-fine[:n][a]),F.softplus(-fine[:n][b])).mean()
        loss=cl+fl+il+ol+.1*normal+.1*edge+.4*size+.2*margin+.1*local_connect
        return loss,{"coarse":cl,"fine":fl,"intersection":il,"flag_positive":pos,"flag_negative":neg,
                     "offset":ol,"normal":normal,"edge":edge,"size":size,"margin_local":margin,
                     "margin_offset":margin_offset,"margin_recall":margin_recall,
                     "margin_flags":margin_flags,"local_connect":local_connect}

    def evaluate(self,model,entries,epoch,export=False):
        result=super().evaluate(model,entries,epoch,export)
        vals=[r["margin_to_surface_max_mm"] for r in result["rows"] if "margin_to_surface_max_mm" in r]
        result["margin_to_surface_max_mm"]=float(np.mean(vals)) if vals else None
        return result

    def robust_score(self,primary,robust):
        p=super().robust_score(primary,robust)
        if not p[0]:return p
        a,b=self.baseline_metrics
        gate=bool(primary["iou"]>=a["iou"]+.02 and primary["recall"]>=a["recall"]
                  and primary["flag_recall"]>=a["flag_recall"]+.05
                  and primary["precision"]>=a["precision"]*.95
                  and primary["flag_precision"]>=a["flag_precision"]*.95
                  and primary["surface_p95_mm"]<=a["surface_p95_mm"]
                  and primary["nonmanifold"]<=a["nonmanifold"]
                  and primary["boundary"]<=a["boundary"]
                  and primary["margin_to_surface_max_mm"] is not None
                  and primary["margin_to_surface_max_mm"]<=a["margin_to_surface_max_mm"]
                  and robust["group_mean_iou"]>=b["group_mean_iou"]
                  and robust["group_mean_p95_mm"]<=b["group_mean_p95_mm"]
                  and robust["nonmanifold"]<=b["nonmanifold"])
        return (True,gate,p[2])

    def run(self):
        torch.backends.cudnn.benchmark=False
        manifest=self.project/"outputs/regression/runs"/AUG_RUN/"molar6/augmented_manifest.json"
        digest=hashlib.sha256(manifest.read_bytes()).hexdigest()
        base_root=self.project/"outputs/training/molar6_canonical_original_cache_v1"/digest[:16]
        root=self.project/"outputs/training/molar6_canonical_aug_cache_v1"/digest[:16]
        inv=json.loads((root/"inventory.json").read_text())
        base=json.loads((base_root/"inventory.json").read_text())
        assert inv["complete"] and inv["policy"]==AUG_POLICY and inv["base_policy"]==POLICY and inv["manifest_sha256"]==digest
        assert base["complete"] and not base["errors"] and base["policy"]==POLICY and base["manifest_sha256"]==digest
        entries=inv["entries"];base_entries=base["entries"]
        assert Counter(e["split"] for e in entries)==Counter(train=N,holdout=365)
        assert len({(e["group_index"],e["slot"]) for e in entries})==4005
        assert Counter((e["split"],e["fdi"]) for e in base_entries)==Counter({(s,f):n for s,n in (("train",50),("holdout",5)) for f in FDIS})
        by_id={e["group_index"]:e for e in base_entries}
        for e in entries:
            b=by_id[e["group_index"]]
            assert e["split"]==b["split"] and e["fdi"]==b["fdi"] and e["base_file"]==b["file"] and e["preparation_points"]>=1024
        train_groups={e["group_index"] for e in entries if e["split"]=="train"}
        val_groups={e["group_index"] for e in entries if e["split"]=="holdout"}
        assert len(train_groups)==200 and len(val_groups)==20 and not train_groups&val_groups
        encoded=[{**e,"source_group":e["group_index"],"group_index":e["group_index"]*100+e["slot"]} for e in entries]
        bank=[e for e in encoded if e["split"]=="train"]
        aug_hold=[e for e in encoded if e["split"]=="holdout"]
        hold=[e for e in base_entries if e["split"]=="holdout"]
        self.mode="augmented"
        self.cases={"augmented":AugmentedCases(entries,base_entries,digest),
                    "original_holdout":DiskCases(base_entries,POLICY,digest)}
        sample=self.cases[self.mode][bank[0]["group_index"]]["sample"]
        source=self.project/"outputs/training/molar6_canonical_augmented_v1/best.pt"
        initial=torch.load(source,map_location="cpu",weights_only=True)
        assert initial["stage"]==3 and initial["epoch"]==initial["best_epoch"]==0
        assert initial["contract"]["manifest_sha256"]==digest and initial["contract"]["policy"]==AUG_POLICY
        assert initial["frame_mode"]=="canonical_frame" and not initial["views_enabled"]
        source_digest=hashlib.sha256(source.read_bytes()).hexdigest()
        self.report.update(experiment="canonical_recall_margin_pilot",stage=4,stage4_authorized=True,
                           epochs=EPOCHS,steps=EPOCHS*N,train_groups=200,holdout_groups=20,
                           train_conditions=N,holdout_conditions=365,initial_checkpoint=str(source),
                           initial_epoch=0,views_enabled=False,policy=AUG_POLICY,head_lr=HEAD_LR,
                           backbone_lr=BACKBONE_LR,loss_policy="recall_margin_local_v1",
                           preparation_only_frame_assumed=True,evaluations=[])
        torch.manual_seed(1024);torch.cuda.manual_seed_all(1024)
        base_model=create_light_fdg_model(image_dim=sample["view_features"].shape[-1],margin_points=sample["margin_line"].shape[0],config=self.mc)
        model=WideFDGModel(base_model.condition_encoder,self.mc).cuda()
        model.load_state_dict(initial["model"],strict=True);del initial,base_model
        heads=[];slow=[]
        for name,p in model.named_parameters():
            (heads if name.startswith(("coarse_head.","local_head.","class_capacity.","offset_fourier.","offset_capacity.")) else slow).append(p)
        opt=torch.optim.AdamW([{"params":slow,"lr":BACKBONE_LR},{"params":heads,"lr":HEAD_LR}],weight_decay=.01,betas=(.9,.95))
        gen=torch.Generator(device="cuda")
        persistent=self.project/"outputs/training/molar6_canonical_recall_margin_v1"
        persistent.mkdir(parents=True,exist_ok=True)
        resume=persistent/"last.pt";best_file=persistent/"best.pt"
        contract={"manifest_sha256":digest,"aug_inventory_sha256":hashlib.sha256((root/"inventory.json").read_bytes()).hexdigest(),
                  "source_sha256":source_digest,"policy":AUG_POLICY,"epochs":EPOCHS,
                  "train_conditions":N,"holdout_conditions":365,"loss_policy":"recall_margin_local_v1"}
        def checkpoint(path,epoch,best,best_epoch,baseline,history):
            save_atomic({"model":model.state_dict(),"optimizer":opt.state_dict(),"epoch":epoch,"step":epoch*N,
                         "contract":contract,"best_score":list(best),"best_epoch":best_epoch,
                         "baseline":baseline,"history":history,"stage":4,"frame_mode":"canonical_frame","views_enabled":False},path)
        if resume.exists():
            state=torch.load(resume,map_location="cpu",weights_only=True);assert state["contract"]==contract
            model.load_state_dict(state["model"],strict=True);opt.load_state_dict(state["optimizer"])
            start=int(state["epoch"]);best=tuple(state["best_score"]);best_epoch=int(state["best_epoch"])
            baseline=state["baseline"];history=state["history"];del state
            self.baseline_metrics=(baseline["original"],baseline["augmented"])
            assert best_file.exists()
        else:
            start=0;history=[]
            previous=self.project/"outputs/training/molar6_canonical_augmented_v1/last.pt"
            prior=torch.load(previous,map_location="cpu",weights_only=True)
            assert prior["stage"]==3 and prior["epoch"]==20
            model.load_state_dict(prior["model"],strict=True);del prior
            self.cases["previous_last"]=self.cases["original_holdout"]
            self.mode="previous_last"
            last_metrics=self.evaluate(model,hold,20,export=True)
            self.report["previous_last"]=compact(last_metrics)
            self.emit({"event":"previous_last_compare","original":compact(last_metrics)})
            prior=torch.load(source,map_location="cpu",weights_only=True)
            model.load_state_dict(prior["model"],strict=True);del prior
            primary,robust=self.evaluate_both(model,hold,aug_hold,0,True)
            self.baseline_metrics=(primary,robust)
            baseline={"original":primary,"augmented":robust};best=self.robust_score(primary,robust);best_epoch=0
            checkpoint(best_file,0,best,best_epoch,baseline,history)
            checkpoint(resume,0,best,best_epoch,baseline,history)
        self.report.update(baseline=baseline,evaluations=history,checkpoint_directory=str(persistent),best_epoch=best_epoch)
        self.emit({"event":"aug_train_start","start_epoch":start,"epochs":EPOCHS,"steps_per_epoch":N,
                   "checkpoint_directory":str(persistent),"baseline_original":compact(baseline["original"]),
                   "baseline_augmented":compact(baseline["augmented"])})
        for epoch in range(start+1,EPOCHS+1):
            started=perf_counter();model.train()
            torch.manual_seed(1024+epoch);torch.cuda.manual_seed_all(1024+epoch);gen.manual_seed(155024+epoch)
            losses=defaultdict(float)
            for count,i in enumerate(np.random.default_rng(1024+epoch).permutation(len(bank)),1):
                e=bank[int(i)];self.activate(self.cases["augmented"][e["group_index"]])
                opt.zero_grad(set_to_none=True);loss,terms=self.loss(model,gen)
                if not bool(torch.isfinite(loss)):raise FloatingPointError("nonfinite augmented loss")
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
                for k,v in {"total":loss,**terms}.items():losses[k]+=float(v.detach())
                if count%200==0 or count==N:
                    self.emit({"event":"aug_train_progress","epoch":epoch,"epochs":EPOCHS,"epoch_step":count,
                               "step":(epoch-1)*N+count,"steps":EPOCHS*N,"loss":{k:v/count for k,v in losses.items()},
                               "seconds":perf_counter()-started})
            losses={k:v/N for k,v in losses.items()}
            self.emit({"event":"aug_train_epoch","epoch":epoch,"epochs":EPOCHS,"step":epoch*N,"loss":losses,"seconds":perf_counter()-started})
            if True:
                primary,robust=self.evaluate_both(model,hold,aug_hold,epoch,True)
                key=self.robust_score(primary,robust)
                history.append({"epoch":epoch,"original":primary,"augmented":robust,"loss":losses,"research_gate":key[1]})
                if key>best:
                    best=key;best_epoch=epoch
                    checkpoint(best_file,epoch,best,best_epoch,baseline,history)
                self.emit({"event":"aug_train_validation","epoch":epoch,"best_epoch":best_epoch,"research_gate":key[1],
                           "original":compact(primary),"augmented":compact(robust)})
            checkpoint(resume,epoch,best,best_epoch,baseline,history)
            self.report.update(evaluations=history,best_epoch=best_epoch,completed_epochs=epoch);self.save()
        self.report.update(complete=True,completed_epochs=EPOCHS,best_epoch=best_epoch,research_gate=best[1],extension_authorized=False)
        self.emit({"event":"aug_train_complete","directory":str(self.output),"checkpoint_directory":str(persistent),
                   "epochs":EPOCHS,"best_epoch":best_epoch,"research_gate":best[1]})

def main():
    if os.environ.get("GITHUB_ACTIONS")=="true" and os.environ.get("RUNNER_NAME")!="runner-toothforge3d-wsl2-rtx4060":
        raise RuntimeError("Stage 4 training requires runner-toothforge3d-wsl2-rtx4060; refusing to train on monitor runner")
    exp=RecallMarginPilot(Path(os.environ["TF_PROJECT"]),Path(os.environ["TF_DB"]),Path(os.environ["TF_RESULTS"])/"canonical_recall_margin_pilot")
    try:exp.run()
    finally:exp.save()

if __name__=="__main__":main()
