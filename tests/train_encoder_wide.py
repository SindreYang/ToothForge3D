"""Encoder-only PTv3 and widened MLP continuation; unchanged canonical data and surface loss."""
import hashlib
import json
import os
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from tests.train_canonical_full_originals import FullOriginals,DiskCases
from tests.prepare_canonical_full import POLICY,FDIS
from tests.prepare_canonical_augmentations import AUG_POLICY
from tests.molar6_fdg_data import AUG_RUN,save_atomic
from tests.run_wide_fdg_500 import WideFDGModel,create_light_fdg_model
from src.encoder_wide_fdg import ARCHITECTURE,upgrade_wide_fdg
from src.encoder_wide_fdg_v2 import ARCHITECTURE_V2,build_encoder_wide_v2,transfer_stage3_backbone
from src.encoder_wide_fdg_v3 import ARCHITECTURE_V3,build_encoder_wide_v3
from tests.train_canonical_surface_pilot import SurfacePilot

EPOCHS=int(os.environ.get("TF_ENCODER_EPOCHS", "100"))
VARIANT=os.environ.get("TF_ENCODER_VARIANT", "v1")
assert VARIANT in ("v1", "v2", "v3")
if VARIANT == "v2": ARCHITECTURE=ARCHITECTURE_V2
elif VARIANT == "v3": ARCHITECTURE=ARCHITECTURE_V3
N=3640
HEAD_LR=3e-4
BACKBONE_LR=1e-5

def compact(result):
    return {k:v for k,v in result.items() if k!="rows"}

class AugmentedCases:
    def __init__(self,entries,base_entries,digest):
        self.entries={e["group_index"]*100+e["slot"]:e for e in entries}
        self.base=DiskCases(base_entries,POLICY,digest)
    @lru_cache(maxsize=12)
    def original(self,group):
        return self.base[group]
    def __getitem__(self,key):
        e=self.entries[key];base=self.original(e["group_index"])
        x=torch.load(e["file"],map_location="cpu",weights_only=True)
        assert x["entry"]==e and x["policy"]==AUG_POLICY and e["preparation_points"]>=1024
        sample={**base["sample"],**{k:x[k] for k in ("jaw_points","jaw_labels","margin_line")}}
        assert sample["jaw_points"].shape==(4096,6) and sample["margin_line"].shape==(128,3)
        assert not bool(sample["view_mask"].any()) and bool(sample["jaw_present"])
        return {**base,"sample":sample,"slot":key}

class EncoderWideTraining(FullOriginals):
    loss = SurfacePilot.loss
    def evaluate_both(self,model,hold,aug_hold,epoch,all_aug):
        self.mode="original_holdout"
        primary=self.evaluate(model,hold,epoch,export=True)
        robust=None
        if all_aug:
            self.mode="augmented"
            result=self.evaluate(model,aug_hold,epoch,export=False)
            meta={e["group_index"]:e for e in aug_hold}
            groups=defaultdict(list);modes=defaultdict(list)
            for r in result["rows"]:
                e=meta[r["group_index"]]
                r["source_group"]=e["source_group"];r["mode"]=e["mode"]
                groups[e["source_group"]].append(r);modes[e["mode"]].append(r)
            def stats(rows):
                keys=("iou","surface_p95_mm","largest_component","components","nonmanifold","boundary","flag_recall","flag_precision")
                return {"cases":len(rows),"decoded":sum(r["decoded"] for r in rows),
                        "topology_pass":sum(bool(r.get("topology_pass")) for r in rows),
                        **{k:float(np.mean([r[k] for r in rows if k in r])) if any(k in r for r in rows) else None for k in keys}}
            by_group=[stats(rs) for rs in groups.values()]
            robust={**result,"by_mode":{m:stats(rs) for m,rs in modes.items()},
                    "group_mean_iou":float(np.mean([r["iou"] for r in by_group])),
                    "group_mean_p95_mm":float(np.mean([r["surface_p95_mm"] for r in by_group if r["surface_p95_mm"] is not None])) if any(r["surface_p95_mm"] is not None for r in by_group) else None}
        self.mode="augmented"
        return primary,robust

    @staticmethod
    def robust_score(primary,robust):
        p=FullOriginals.score(primary)
        if robust is None or robust["decoded"]!=365 or robust["group_mean_p95_mm"] is None or not p[0]:
            return (False,False,-1e9)
        gate=bool(p[1] and robust["group_mean_iou"]>=.20 and robust["group_mean_p95_mm"]<=1.6)
        quality=.6*p[2]+.4*(robust["group_mean_iou"]-.10*robust["group_mean_p95_mm"]
                            -.05*robust["nonmanifold"]/2348.65-.1*(1-robust["largest_component"])
                            -.03*robust["boundary"]/4060.35+.05*robust["flag_recall"])
        return (True,gate,float(quality))

    def run(self):
        torch.backends.cudnn.benchmark=False
        manifest=Path(os.environ.get("TF_ENCODER_MANIFEST",str(self.project/"outputs/regression/runs"/AUG_RUN/"molar6/augmented_manifest.json")))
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
        source=Path(os.environ.get("TF_ENCODER_SOURCE",str(self.project/"outputs/training/molar6_canonical_augmented_v1/best.pt")))
        initial=torch.load(source,map_location="cpu",weights_only=True)
        assert initial["stage"]==3 and initial["epoch"]==initial["best_epoch"]
        assert initial["contract"]["manifest_sha256"]==digest and initial["contract"]["policy"]==AUG_POLICY
        assert initial["frame_mode"]=="canonical_frame" and not initial["views_enabled"]
        source_digest=hashlib.sha256(source.read_bytes()).hexdigest()
        self.report.update(experiment=ARCHITECTURE,stage=6,
                           epochs=EPOCHS,steps=EPOCHS*N,train_groups=200,holdout_groups=20,
                           train_conditions=N,holdout_conditions=365,initial_checkpoint=str(source),
                           initial_epoch=int(initial["epoch"]),views_enabled=False,policy=AUG_POLICY,head_lr=HEAD_LR,
                           backbone_lr=BACKBONE_LR,loss_policy="balanced_precision_recall_surface_v1",
                           preparation_only_frame_assumed=True,evaluations=[])
        torch.manual_seed(1024);torch.cuda.manual_seed_all(1024)
        base_model=create_light_fdg_model(image_dim=sample["view_features"].shape[-1],margin_points=sample["margin_line"].shape[0],config=self.mc)
        model=WideFDGModel(base_model.condition_encoder,self.mc).cuda()
        model.load_state_dict(initial["model"],strict=True)
        if VARIANT == "v3":
            del model,base_model
            model=build_encoder_wide_v3(WideFDGModel,image_dim=sample["view_features"].shape[-1],
                                        margin_points=sample["margin_line"].shape[0],config=self.mc).cuda()
            self.mc=model.config
            self.report.update(initialization="fresh_v3",initial_checkpoint=None,initial_epoch=0,
                               verified_reference_checkpoint=str(source),backbone_lr=HEAD_LR)
            self.emit({"event":"encoder_v3_initialization","initialization":"fresh_v3",
                       "parameters":sum(p.numel() for p in model.parameters())})
        elif VARIANT == "v2":
            old_state=initial["model"]
            del model,base_model
            model=build_encoder_wide_v2(WideFDGModel,image_dim=sample["view_features"].shape[-1],
                                        margin_points=sample["margin_line"].shape[0],config=self.mc).cuda()
            self.mc=model.config
            migration=transfer_stage3_backbone(model,old_state)
            self.report["weight_migration"]=migration
            self.emit({"event":"encoder_v2_initialization",**migration,
                       "parameters":sum(p.numel() for p in model.parameters())})
        else:
            model=upgrade_wide_fdg(model)
            del base_model
        del initial
        self.arm="surface";self.gradient_checked=False
        self.surface_gen=torch.Generator(device="cuda")
        torch.cuda.manual_seed_all(1024)
        heads=[];slow=[]
        for name,p in model.named_parameters():
            if VARIANT=="v3":
                heads.append(p)
            elif VARIANT=="v2":
                (slow if name.startswith(("grid_stem.","backbone.","coarse_head.")) else heads).append(p)
            else:
                (heads if name.startswith(("local_head.","condition_encoder.point_encoder.fusion.")) else slow).append(p)
        opt=torch.optim.AdamW([{"params":slow,"lr":BACKBONE_LR},{"params":heads,"lr":HEAD_LR}],weight_decay=.01,betas=(.9,.95))
        gen=torch.Generator(device="cuda")
        if os.environ.get("TF_ENCODER_SMOKE")=="1":
            model.train();self.activate(self.cases["augmented"][bank[0]["group_index"]])
            gen.manual_seed(155024);self.surface_gen.manual_seed(850024)
            torch.cuda.reset_peak_memory_stats()
            opt.zero_grad(set_to_none=True);loss,terms=self.loss(model,gen)
            assert bool(torch.isfinite(loss))
            loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            self.emit({"event":"encoder_wide_smoke_ok","architecture":ARCHITECTURE,
                       "loss":float(loss.detach()),"grad_norm":float(grad),
                       "peak_allocated_mib":torch.cuda.max_memory_allocated()/2**20})
            return
        persistent=self.project/"outputs/training"/f"molar6_encoder_wide_{VARIANT}"
        persistent.mkdir(parents=True,exist_ok=True)
        resume=persistent/"last.pt";best_file=persistent/"best.pt"
        contract={"manifest_sha256":digest,"aug_inventory_sha256":hashlib.sha256((root/"inventory.json").read_bytes()).hexdigest(),
                  "source_sha256":source_digest,"policy":AUG_POLICY,"epochs":EPOCHS,
                  "train_conditions":N,"holdout_conditions":365,"loss_policy":"balanced_precision_recall_surface_v1","architecture":ARCHITECTURE}
        def checkpoint(path,epoch,best,best_epoch,baseline,history):
            save_atomic({"model":model.state_dict(),"optimizer":opt.state_dict(),"epoch":epoch,"step":epoch*N,
                         "contract":contract,"best_score":list(best),"best_epoch":best_epoch,
                         "baseline":baseline,"history":history,"stage":6,"architecture":ARCHITECTURE,"frame_mode":"canonical_frame","views_enabled":False},path)
        if resume.exists():
            state=torch.load(resume,map_location="cpu",weights_only=True);assert state["contract"]==contract
            model.load_state_dict(state["model"],strict=True);opt.load_state_dict(state["optimizer"])
            start=int(state["epoch"]);best=tuple(state["best_score"]);best_epoch=int(state["best_epoch"])
            baseline=state["baseline"];history=state["history"];del state
            assert best_file.exists()
        else:
            start=0;history=[]
            primary,robust=self.evaluate_both(model,hold,aug_hold,0,True)
            baseline={"original":primary,"augmented":robust};best=self.robust_score(primary,robust);best_epoch=0
            checkpoint(best_file,0,best,best_epoch,baseline,history)
            checkpoint(resume,0,best,best_epoch,baseline,history)
        self.report.update(baseline=baseline,evaluations=history,checkpoint_directory=str(persistent),best_epoch=best_epoch)
        self.emit({"event":"encoder_wide_train_start","start_epoch":start,"epochs":EPOCHS,"steps_per_epoch":N,
                   "checkpoint_directory":str(persistent),"baseline_original":compact(baseline["original"]),
                   "baseline_augmented":compact(baseline["augmented"])})
        for epoch in range(start+1,EPOCHS+1):
            started=perf_counter();model.train()
            torch.manual_seed(1024+epoch);torch.cuda.manual_seed_all(1024+epoch);gen.manual_seed(155024+epoch)
            self.surface_gen.manual_seed(850024+epoch)
            torch.cuda.reset_peak_memory_stats()
            losses=defaultdict(float)
            for count,i in enumerate(np.random.default_rng(1024+epoch).permutation(len(bank)),1):
                e=bank[int(i)];self.activate(self.cases["augmented"][e["group_index"]])
                opt.zero_grad(set_to_none=True);loss,terms=self.loss(model,gen)
                if not bool(torch.isfinite(loss)):raise FloatingPointError("nonfinite augmented loss")
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
                for k,v in {"total":loss,**terms}.items():losses[k]+=float(v.detach())
                if count%200==0 or count==N:
                    self.emit({"event":"encoder_wide_train_progress","epoch":epoch,"epochs":EPOCHS,"epoch_step":count,
                               "step":(epoch-1)*N+count,"steps":EPOCHS*N,"loss":{k:v/count for k,v in losses.items()},
                               "seconds":perf_counter()-started,"peak_allocated_mib":torch.cuda.max_memory_allocated()/2**20})
            losses={k:v/N for k,v in losses.items()}
            self.emit({"event":"encoder_wide_train_epoch","epoch":epoch,"epochs":EPOCHS,"step":epoch*N,"loss":losses,"seconds":perf_counter()-started})
            if epoch==1 or epoch%5==0:
                primary,robust=self.evaluate_both(model,hold,aug_hold,epoch,True)
                key=self.robust_score(primary,robust)
                history.append({"epoch":epoch,"original":primary,"augmented":robust,"loss":losses,"research_gate":key[1]})
                if key>best:
                    best=key;best_epoch=epoch
                    checkpoint(best_file,epoch,best,best_epoch,baseline,history)
                self.emit({"event":"encoder_wide_train_validation","epoch":epoch,"best_epoch":best_epoch,"research_gate":key[1],
                           "original":compact(primary),"augmented":compact(robust)})
            checkpoint(resume,epoch,best,best_epoch,baseline,history)
            self.report.update(evaluations=history,best_epoch=best_epoch,completed_epochs=epoch);self.save()
        self.report.update(complete=True,completed_epochs=EPOCHS,best_epoch=best_epoch,research_gate=best[1])
        self.emit({"event":"encoder_wide_train_complete","directory":str(self.output),"checkpoint_directory":str(persistent),
                   "epochs":EPOCHS,"best_epoch":best_epoch,"research_gate":best[1]})

def main():
    if os.environ.get("GITHUB_ACTIONS")=="true":
        if VARIANT in ("v2","v3"):
            if torch.cuda.device_count()!=1 or "L40S" not in torch.cuda.get_device_name(0):
                raise RuntimeError("V2/V3 requires isolated L40S")
        elif os.environ.get("RUNNER_NAME")!="runner-toothforge3d-wsl2-rtx4060":
            raise RuntimeError("V1 historical entry requires dedicated 4060 runner")
    exp=EncoderWideTraining(Path(os.environ["TF_PROJECT"]),Path(os.environ["TF_DB"]),Path(os.environ["TF_RESULTS"])/"encoder_wide_training")
    try:exp.run()
    finally:exp.save()

if __name__=="__main__":main()
