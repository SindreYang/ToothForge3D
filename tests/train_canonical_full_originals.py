"""Authorized 200-original-case canonical research fine-tuning.

Preserves prior checkpoints and independent 20-case validation. Stage 2 uses
original full inputs only. No augmented bank, template or mesh repair in inference.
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
from tests.finetune_canonical_precision import PrecisionPilot
from tests.prepare_canonical_full import POLICY,FDIS
from tests.molar6_fdg_data import save_atomic
from tests.canonical_data_paths import get_manifest_path
from tests.run_wide_fdg_500 import WideFDGModel,create_light_fdg_model,CrownFDGLoss

EPOCHS=50
HEAD_LR=1e-4
BACKBONE_LR=1e-5

class DiskCases:
    def __init__(self,entries,policy,digest):
        self.entries={e["group_index"]:e for e in entries}
        self.policy=policy;self.digest=digest
    def __getitem__(self,index):
        e=self.entries[index]
        x=torch.load(e["file"],map_location="cpu",weights_only=True)
        assert x["entry"]==e and x["policy"]==self.policy and x["manifest_sha256"]==self.digest
        return {"sample":x["sample"],"geometry":x["geometry"],"vertices":x["vertices"].numpy(),
                "faces":x["faces"].numpy(),"split":e["split"],"fdi":e["fdi"],"slot":index}

class FullOriginals(PrecisionPilot):
    def loss(self,model,generator):
        # Middle ground between recall-oriented control and the more fragmented
        # precision pilot. Keep its background penalty, soften the negative bias.
        cache=model.encode(self.condition)
        coords=self.query(model,cache,generator)
        parts=[model.predict_at_coords(cache,p[None]) for p in coords.split(8192)]
        out={k:torch.cat([p[k][0] for p in parts]) for k in parts[0]}
        n=len(self.gt)
        coarse=cache["coarse_logits"].float();target=self.batch["coarse_target"].float()
        cl=CrownFDGLoss._safe_bce(coarse,target,20.)+CrownFDGLoss._dice(coarse,target)
        fine=out["fine_logits"].float();ft=torch.zeros_like(fine);ft[:n]=1
        fl=.5*(F.softplus(-fine[:n]).mean()+F.softplus(fine[n:]).mean())+.5*self.tversky(fine,ft)
        flags=out["intersected_logits"].float();truth=self.flags.float()
        pos=(F.softplus(-flags[:n])*truth).sum()/truth.sum().clamp_min(1)
        neg=(F.softplus(flags[:n])*(1-truth)).sum()/(1-truth).sum().clamp_min(1)
        il=.65*pos+.65*neg+.5*self.tversky(flags[:n],truth)+.35*F.softplus(flags[n:]).mean()
        offsets=out["dual_offsets"][:n].float()
        ol=F.smooth_l1_loss(offsets,self.offsets.float(),beta=.1)
        edge,normal,_,_=self.geometry_terms(offsets)
        size=F.smooth_l1_loss(cache["predicted_size"].float(),self.batch["size"].float(),beta=.2)
        loss=cl+fl+il+ol+.1*normal+.1*edge+.4*size
        return loss,{"coarse":cl,"fine":fl,"intersection":il,"flag_positive":pos,"flag_negative":neg,
                     "offset":ol,"normal":normal,"edge":edge,"size":size}

    @staticmethod
    def score(v):
        # Missing decodes cannot improve selection. Balance geometric precision
        # and connectivity; do not select solely on nonmanifold count.
        if v["decoded"]!=20:return (False,False,-1e9)
        good=bool(v["iou"]>=.20 and v["surface_p95_mm"]<=1.6 and v["nonmanifold"]<=2348.65
                  and v["boundary"]<=4060.35 and v["largest_component"]>=.95 and v["flag_recall"]>=.29241863)
        quality=(v["iou"]-.10*v["surface_p95_mm"]-.05*v["nonmanifold"]/2348.65
                 -.10*(1-v["largest_component"])-.03*v["boundary"]/4060.35
                 +.05*v["flag_recall"])
        return (True,good,float(quality))

    def run(self):
        torch.backends.cudnn.benchmark=False
        manifest=get_manifest_path(self.project)
        digest=hashlib.sha256(manifest.read_bytes()).hexdigest()
        root=self.project/"outputs/training/molar6_canonical_original_cache_v1"/digest[:16]
        inv=json.loads((root/"inventory.json").read_text())
        assert inv["complete"] and not inv["errors"] and inv["policy"]==POLICY and inv["manifest_sha256"]==digest
        entries=inv["entries"];bank=[e for e in entries if e["split"]=="train"];hold=[e for e in entries if e["split"]=="holdout"]
        assert len(bank)==200 and len(hold)==20 and len({e["group_index"] for e in entries})==220
        assert Counter((e["split"],e["fdi"]) for e in entries)==Counter({(s,f):n for s,n in (("train",50),("holdout",5)) for f in FDIS})
        assert not ({e["original_path"] for e in bank}&{e["original_path"] for e in hold})
        self.mode="full_originals"
        self.cases={self.mode:DiskCases(entries,POLICY,digest)}
        sample=self.cases[self.mode][bank[0]["group_index"]]["sample"]
        source=self.project/"outputs/regression/runs/47131264715-1/canonical_precision_pilot/precision/pilot_last.pt"
        initial=torch.load(source,map_location="cpu",weights_only=True)
        assert initial["source_step"]==1820000 and initial["pilot_epoch"]==10 and initial["loss_mode"]=="precision"
        assert initial["frame_mode"]=="canonical_frame" and not initial["views_enabled"]
        source_digest=hashlib.sha256(source.read_bytes()).hexdigest()
        self.report.update(experiment="canonical_full_originals",stage=2,stage2_authorized=True,
                           authorization="user_approved_original_200_research",epochs=EPOCHS,steps=EPOCHS*200,
                           train_groups=200,holdout_groups=20,augmented=False,views_enabled=False,
                           initial_checkpoint=str(source),source_sha256=source_digest,policy=POLICY,
                           head_lr=HEAD_LR,backbone_lr=BACKBONE_LR,
                           loss_policy="balanced_precision_recall_v1",evaluations=[])
        self.mode="full_originals"
        torch.manual_seed(1024);torch.cuda.manual_seed_all(1024)
        base=create_light_fdg_model(image_dim=sample["view_features"].shape[-1],margin_points=sample["margin_line"].shape[0],config=self.mc)
        model=WideFDGModel(base.condition_encoder,self.mc).cuda()
        model.load_state_dict(initial["model"],strict=True);del initial,base
        heads=[];slow=[]
        for name,p in model.named_parameters():
            (heads if name.startswith(("coarse_head.","local_head.","class_capacity.","offset_fourier.","offset_capacity.")) else slow).append(p)
        opt=torch.optim.AdamW([{"params":slow,"lr":BACKBONE_LR},{"params":heads,"lr":HEAD_LR}],weight_decay=.01,betas=(.9,.95))
        gen=torch.Generator(device="cuda")
        # Stable path survives runner restart. Source checkpoint is never overwritten.
        persistent=self.project/"outputs/training/molar6_canonical_full_originals_v1"
        persistent.mkdir(parents=True,exist_ok=True)
        resume=persistent/"last.pt";best_file=persistent/"best.pt"
        contract={"manifest_sha256":digest,"source_sha256":source_digest,"policy":POLICY,"epochs":EPOCHS,
                  "train_groups":200,"holdout_groups":20,"loss_policy":"balanced_precision_recall_v1"}
        def checkpoint(path,epoch,best,best_epoch,baseline,history):
            save_atomic({"model":model.state_dict(),"optimizer":opt.state_dict(),"epoch":epoch,
                         "step":epoch*200,"contract":contract,"best_score":list(best),"best_epoch":best_epoch,
                         "baseline":baseline,"history":history,"stage":2,"frame_mode":"canonical_frame",
                         "views_enabled":False},path)
        if resume.exists():
            state=torch.load(resume,map_location="cpu",weights_only=True)
            assert state["contract"]==contract
            model.load_state_dict(state["model"],strict=True);opt.load_state_dict(state["optimizer"])
            start=int(state["epoch"]);best=tuple(state["best_score"]);best_epoch=int(state["best_epoch"])
            baseline=state["baseline"];history=state["history"];del state
            assert best_file.exists()
        else:
            start=0;history=[]
            baseline=self.evaluate(model,hold,0,export=True)
            best=self.score(baseline);best_epoch=0
            checkpoint(best_file,0,best,best_epoch,baseline,history)
            checkpoint(resume,0,best,best_epoch,baseline,history)
        self.report.update(baseline=baseline,evaluations=history,checkpoint_directory=str(persistent),best_epoch=best_epoch)
        self.emit({"event":"full_train_start","start_epoch":start,"epochs":EPOCHS,"steps_per_epoch":200,
                   "checkpoint_directory":str(persistent),"baseline":{k:v for k,v in baseline.items() if k!="rows"}})
        for epoch in range(start+1,EPOCHS+1):
            started=perf_counter();model.train()
            torch.manual_seed(1024+epoch);torch.cuda.manual_seed_all(1024+epoch)
            gen.manual_seed(155024+epoch)
            losses=defaultdict(float)
            for i in np.random.default_rng(1024+epoch).permutation(len(bank)):
                e=bank[int(i)];self.activate(self.cases[self.mode][e["group_index"]])
                opt.zero_grad(set_to_none=True)
                loss,terms=self.loss(model,gen)
                if not bool(torch.isfinite(loss)):raise FloatingPointError("nonfinite full-data loss")
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
                for k,v in {"total":loss,**terms}.items():losses[k]+=float(v.detach())/len(bank)
            self.emit({"event":"full_train_epoch","epoch":epoch,"epochs":EPOCHS,"step":epoch*200,"loss":dict(losses),"seconds":perf_counter()-started})
            val=None
            if epoch==1 or epoch%5==0:
                val=self.evaluate(model,hold,epoch,export=True)
                key=self.score(val)
                history.append({"epoch":epoch,"holdout":val,"loss":dict(losses),"research_gate":key[1]})
                if key>best:
                    best=key;best_epoch=epoch
                    checkpoint(best_file,epoch,best,best_epoch,baseline,history)
                self.emit({"event":"full_train_validation","epoch":epoch,"best_epoch":best_epoch,"research_gate":key[1],
                           "holdout":{k:v for k,v in val.items() if k!="rows"}})
            checkpoint(resume,epoch,best,best_epoch,baseline,history)
            self.report.update(evaluations=history,best_epoch=best_epoch,completed_epochs=epoch)
            self.save()
        self.report.update(complete=True,completed_epochs=EPOCHS,best_epoch=best_epoch,augmented_training_authorized=False)
        self.emit({"event":"full_train_complete","directory":str(self.output),"checkpoint_directory":str(persistent),
                   "epochs":EPOCHS,"best_epoch":best_epoch,"research_gate":best[1],"augmented_training_authorized":False})

def main():
    exp=FullOriginals(Path(os.environ["TF_PROJECT"]),Path(os.environ["TF_DB"]),Path(os.environ["TF_RESULTS"])/"canonical_full_training")
    try:exp.run()
    finally:exp.save()

if __name__=="__main__":main()
