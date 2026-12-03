"""Small paired follow-up, preserving canonical coordinate convention and weights.

Compare the prior loss to a precision-oriented FDG loss; no template deformation,
no post-processing of predicted meshes, no automatic full-data training.
"""
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from sindre.lmdb import Reader
from tests.finetune_canonical_pilot import CanonicalPilot
from tests.molar6_fdg_data import SOURCE,AUG_RUN
from tests.run_wide_fdg_500 import WideFDGModel,create_light_fdg_model,CrownFDGLoss

class PrecisionPilot(CanonicalPilot):
    def select(self):
        bank,hold=self.get_bank()
        path=self.project/"outputs/regression/runs"/AUG_RUN/"molar6/augmented_manifest.json"
        groups=defaultdict(list)
        for r in json.loads(path.read_text()):groups[r["group"]].append(r)
        digest=hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        selected={e["group_index"] for e in bank}
        extra=defaultdict(list)
        for gi,(_,rows) in enumerate(sorted(groups.items())):
            if rows[0]["split"]!="train" or gi in selected:continue
            root=self.project/"outputs/training/molar6_wide_fdg_cache_v2"/f"{digest}_{gi:03d}"
            if (root/"repaired_source.npz").exists():root=root.with_name(root.name+"_original")
            e=torch.load(root/"complete.pt",map_location="cpu",weights_only=True)["base"]
            assert e["group_index"]==gi and e["split"]=="train" and e["mode"]=="full"
            extra[e["fdi"]].append(e)
        rng=np.random.default_rng(2027)
        for fdi,entries in sorted(extra.items()):
            bank.extend(entries[int(i)] for i in rng.choice(len(entries),5,replace=False))
        assert len(bank)==40 and len(hold)==20
        assert len({e["group_index"] for e in bank+hold})==60
        self.report["selection"]={"train":[[e["fdi"],e["group_index"]] for e in bank],"holdout":[[e["fdi"],e["group_index"]] for e in hold]}
        return bank,hold

    @staticmethod
    def tversky(logits,target):
        p=logits.sigmoid()
        tp=(p*target).sum()
        fp=(p*(1-target)).sum()
        fn=((1-p)*target).sum()
        return 1-(tp+1)/(tp+.7*fp+.3*fn+1)

    def loss(self,model,generator):
        if self.loss_mode=="control":return super().loss(model,generator)
        cache=model.encode(self.condition)
        coords=self.query(model,cache,generator)
        chunks=[model.predict_at_coords(cache,p[None]) for p in coords.split(8192)]
        out={k:torch.cat([p[k][0] for p in chunks]) for k in chunks[0]}
        n=len(self.gt)
        coarse=cache["coarse_logits"].float();target=self.batch["coarse_target"].float()
        cl=CrownFDGLoss._safe_bce(coarse,target,20.)+CrownFDGLoss._dice(coarse,target)
        fine=out["fine_logits"].float()
        ft=torch.zeros_like(fine);ft[:n]=1
        fl=.5*(F.softplus(-fine[:n]).mean()+F.softplus(fine[n:]).mean())+.5*self.tversky(fine,ft)
        flags=out["intersected_logits"].float()
        truth=self.flags.float()
        # Explicitly balance missed and spurious intersections on occupied cells.
        # Stronger background supervision prevents isolated spurious faces.
        pos=(F.softplus(-flags[:n])*truth).sum()/truth.sum().clamp_min(1)
        neg=(F.softplus(flags[:n])*(1-truth)).sum()/(1-truth).sum().clamp_min(1)
        il=.5*pos+.75*neg+.5*self.tversky(flags[:n],truth)+.4*F.softplus(flags[n:]).mean()
        offsets=out["dual_offsets"][:n].float()
        ol=F.smooth_l1_loss(offsets,self.offsets.float(),beta=.1)
        edge,normal,_,_=self.geometry_terms(offsets)
        size=F.smooth_l1_loss(cache["predicted_size"].float(),self.batch["size"].float(),beta=.2)
        loss=cl+fl+il+ol+.1*normal+.1*edge+.4*size
        return loss,{"coarse":cl,"fine":fl,"intersection":il,"flag_positive":pos,"flag_negative":neg,
                     "offset":ol,"normal":normal,"edge":edge,"size":size}

    def checkpoint_precision(self,model,opt,epoch,name):
        root=self.output/self.mode;root.mkdir(exist_ok=True)
        path=root/(name+".pt");tmp=path.with_suffix(".tmp")
        torch.save({"model":model.state_dict(),"optimizer":opt.state_dict(),"source_step":1820000,
                    "source_canonical_epoch":10,"pilot_epoch":epoch,"frame_mode":"canonical_frame",
                    "loss_mode":self.loss_mode,"views_enabled":False,"stage":1,"stage2_authorized":False},tmp)
        tmp.replace(path)

    def run(self):
        torch.backends.cudnn.benchmark=False
        bank,hold=self.select()
        self.report.update(experiment="canonical_precision_paired",train_groups=40,holdout_groups=20,epochs=10,
                           steps_per_arm=400,stage2_authorized=False,frames={},arms_results={},
                           head_lr=1e-4,backbone_lr=1e-5,views_enabled=False)
        manifest=json.loads((self.project/"outputs/regression/runs"/AUG_RUN/"molar6/augmented_manifest.json").read_text())
        mapping={r["path"]:r for r in manifest if r["mode"]=="full"}
        cases={}
        with Reader(str(SOURCE)) as reader:
            for e in bank+hold:
                row=mapping[e["original_path"]]
                _,new,transform=self.prepare_pair(e,reader[int(row["source_index"])],row)
                cases[e["group_index"]]=new
                self.report["frames"][str(e["group_index"])]=transform
        self.cases={"control":cases,"precision":cases}
        self.save()
        self.emit({"event":"precision_cases_prepared","train":40,"holdout":20})
        path=self.project/"outputs/regression/runs/47095072957-1/canonical_fdg_pilot/canonical_frame/pilot_best.pt"
        state=torch.load(path,map_location="cpu",weights_only=True)
        assert state["source_step"]==1820000 and state["pilot_epoch"]==10 and state["frame_mode"]=="canonical_frame"
        weights=state["model"];del state
        self.report["initial_checkpoint"]=str(path)
        sample=cases[bank[0]["group_index"]]["sample"]
        for mode in ("precision","control"):
            self.mode=self.loss_mode=mode
            torch.manual_seed(1024);torch.cuda.manual_seed_all(1024)
            base=create_light_fdg_model(image_dim=sample["view_features"].shape[-1],margin_points=sample["margin_line"].shape[0],config=self.mc)
            model=WideFDGModel(base.condition_encoder,self.mc).cuda()
            model.load_state_dict(weights,strict=True);del base
            heads=[];slow=[]
            for name,p in model.named_parameters():
                (heads if name.startswith(("coarse_head.","local_head.","class_capacity.","offset_fourier.","offset_capacity.")) else slow).append(p)
            opt=torch.optim.AdamW([{"params":slow,"lr":1e-5},{"params":heads,"lr":1e-4}],weight_decay=.01,betas=(.9,.95))
            gen=torch.Generator(device="cuda")
            baseline=self.evaluate(model,hold,0,export=True)
            result={"baseline":baseline,"epochs":[]}
            self.report["arms_results"][mode]=result
            self.emit({"event":"precision_baseline","arm":mode,"holdout":{k:v for k,v in baseline.items() if k!="rows"}})
            best=None
            for epoch in range(1,11):
                model.train()
                torch.manual_seed(1024+epoch);torch.cuda.manual_seed_all(1024+epoch)
                gen.manual_seed(155024+epoch)
                losses=defaultdict(float)
                for i in np.random.default_rng(1024+epoch).permutation(len(bank)):
                    e=bank[int(i)]
                    self.activate(cases[e["group_index"]])
                    opt.zero_grad(set_to_none=True)
                    loss,terms=self.loss(model,gen)
                    if not bool(torch.isfinite(loss)):raise FloatingPointError("nonfinite loss")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                    opt.step()
                    for k,v in {"total":loss,**terms}.items():losses[k]+=float(v.detach())/len(bank)
                self.checkpoint_precision(model,opt,epoch,"pilot_last")
                self.emit({"event":"precision_train","arm":mode,"epoch":epoch,"loss":dict(losses)})
                if epoch not in (1,3,5,7,10):continue
                val=self.evaluate(model,hold,epoch,export=True)
                # Full-data *research* gate, not final clinical qualification.
                # Preserve shape gains, materially reduce false-positive connections.
                gate=bool(val["decoded"]==20 and val["iou"]>=.18904797 and val["flag_recall"]>=.29241863
                          and val["flag_precision"]>=.43148549 and val["precision"]>=.20618464
                          and val["surface_p95_mm"] is not None and val["surface_p95_mm"]<=1.6
                          and val["nonmanifold"] is not None and val["nonmanifold"]<=2348.65
                          and val["boundary"] is not None and val["boundary"]<=4060.35)
                # Prefer passing candidate; otherwise prioritize nonmanifold reduction
                # only among geometrically useful fully decoded cases.
                usable=bool(val["decoded"]==20 and val["surface_p95_mm"] is not None and val["surface_p95_mm"]<=1.6 and val["iou"]>=.18904797)
                key=(gate,usable,val["decoded"],-(val["nonmanifold"] if val["nonmanifold"] is not None else 1e9),val["iou"])
                if best is None or key>best:
                    best=key
                    result.update(best_epoch=epoch,best_holdout=val,gate_pass=gate)
                    self.checkpoint_precision(model,opt,epoch,"pilot_best")
                result["epochs"].append({"epoch":epoch,"holdout":val,"gate_pass":gate})
                self.emit({"event":"precision_epoch","arm":mode,"epoch":epoch,"holdout":{k:v for k,v in val.items() if k!="rows"},"gate_pass":gate,"best_epoch":result["best_epoch"]})
                self.save()
            del model,opt
            torch.cuda.empty_cache()
        summary={mode:{"best_epoch":r["best_epoch"],"gate_pass":r["gate_pass"],"best_holdout":{k:v for k,v in r["best_holdout"].items() if k!="rows"}} for mode,r in self.report["arms_results"].items()}
        self.report.update(complete=True,summary=summary,stage2_authorized=False)
        self.emit({"event":"precision_complete","directory":str(self.output),"summary":summary,"stage2_authorized":False})

def main():
    exp=PrecisionPilot(Path(os.environ["TF_PROJECT"]),Path(os.environ["TF_DB"]),Path(os.environ["TF_RESULTS"])/"canonical_precision_pilot")
    try:exp.run()
    finally:exp.save()

if __name__=="__main__":main()
