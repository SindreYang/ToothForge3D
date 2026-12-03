"""Stage 1 only: supervised pilot fine-tuning from the exact 500-epoch checkpoint.
Stage 2 requires explicit approval and a separate run; never overwrite the source.
"""
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from tests.compare_wide_fdg_checkpoints import read_checkpoint, write_mesh, write_ply
from tests.molar6_fdg_data import AUG_RUN, load_molar6_case
from tests.run_wide_fdg_500 import MultiCaseExperiment, WideFDGModel, create_light_fdg_model

class Pilot(MultiCaseExperiment):
    def __init__(self, project, source, output):
        super().__init__(project,source,output)
        self.report.update(experiment="fdg_last500_pilot", initialization="strict_last_500",
                           epochs=10, train_groups=20, holdout_groups=20,
                           source_epoch=500, initial_step=1820000, steps=200,
                           stage2_authorized=False, head_lr=1e-4, backbone_lr=1e-5,
                           loss_policy="balanced fine BCE+Dice; per-axis capped weighted flag BCE+Dice; retain offset and geometry")
        self.output.mkdir(parents=True,exist_ok=True)

    def get_bank(self):
        manifest=self.project/"outputs/regression/runs"/AUG_RUN/"molar6/augmented_manifest.json"
        groups=defaultdict(list)
        for row in json.loads(manifest.read_text()):
            groups[row["group"]].append(row)
        digest=hashlib.sha256(manifest.read_bytes()).hexdigest()[:16]
        train=defaultdict(list); hold=[]
        for gi,(_,rs) in enumerate(sorted(groups.items())):
            full,=[r for r in rs if r["mode"]=="full"]
            cache=self.project/"outputs/training/molar6_wide_fdg_cache_v2"/f"{digest}_{gi:03d}"
            if (cache/"repaired_source.npz").exists():
                cache=cache.with_name(cache.name+"_original")
            e=torch.load(cache/"complete.pt",map_location="cpu",weights_only=True)["base"]
            assert e["mode"]=="full" and e["original_path"]==full["path"] and e["fdi"]==full["fdi"]
            assert e["split"]==("train" if rs[0]["split"]=="train" else "holdout")
            if e["split"]=="train":train[e["fdi"]].append(e)
            else:hold.append(e)
        assert set(train)=={16,26,36,46} and all(len(x)==50 for x in train.values()) and len(hold)==20
        rng=np.random.default_rng(1024)
        bank=[entries[int(i)] for fdi,entries in sorted(train.items()) for i in rng.choice(len(entries),5,replace=False)]
        assert not ({e["original_path"] for e in bank}&{e["original_path"] for e in hold})
        self.report["selection"]={"train":[[e["fdi"],e["group_index"]] for e in bank],"holdout":[[e["fdi"],e["group_index"]] for e in hold]}
        self.save()
        return bank,hold

    @staticmethod
    def dice(logits,target):
        p=logits.sigmoid()
        return 1-(2*(p*target).sum()+1)/((p+target).sum()+1)

    def loss(self,model,generator):
        cache=model.encode(self.condition)
        coords=self.query(model,cache,generator)
        chunks=[model.predict_at_coords(cache,p[None]) for p in coords.split(8192)]
        out={k:torch.cat([p[k][0] for p in chunks]) for k in chunks[0]}
        n=len(self.gt)
        coarse=cache["coarse_logits"].float()
        target=self.batch["coarse_target"].float()
        from tests.run_wide_fdg_500 import CrownFDGLoss
        cl=CrownFDGLoss._safe_bce(coarse,target,20.)+CrownFDGLoss._dice(coarse,target)
        fine=out["fine_logits"].float()
        ft=torch.zeros_like(fine);ft[:n]=1
        fl=.5*(F.softplus(-fine[:n]).mean()+F.softplus(fine[n:]).mean())+.5*self.dice(fine,ft)
        flags=out["intersected_logits"].float()
        truth=self.flags.float()
        positive=truth.sum(0)
        weight=((len(truth)-positive)/positive.clamp_min(1)).clamp(1,6)
        il=F.binary_cross_entropy_with_logits(flags[:n],truth,pos_weight=weight)+.5*self.dice(flags[:n],truth)+.1*F.softplus(flags[n:]).mean()
        offsets=out["dual_offsets"][:n].float()
        ol=F.smooth_l1_loss(offsets,self.offsets.float(),beta=.1)
        edge,normal,_,_=self.geometry_terms(offsets)
        size=F.smooth_l1_loss(cache["predicted_size"].float(),self.batch["size"].float(),beta=.2)
        loss=cl+fl+il+ol+.1*normal+.1*edge+.4*size
        return loss,{"coarse":cl,"fine":fl,"intersection":il,"offset":ol,"normal":normal,"edge":edge,"size":size}

    @torch.no_grad()
    def evaluate(self,model,entries,epoch,export=False):
        model.eval()
        rows=[]
        for e in entries:
            case=load_molar6_case(self,e,evaluation=True)
            self.activate(case)
            cache=model.encode(self.condition)
            parts=[model.predict_at_coords(cache,p[None]) for p in self.gt.split(8192)]
            flags=torch.cat([p["intersected_logits"][0] for p in parts])>0
            fine=torch.cat([p["fine_logits"][0] for p in parts])>0
            truth=self.flags.bool()
            tp=int((flags&truth).sum())
            row={"fdi":e["fdi"],"group_index":e["group_index"],"flag_recall":tp/max(int(truth.sum()),1),
                 "flag_precision":tp/max(int(flags.sum()),1),"fine_recall":float(fine.float().mean())}
            pred=model.predict(self.condition)[0]
            count=len(pred["coords"])
            hits=int((self.lookup[self.ids(pred["coords"])]>=0).sum()) if count else 0
            row.update(iou=hits/max(len(self.gt)+count-hits,1),precision=hits/max(count,1),recall=hits/len(self.gt),decoded=False)
            if pred["valid"]:
                center,scale=self.converter.get_condition_frame(self.sample["margin_line"].numpy())
                try:
                    v,f=self.converter.get_mesh({"coords":pred["coords"],"center_mm":center,"scale_mm":scale,"resolution":self.mc.resolution},dual_offsets=pred["dual_offsets"],intersected_logits=pred["intersected_logits"])
                    if len(f):
                        vn,fn=v.cpu().numpy(),f.cpu().numpy()
                        edges,counts=np.unique(np.sort(np.concatenate((fn[:,[0,1]],fn[:,[1,2]],fn[:,[2,0]])),axis=1),axis=0,return_counts=True)
                        graph=coo_matrix((np.ones(len(edges)),(edges[:,0],edges[:,1])),shape=(len(vn),len(vn))).tocsr()
                        n,labels=connected_components(graph,directed=False)
                        row.update(components=int(n),largest_component=float(np.bincount(labels).max()/len(vn)),nonmanifold=int((counts>2).sum()),boundary=int((counts==1).sum()))
                        row.update(self.converter.get_roundtrip_geometry(self.ref_v,self.ref_f,self.sample["margin_line"].numpy(),v,f))
                        row["decoded"]=True
                        if export:
                            d=self.output/"meshes"/f"{e['split']}_{e['fdi']}_{e['group_index']:03d}"
                            d.mkdir(parents=True,exist_ok=True)
                            write_mesh(d,f"epoch_{epoch:02d}",vn,fn)
                            if not (d/"reference.ply").exists():
                                write_mesh(d,"reference",self.ref_v,self.ref_f)
                                write_ply(d/"input_points.ply",self.sample["jaw_points"].numpy())
                                write_ply(d/"input_margin.ply",self.sample["margin_line"].numpy())
                except (RuntimeError,ValueError) as exc:
                    if isinstance(exc,torch.cuda.OutOfMemoryError):raise
                    row["error"]=str(exc)
            rows.append(row)
        result={"cases":len(rows),"decoded":sum(r["decoded"] for r in rows),"topology_pass":sum(bool(r.get("topology_pass")) for r in rows),"rows":rows}
        for k in ("iou","precision","recall","flag_recall","flag_precision","fine_recall","surface_p95_mm","largest_component","components","nonmanifold","boundary"):
            vals=[r[k] for r in rows if k in r]
            result[k]=float(np.mean(vals)) if vals else None
        return result

    def checkpoint(self,model,opt,epoch,name):
        path=self.output/(name+".pt")
        tmp=path.with_suffix(".tmp")
        torch.save({"model":model.state_dict(),"optimizer":opt.state_dict(),"source_step":1820000,"pilot_epoch":epoch,"pilot_steps":epoch*20,"stage":1},tmp)
        tmp.replace(path)

    def run(self):
        torch.manual_seed(1024)
        torch.cuda.manual_seed_all(1024)
        torch.backends.cudnn.benchmark=False
        bank,hold=self.get_bank()
        path=self.project/"outputs/training/molar6-wide-fdg-aug500-46544530418/resume.pt"
        step,weights=read_checkpoint(path)
        assert step==1820000
        self.report["initial_checkpoint"]=str(path)
        sample=load_molar6_case(self,bank[0])["sample"]
        base=create_light_fdg_model(image_dim=sample["view_features"].shape[-1],margin_points=sample["margin_line"].shape[0],config=self.mc)
        model=WideFDGModel(base.condition_encoder,self.mc).cuda()
        del base
        model.load_state_dict(weights,strict=True)
        del weights
        head,slow=[],[]
        for name,p in model.named_parameters():
            (head if name.startswith(("coarse_head.","local_head.","class_capacity.")) else slow).append(p)
        # local_head shares outputs; retain geometry losses instead of claiming per-output freezing.
        opt=torch.optim.AdamW([{"params":slow,"lr":1e-5},{"params":head,"lr":1e-4}],weight_decay=.01,betas=(.9,.95))
        generator=torch.Generator(device="cuda")
        baseline=self.evaluate(model,hold,0,export=True)
        train_baseline=self.evaluate(model,bank,0,export=True)
        assert baseline["decoded"]==len(hold) and train_baseline["decoded"]==len(bank)
        self.report["baseline"]=baseline
        self.emit({"event":"pilot_baseline","holdout":{k:v for k,v in baseline.items() if k!="rows"},"train":{k:v for k,v in train_baseline.items() if k!="rows"}})
        best=None; best_epoch=0; passed=False
        for epoch in range(1,self.report["epochs"]+1):
            model.train()
            generator.manual_seed(155024+epoch)
            losses=defaultdict(float)
            for i in np.random.default_rng(1024+epoch).permutation(len(bank)):
                self.activate(load_molar6_case(self,bank[int(i)]))
                opt.zero_grad(set_to_none=True)
                loss,terms=self.loss(model,generator)
                if not bool(torch.isfinite(loss)):raise FloatingPointError("nonfinite loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                for k,v in {"total":loss,**terms}.items():losses[k]+=float(v.detach())/len(bank)
            self.checkpoint(model,opt,epoch,"pilot_last")
            val=self.evaluate(model,hold,epoch,export=True)
            train=self.evaluate(model,bank,epoch,export=True)
            # Relative improvements are proposed research gates, not clinical acceptance.
            gate=bool(val["decoded"]==20 and train["decoded"]==20
                      and val["iou"]>=baseline["iou"]+.05
                      and val["flag_recall"]>=baseline["flag_recall"]+.15
                      and val["flag_precision"]>=baseline["flag_precision"]
                      and val["precision"]>=baseline["precision"]
                      and val["surface_p95_mm"]<=baseline["surface_p95_mm"]*.85
                      and val["boundary"]<=baseline["boundary"]
                      and val["nonmanifold"]<=baseline["nonmanifold"]
                      and train["iou"]>=train_baseline["iou"])
            key=(gate,val["decoded"],val["iou"],val["flag_recall"],-(val["surface_p95_mm"] or 1e9))
            if best is None or key>best:
                best=key;best_epoch=epoch;passed=gate
                self.checkpoint(model,opt,epoch,"pilot_best")
            self.emit({"event":"pilot_epoch","epoch":epoch,"epochs":self.report["epochs"],"loss":dict(losses),"gate_pass":gate,
                       "holdout":{k:v for k,v in val.items() if k!="rows"},"train":{k:v for k,v in train.items() if k!="rows"},"best_epoch":best_epoch})
            self.report.setdefault("evaluations",[]).append({"epoch":epoch,"holdout":val,"train":train,"gate":gate})
            self.save()
        self.report.update(complete=True,best_epoch=best_epoch,gate_pass=passed,stage2_authorized=False)
        self.emit({"event":"pilot_complete","directory":str(self.output),"best_epoch":best_epoch,"gate_pass":passed,"stage2_authorized":False})

def main():
    exp=Pilot(Path(os.environ["TF_PROJECT"]),Path(os.environ["TF_DB"]),Path(os.environ["TF_RESULTS"])/"fdg_finetune_pilot")
    try:exp.run()
    finally:exp.save()

if __name__=="__main__":
    main()
