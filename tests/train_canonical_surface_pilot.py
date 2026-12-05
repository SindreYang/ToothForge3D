"""Paired 10-epoch original-case pilot: same starting weights, only surface loss differs.
Fixed GT FDG connectivity gives gradients to offsets, not discrete occupancy/flags.
Autonomous predictions (no GT topology, no repair) are independently validated.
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
from src.losses import bidirectional_surface_distance
from tests.train_canonical_full_originals import FullOriginals,DiskCases
from tests.prepare_canonical_full import POLICY,FDIS
from tests.molar6_fdg_data import AUG_RUN,save_atomic
from tests.run_wide_fdg_500 import WideFDGModel,create_light_fdg_model,CrownFDGLoss

EPOCHS=10
SURFACE_WEIGHT=1.
HEAD_LR=5e-5
BACKBONE_LR=1e-5

class SurfacePilot(FullOriginals):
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
        surface_terms={}
        if self.arm=="surface":
            center,scale=self.converter.get_condition_frame(self.sample["margin_line"].numpy())
            center=torch.as_tensor(center,device=offsets.device,dtype=torch.float32)
            vertices=((self.gt.float()+offsets)/self.mc.resolution-.5)*scale+center
            rv=torch.as_tensor(self.ref_v,device=offsets.device,dtype=torch.float32)
            rf=torch.as_tensor(self.ref_f,device=offsets.device,dtype=torch.long)
            surface=bidirectional_surface_distance(vertices,self.geom_faces,rv,rf,
                                                  generator=self.surface_gen)
            if not self.gradient_checked:
                grad=torch.autograd.grad(surface["loss"],offsets,retain_graph=True)[0]
                value=float(grad.norm())
                if not bool(torch.isfinite(grad).all()) or value<=0:
                    raise RuntimeError("surface loss gradient check failed")
                self.emit({"event":"surface_gradient_check","offset_gradient_norm":value,
                           "loss_mm":float(surface["loss"].detach()),"samples":2048})
                self.gradient_checked=True
            loss=loss+SURFACE_WEIGHT*surface["loss"]
            surface_terms={"surface_mm":surface["loss"],
                           "pred_to_reference_mm":surface["pred_to_reference_mm"],
                           "reference_to_pred_mm":surface["reference_to_pred_mm"]}
        return loss,{"coarse":cl,"fine":fl,"intersection":il,"flag_positive":pos,"flag_negative":neg,
                     "offset":ol,"normal":normal,"edge":edge,"size":size,**surface_terms}


    def run(self):
        torch.backends.cudnn.benchmark=False
        manifest=self.project/"outputs/regression/runs"/AUG_RUN/"molar6/augmented_manifest.json"
        digest=hashlib.sha256(manifest.read_bytes()).hexdigest()
        root=self.project/"outputs/training/molar6_canonical_original_cache_v1"/digest[:16]
        inv=json.loads((root/"inventory.json").read_text())
        assert inv["complete"] and inv["policy"]==POLICY and inv["manifest_sha256"]==digest
        entries=inv["entries"]
        bank=[e for e in entries if e["split"]=="train"]
        hold=[e for e in entries if e["split"]=="holdout"]
        assert Counter((e["split"],e["fdi"]) for e in entries)==Counter({(s,f):n for s,n in (("train",50),("holdout",5)) for f in FDIS})
        assert len({e["group_index"] for e in entries})==220
        assert not ({e["original_path"] for e in bank}&{e["original_path"] for e in hold})
        cases=DiskCases(entries,POLICY,digest)
        self.cases={"control":cases,"surface":cases}
        sample=cases[bank[0]["group_index"]]["sample"]
        source=self.project/"outputs/training/molar6_canonical_augmented_v1/best.pt"
        initial=torch.load(source,map_location="cpu",weights_only=True)
        assert initial["stage"]==3 and initial["epoch"]==initial["best_epoch"]==0
        assert initial["contract"]["manifest_sha256"]==digest and initial["frame_mode"]=="canonical_frame"
        weights=initial["model"];del initial
        root=self.output/"weights";root.mkdir(exist_ok=True)
        self.report.update(experiment="paired_bidirectional_surface",research_only=True,
                           initial_checkpoint=str(source),epochs=EPOCHS,train_groups=200,holdout_groups=20,
                           weight=SURFACE_WEIGHT,samples=2048,views_enabled=False,
                           topology="fixed_GT_for_surface_loss_only",arms={})
        for arm in ("control","surface"):
            self.arm=self.mode=arm
            self.gradient_checked=False
            torch.manual_seed(1024);torch.cuda.manual_seed_all(1024)
            base=create_light_fdg_model(image_dim=sample["view_features"].shape[-1],margin_points=sample["margin_line"].shape[0],config=self.mc)
            model=WideFDGModel(base.condition_encoder,self.mc).cuda()
            model.load_state_dict(weights,strict=True);del base
            heads=[];slow=[]
            for name,p in model.named_parameters():
                (heads if name.startswith(("coarse_head.","local_head.","class_capacity.","offset_fourier.","offset_capacity.")) else slow).append(p)
            opt=torch.optim.AdamW([{"params":slow,"lr":BACKBONE_LR},{"params":heads,"lr":HEAD_LR}],weight_decay=.01,betas=(.9,.95))
            gen=torch.Generator(device="cuda")
            self.surface_gen=torch.Generator(device="cuda")
            d=root/arm;d.mkdir(exist_ok=True)
            baseline=self.evaluate(model,hold,0,export=True)
            history=[];best=self.score(baseline);best_epoch=0
            self.report["arms"][arm]={"baseline":baseline,"history":history}
            def ck(path,epoch):
                save_atomic({"model":model.state_dict(),"optimizer":opt.state_dict(),"epoch":epoch,
                             "best_epoch":best_epoch,"arm":arm,"source":str(source),"stage":5,
                             "frame_mode":"canonical_frame","views_enabled":False},path)
            ck(d/"best.pt",0);ck(d/"last.pt",0)
            self.emit({"event":"surface_pilot_baseline","arm":arm,"metrics":{k:v for k,v in baseline.items() if k!="rows"}})
            for epoch in range(1,EPOCHS+1):
                started=perf_counter();model.train()
                torch.manual_seed(1024+epoch);torch.cuda.manual_seed_all(1024+epoch)
                gen.manual_seed(155024+epoch);self.surface_gen.manual_seed(850024+epoch)
                torch.cuda.reset_peak_memory_stats()
                losses=defaultdict(float)
                for count,i in enumerate(np.random.default_rng(1024+epoch).permutation(len(bank)),1):
                    self.activate(cases[bank[int(i)]["group_index"]])
                    opt.zero_grad(set_to_none=True)
                    loss,terms=self.loss(model,gen)
                    if not bool(torch.isfinite(loss)):raise FloatingPointError("nonfinite surface pilot loss")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                    opt.step()
                    for k,v in {"total":loss,**terms}.items():losses[k]+=float(v.detach())
                    if count%50==0:
                        self.emit({"event":"surface_pilot_progress","arm":arm,"epoch":epoch,"epochs":EPOCHS,
                                   "step":(epoch-1)*200+count,"steps":EPOCHS*200,
                                   "loss":{k:v/count for k,v in losses.items()},
                                   "peak_allocated_mib":torch.cuda.max_memory_allocated()/2**20})
                loss_mean={k:v/200 for k,v in losses.items()}
                peak=torch.cuda.max_memory_allocated()/2**20
                ck(d/"last.pt",epoch)
                val=self.evaluate(model,hold,epoch,export=True)
                key=self.score(val)
                if key>best:
                    best=key;best_epoch=epoch;ck(d/"best.pt",epoch)
                ck(d/"last.pt",epoch)
                history.append({"epoch":epoch,"metrics":val,"loss":loss_mean,"peak_allocated_mib":peak})
                self.emit({"event":"surface_pilot_validation","arm":arm,"epoch":epoch,"best_epoch":best_epoch,
                           "metrics":{k:v for k,v in val.items() if k!="rows"},"loss":loss_mean,
                           "peak_allocated_mib":peak,"seconds":perf_counter()-started})
            self.report["arms"][arm]["best_epoch"]=best_epoch
            self.save()
            del model,opt
            torch.cuda.empty_cache()
        a=self.report["arms"]["control"]["history"][-1]["metrics"]
        b=self.report["arms"]["surface"]["history"][-1]["metrics"]
        gate=bool(b["decoded"]==20 and a["decoded"]==20 and
                  b["surface_p95_mm"]<=.95*a["surface_p95_mm"] and
                  b["iou"]>=.95*a["iou"] and b["nonmanifold"]<=a["nonmanifold"])
        self.report.update(complete=True,research_gate=gate,extension_authorized=False)
        self.emit({"event":"surface_pilot_complete","directory":str(self.output),"research_gate":gate,
                   "control":{k:v for k,v in a.items() if k!="rows"},
                   "surface":{k:v for k,v in b.items() if k!="rows"}})

def main():
    if os.environ.get("RUNNER_NAME")!="runner-toothforge3d-wsl2-rtx4060":
        raise RuntimeError("surface training requires dedicated training runner")
    exp=SurfacePilot(Path(os.environ["TF_PROJECT"]),Path(os.environ["TF_DB"]),Path(os.environ["TF_RESULTS"])/"canonical_surface_pilot")
    try:exp.run()
    finally:exp.save()

if __name__=="__main__":main()
