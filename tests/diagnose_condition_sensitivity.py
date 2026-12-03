"""Condition sensitivity diagnosis. No training, no ground truth in autonomous prediction."""
import json
import os
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from tests.finetune_fdg_pilot import Pilot
from tests.molar6_fdg_data import load_molar6_case
from tests.run_wide_fdg_500 import WideFDGModel, create_light_fdg_model
from tests.compare_wide_fdg_checkpoints import read_checkpoint, write_mesh, write_ply

class Sensitivity(Pilot):
    def run(self):
        torch.manual_seed(1024)
        torch.cuda.manual_seed_all(1024)
        bank,hold=self.get_bank()
        # All 20 validation cases, plus 4 seen controls, one per FDI.
        controls=[next(e for e in bank if e["fdi"]==f) for f in (16,26,36,46)]
        groups={"holdout":hold,"train_control":controls}
        sample=load_molar6_case(self,bank[0])["sample"]
        base=create_light_fdg_model(image_dim=sample["view_features"].shape[-1],
            margin_points=sample["margin_line"].shape[0],config=self.mc)
        model=WideFDGModel(base.condition_encoder,self.mc).cuda().eval()
        del base
        pilot=self.project/"outputs/regression/runs/47045921024-1/fdg_finetune_pilot"
        prior=json.loads((pilot/"single_case.json").read_text())
        assert prior["complete"] and not prior["stage2_authorized"]
        checkpoints={"last500":self.project/"outputs/training/molar6-wide-fdg-aug500-46544530418/resume.pt",
                     "pilot_best":pilot/"pilot_best.pt","pilot_last":pilot/"pilot_last.pt"}
        self.report.update(experiment="fdg_condition_sensitivity",stage2_authorized=False,cases=[],checkpoints={})
        for name,path in checkpoints.items():
            if name=="last500":
                step,weights=read_checkpoint(path)
                assert step==1820000
                epoch=0
            else:
                state=torch.load(path,map_location="cpu",weights_only=True)
                assert state["source_step"]==1820000 and state["stage"]==1
                epoch=state["pilot_epoch"]
                assert epoch==(prior["best_epoch"] if name=="pilot_best" else 10)
                weights=state["model"]
                del state
            model.load_state_dict(weights,strict=True)
            del weights
            model.eval()
            self.report["checkpoints"][name]={"path":str(path),"pilot_epoch":epoch}
            with torch.no_grad():
                for split,entries in groups.items():
                    for e in entries:
                        case=load_molar6_case(self,e,evaluation=True)
                        self.activate(case)
                        cond={k:v.clone() for k,v in self.condition.items()}
                        gt=self.gt.clone()
                        lookup=self.lookup
                        truth=self.flags.bool()
                        center,scale=self.converter.get_condition_frame(cond["margin_line"][0].cpu().numpy())
                        donor=next(x for x in hold if x["fdi"]==e["fdi"] and x["group_index"]!=e["group_index"])
                        donor_sample=load_molar6_case(self,donor)["sample"]
                        donor_margin=donor_sample["margin_line"].cuda()[None]
                        donor_center,donor_scale=self.converter.get_condition_frame(donor_margin[0].cpu().numpy())
                        cases={}
                        cases["F1_full"]=cond
                        for label in ("F1_repeat","F2_swap_jaw","F3_no_jaw","F4_no_view","F5_swap_margin","F5b_fixed_frame_margin","F6_swap_fdi","F7_swap_view","F8_line_only","F9_rotate_margin_index"):
                            c={k:v.clone() for k,v in cond.items()}
                            if label=="F2_swap_jaw":
                                for k in ("jaw_points","jaw_labels","jaw_present"):
                                    c[k]=donor_sample[k].cuda()[None]
                            if label in ("F3_no_jaw","F8_line_only"):
                                for k in ("jaw_points","jaw_labels","jaw_present"):
                                    c[k].zero_()
                            if label in ("F4_no_view","F8_line_only"):
                                for k in ("view_features","view_mask","view_scale_mm"):
                                    c[k].zero_()
                            if label=="F7_swap_view":
                                for k in ("view_features","view_mask","view_scale_mm"):
                                    c[k]=donor_sample[k].cuda()[None]
                            if label=="F5_swap_margin":
                                c["margin_line"]=donor_margin
                            if label=="F5b_fixed_frame_margin":
                                # Preserve FDG center and scale using its actual frame convention.
                                dc=torch.as_tensor(donor_center,device="cuda")
                                cc=torch.as_tensor(center,device="cuda")
                                c["margin_line"]=(donor_margin-dc)*float(scale/donor_scale)+cc
                            if label=="F9_rotate_margin_index":
                                c["margin_line"]=c["margin_line"].roll(32,dims=1)
                            if label=="F6_swap_fdi":
                                pos=c["target_position"]
                                c["target_position"]=torch.where(pos>8,pos-8,pos+8)
                            cases[label]=c
                        d=self.output/"meshes"/name/split/f"{e['fdi']}_{e['group_index']:03d}"
                        d.mkdir(parents=True,exist_ok=True)
                        write_mesh(d,"reference",case["vertices"],case["faces"])
                        base_result=None
                        rows={}
                        for label,c in cases.items():
                            # Reproducible encoder sampling for paired perturbation comparisons.
                            torch.manual_seed(2048)
                            torch.cuda.manual_seed_all(2048)
                            cache=model.encode(c)
                            parts=[model.predict_at_coords(cache,q[None]) for q in gt.split(8192)]
                            fine=torch.cat([p["fine_logits"][0] for p in parts]).float()
                            flags=torch.cat([p["intersected_logits"][0] for p in parts]).float()
                            coords=model.generate_coords(cache)[0]
                            n=len(coords)
                            ids=self.ids(coords)
                            cf,cs=self.converter.get_condition_frame(c["margin_line"][0].cpu().numpy())
                            frame_same=bool(np.max(np.abs(np.asarray(cf)-np.asarray(center)))<1e-5 and abs(cs-scale)<1e-5)
                            row={"pred_cells":n,"center_shift_mm":float(np.linalg.norm(np.asarray(cf)-np.asarray(center))),
                                 "scale_delta_mm":float(cs-scale),"same_frame":frame_same,
                                 "jaw_present":bool(c["jaw_present"][0]),"view_mask":c["view_mask"][0].cpu().tolist()}
                            predmask=torch.zeros_like(lookup,dtype=torch.bool)
                            predmask[ids]=True
                            if frame_same:
                                hits=int((lookup[ids]>=0).sum())
                                tp=int(((flags>0)&truth).sum())
                                row.update(iou=hits/max(n+len(gt)-hits,1),recall=hits/len(gt),precision=hits/max(n,1),
                                    flag_recall=tp/max(int(truth.sum()),1),flag_precision=tp/max(int((flags>0).sum()),1),
                                    fine_recall=float((fine>0).float().mean()))
                            if base_result is None:
                                base_result={"global":cache["global"].clone(),"size":cache["size"].clone(),
                                             "coarse":cache["coarse_logits"].clone(),"fine":fine.clone(),"flags":flags.clone(),"mask":predmask.clone()}
                            bg=base_result["global"]; g=cache["global"]
                            row.update(global_relative_l2=float((g-bg).norm()/bg.norm().clamp_min(1e-8)),
                                global_cosine=float(torch.nn.functional.cosine_similarity(g,bg).mean()),
                                size_delta_mm=float((cache["size"]-base_result["size"]).abs().mean()),
                                coarse_probability_delta=float((cache["coarse_logits"].sigmoid()-base_result["coarse"].sigmoid()).abs().mean()),
                                fixed_index_fine_probability_delta=float((fine.sigmoid()-base_result["fine"].sigmoid()).abs().mean()),
                                fixed_index_flag_probability_delta=float((flags.sigmoid()-base_result["flags"].sigmoid()).abs().mean()),
                                fixed_grid_prediction_jaccard=int((predmask&base_result["mask"]).sum())/max(int((predmask|base_result["mask"]).sum()),1))
                            # Export raw meshes only for 4 held-out examples per checkpoint, all metrics for all cases.
                            if n and label!="F1_repeat" and e["group_index"]==next(x for x in hold if x["fdi"]==e["fdi"])["group_index"]:
                                pp=[model.predict_at_coords(cache,q[None]) for q in coords.split(8192)]
                                offsets=torch.cat([p["dual_offsets"][0] for p in pp])
                                logits=torch.cat([p["intersected_logits"][0] for p in pp])
                                try:
                                    v,f=self.converter.get_mesh({"coords":coords,"center_mm":cf,"scale_mm":cs,"resolution":self.mc.resolution},dual_offsets=offsets,intersected_logits=logits)
                                    if len(f):write_mesh(d,label,v.cpu().numpy(),f.cpu().numpy())
                                    write_ply(d/(label+"_margin.ply"),c["margin_line"][0].cpu().numpy())
                                    write_ply(d/(label+"_jaw.ply"),c["jaw_points"][0].cpu().numpy())
                                except (ValueError,RuntimeError) as exc:
                                    if isinstance(exc,torch.cuda.OutOfMemoryError):raise
                                    row["export_error"]=str(exc)
                            rows[label]=row
                        record={"checkpoint":name,"split":split,"fdi":e["fdi"],"group_index":e["group_index"],"donor_group":donor["group_index"],"modes":rows}
                        self.report["cases"].append(record)
                        self.save()
                        print(json.dumps({"event":"condition_case",**record},ensure_ascii=False),flush=True)
        summary={}
        for name in checkpoints:
            summary[name]={}
            for split in groups:
                cases=[r for r in self.report["cases"] if r["checkpoint"]==name and r["split"]==split]
                modes={}
                for label in cases[0]["modes"]:
                    rows=[r["modes"][label] for r in cases]
                    item={"cases":len(rows),"same_frame_cases":sum(r["same_frame"] for r in rows)}
                    for k in ("global_relative_l2","global_cosine","size_delta_mm","coarse_probability_delta","fixed_index_fine_probability_delta","fixed_index_flag_probability_delta","fixed_grid_prediction_jaccard","center_shift_mm","scale_delta_mm","iou","recall","precision","flag_recall","flag_precision","fine_recall"):
                        v=[r[k] for r in rows if k in r]
                        if v:item[k]=float(np.mean(v));item[k+"_n"]=len(v)
                    modes[label]=item
                summary[name][split]=modes
        self.report.update(complete=True,summary=summary)
        self.save()
        print(json.dumps({"event":"condition_complete","directory":str(self.output),"summary":summary},ensure_ascii=False),flush=True)

def main():
    exp=Sensitivity(Path(os.environ["TF_PROJECT"]),Path(os.environ["TF_DB"]),Path(os.environ["TF_RESULTS"])/"condition_sensitivity")
    try:exp.run()
    finally:exp.save()

if __name__=="__main__":main()
