"""Paired canonical-frame fine-tuning, initialized from Last500.

Two arms have identical training groups, corrected points/labels, loss, optimizer,
and disabled image features. Only the scan-derived 3D coordinate frame differs.
No template or geometric deformation is used to generate the AI result.
"""
import json
import os
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sindre.lmdb import Reader
from tests.audit_ai_conditions import get_geometry,corrected_inputs
from tests.molar6_fdg_data import load_molar6_case
from tests.canonical_data_paths import get_manifest_path, get_source_index_map, resolve_db_index
from tests.finetune_fdg_pilot import Pilot
from tests.run_wide_fdg_500 import WideFDGModel,create_light_fdg_model
from tests.compare_wide_fdg_checkpoints import read_checkpoint,write_mesh,write_ply

class CanonicalPilot(Pilot):
    def prepare_pair(self,e,raw,row):
        original=e if "sample" in e else load_molar6_case(self,e,evaluation=True)
        self.activate(original)
        audit,geom=get_geometry(raw,row)
        frame=geom["frame"]
        if frame is None:raise ValueError("unresolved scan-derived canonical frame")
        if not np.allclose(frame.T@frame,np.eye(3),atol=1e-6) or abs(np.linalg.det(frame)-1)>1e-6:
            raise ValueError("invalid canonical rotation")
        if not np.allclose(geom["margin"],original["sample"]["margin_line"].numpy(),atol=1e-4):
            raise ValueError("cached frame mismatch")
        _,added,detail=corrected_inputs(self.condition,geom,e["fdi"])
        # Both arms get the very same corrected points, labels, and masks.
        # Old DINOv3 tokens are not aligned to the rotated cameras. Disable in both arms.
        sample={k:v.clone() for k,v in original["sample"].items()}
        for k in ("jaw_points","jaw_labels","jaw_present"):
            sample[k]=added[k][0].detach().cpu().clone()
        for k in ("view_features","view_mask","view_scale_mm"):sample[k].zero_()
        old={**original,"sample":sample}
        cs={k:v.clone() for k,v in sample.items()}
        origin=sample["margin_line"].numpy().astype(np.float64).mean(0)
        v=((original["vertices"].astype(np.float64)-origin)@frame).astype(np.float32)
        margin=((sample["margin_line"].numpy().astype(np.float64)-origin)@frame).astype(np.float32)
        jp=sample["jaw_points"].numpy().astype(np.float64)
        jp[:,:3]=(jp[:,:3]-origin)@frame
        jp[:,3:6]=jp[:,3:6]@frame
        cs["jaw_points"]=torch.from_numpy(jp.astype(np.float32))
        cs["margin_line"]=torch.from_numpy(margin)
        # Rigid transform supervision as well as inputs; no stale voxel labels.
        f=original["faces"]
        fdg=self.converter.get_fdg(v,f,margin,cut_closed=False)
        coords=torch.as_tensor(fdg["coords"],dtype=torch.long)
        parent=coords//(self.mc.resolution//self.mc.coarse_resolution)
        coarse=torch.zeros((self.mc.coarse_resolution,)*3)
        coarse[parent[:,0],parent[:,1],parent[:,2]]=1
        cs.update(fdg_coords=coords,fdg_offsets=torch.as_tensor(fdg["dual_offsets"],dtype=torch.float32),
                  fdg_intersected=torch.as_tensor(fdg["intersected"],dtype=torch.float32),
                  fdg_center_mm=torch.as_tensor(fdg["center_mm"],dtype=torch.float32),
                  fdg_scale_mm=torch.tensor(fdg["scale_mm"],dtype=torch.float32),coarse_target=coarse,
                  size=torch.tensor([np.ptp(v[:,0]),np.ptp(v[:,1]),v[:,2].max()-margin[:,2].mean()],dtype=torch.float32))
        assert not bool(cs["size_known"]) and bool((cs["size"]>0).all())
        recovered=v.astype(np.float64)@frame.T+origin
        roundtrip=float(np.max(np.linalg.norm(recovered-original["vertices"],axis=1)))
        assert roundtrip<1e-4
        new={**original,"sample":cs,"vertices":v,"faces":f}
        new.pop("geometry",None)
        self.prepare_case(new)
        # Reference oracle is diagnostic, not a model input.
        with torch.no_grad():
            dv,df=self.converter.get_mesh(fdg)
            oracle=self.converter.get_roundtrip_geometry(v,f,margin,dv,df)
        if oracle["surface_p95_mm"]>.15:raise ValueError("canonical FDG geometry oracle regression")
        self.emit({"event":"canonical_prepared","split":e["split"],"fdi":e["fdi"],"group_index":e["group_index"],
                   "roundtrip_mm":roundtrip,"old_cells":len(sample["fdg_coords"]),"canonical_cells":len(coords),
                   "oracle_p95_mm":oracle["surface_p95_mm"],"canonical_crown_z_cos":audit["canonical_crown_z_cos"],**detail})
        # The design crown center is a training-only direction label. Never use it to construct an inference frame.
        crown_axis=original["vertices"].astype(np.float64).mean(0)-origin
        crown_axis/=max(float(np.linalg.norm(crown_axis)),1e-8)
        return old,new,{"frame":frame.tolist(),"origin":origin.tolist(),"training_only_crown_axis":crown_axis.tolist(),"scan_axis_cosine_to_crown":float(crown_axis@frame[:,2])}

    @torch.no_grad()
    def evaluate(self,model,entries,epoch,export=False):
        model.eval()
        rows=[]
        for e in entries:
            case=self.cases[self.mode][e["group_index"]]
            torch.manual_seed(2048)
            torch.cuda.manual_seed_all(2048)
            self.activate(case)
            cache=model.encode(self.condition)
            parts=[model.predict_at_coords(cache,p[None]) for p in self.gt.split(8192)]
            flags=torch.cat([p["intersected_logits"][0] for p in parts])>0
            fine=torch.cat([p["fine_logits"][0] for p in parts])>0
            truth=self.flags.bool()
            tp=int((flags&truth).sum())
            row={"fdi":e["fdi"],"group_index":e["group_index"],"flag_recall":tp/max(int(truth.sum()),1),
                 "flag_precision":tp/max(int(flags.sum()),1),"fine_recall":float(fine.float().mean())}
            torch.manual_seed(2048)
            torch.cuda.manual_seed_all(2048)
            try:
                pred=model.predict(self.condition)[0]
            except RuntimeError as exc:
                # Preserve production limits. A capacity failure is a failed case,
                # not a reason to abort the entire paired learning experiment.
                message=str(exc)
                if isinstance(exc,torch.cuda.OutOfMemoryError) or not any(k in message for k in ("超过 max_output_cells=","超过 max_coarse_cells=")):
                    raise
                row.update(iou=0.,precision=0.,recall=0.,decoded=False,capacity_exceeded=True,error=message)
                rows.append(row)
                self.emit({"event":"canonical_capacity_failure","arm":self.mode,"epoch":epoch,"split":e["split"],**row})
                continue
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
                            d=self.output/self.mode/"meshes"/f"{e['split']}_{e['fdi']}_{e['group_index']:03d}"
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
        result={"cases":len(rows),"decoded":sum(r["decoded"] for r in rows),"topology_pass":sum(bool(r.get("topology_pass")) for r in rows),"capacity_failures":sum(bool(r.get("capacity_exceeded")) for r in rows),"rows":rows}
        for k in ("iou","precision","recall","flag_recall","flag_precision","fine_recall","surface_p95_mm","largest_component","components","nonmanifold","boundary"):
            vals=[r[k] for r in rows if k in r]
            result[k]=float(np.mean(vals)) if vals else None
        return result


    def save_checkpoint(self,model,opt,epoch,name):
        root=self.output/self.mode;root.mkdir(exist_ok=True)
        path=root/(name+".pt");tmp=path.with_suffix(".tmp")
        torch.save({"model":model.state_dict(),"optimizer":opt.state_dict(),"source_step":1820000,
                    "pilot_epoch":epoch,"frame_mode":self.mode,"views_enabled":False,
                    "stage":1,"stage2_authorized":False},tmp)
        tmp.replace(path)

    def run(self):
        torch.backends.cudnn.benchmark=False
        bank,hold=self.get_bank()
        self.report.update(experiment="paired_canonical_last500",epochs=30,train_groups=20,holdout_groups=20,
                           steps_per_arm=600,arms=["old_frame","canonical_frame"],views_enabled=False,
                           head_lr=3e-4,backbone_lr=3e-5,stage2_authorized=False,frames={},arms_results={},capacity_policy="preserve_limits_count_failed_cases")
        manifest=json.loads(get_manifest_path(self.project).read_text())
        mapping={r["path"]:r for r in manifest if r["mode"]=="full"}
        self.cases={"old_frame":{},"canonical_frame":{}}
        source_map=get_source_index_map(self.source)
        with Reader(str(self.source)) as reader:
            for e in bank+hold:
                row=mapping[e["original_path"]]
                old,new,transform=self.prepare_pair(e,reader[resolve_db_index(row["source_index"],source_map)],row)
                k=e["group_index"]
                self.cases["old_frame"][k]=old;self.cases["canonical_frame"][k]=new
                self.report["frames"][str(k)]=transform
        self.save()
        self.emit({"event":"canonical_pair_prepared","train":len(bank),"holdout":len(hold)})
        path=self.project/"outputs/training/molar6-wide-fdg-aug500-46544530418/resume.pt"
        step,weights=read_checkpoint(path)
        assert step==1820000
        sample=self.cases["old_frame"][bank[0]["group_index"]]["sample"]
        for mode in ("canonical_frame","old_frame"):
            self.mode=mode
            torch.manual_seed(1024);torch.cuda.manual_seed_all(1024)
            base=create_light_fdg_model(image_dim=sample["view_features"].shape[-1],
                  margin_points=sample["margin_line"].shape[0],config=self.mc)
            model=WideFDGModel(base.condition_encoder,self.mc).cuda()
            model.load_state_dict(weights,strict=True);del base
            heads=[];slow=[]
            for name,p in model.named_parameters():
                (heads if name.startswith(("coarse_head.","local_head.","class_capacity.","offset_fourier.","offset_capacity.")) else slow).append(p)
            opt=torch.optim.AdamW([{"params":slow,"lr":3e-5},{"params":heads,"lr":3e-4}],weight_decay=.01,betas=(.9,.95))
            generator=torch.Generator(device="cuda")
            baseline=self.evaluate(model,hold,0,export=True)
            train_base=self.evaluate(model,bank,0,export=True)
            result={"baseline":baseline,"train_baseline":train_base,"epochs":[]}
            self.report["arms_results"][mode]=result
            self.emit({"event":"canonical_pilot_baseline","arm":mode,"holdout":{k:v for k,v in baseline.items() if k!="rows"},"train":{k:v for k,v in train_base.items() if k!="rows"}})
            best=None
            for epoch in range(1,31):
                model.train()
                torch.manual_seed(1024+epoch);torch.cuda.manual_seed_all(1024+epoch)
                generator.manual_seed(155024+epoch)
                losses=defaultdict(float)
                for i in np.random.default_rng(1024+epoch).permutation(len(bank)):
                    e=bank[int(i)]
                    self.activate(self.cases[mode][e["group_index"]])
                    opt.zero_grad(set_to_none=True)
                    loss,terms=self.loss(model,generator)
                    if not bool(torch.isfinite(loss)):raise FloatingPointError("nonfinite pilot loss")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                    opt.step()
                    for k,v in {"total":loss,**terms}.items():losses[k]+=float(v.detach())/len(bank)
                self.emit({"event":"canonical_pilot_train","arm":mode,"epoch":epoch,"loss":dict(losses)})
                self.save_checkpoint(model,opt,epoch,"pilot_last")
                if epoch not in (1,5,10,15,20,25,30):continue
                val=self.evaluate(model,hold,epoch,export=True)
                tr=self.evaluate(model,bank,epoch,export=True)
                # Compare to the original cached full-input baseline, not merely the
                # potentially weaker rotated/masked epoch-0 baseline.
                gate=bool(val["decoded"]==20 and tr["decoded"]==20 and val["iou"]>=.18904797 and val["flag_recall"]>=.29241863
                          and val["flag_precision"]>=.43148549 and val["precision"]>=.20618464
                          and val["surface_p95_mm"] is not None and val["surface_p95_mm"]<=2.63064618*.85
                          and val["nonmanifold"]<=2348.65 and val["boundary"]<=4060.35)
                key=(gate,val["decoded"],val["iou"],-(val["surface_p95_mm"] or 1e9),val["flag_recall"])
                if best is None or key>best:
                    best=key;result["best_epoch"]=epoch;result["best_holdout"]=val;result["gate_pass"]=gate
                    self.save_checkpoint(model,opt,epoch,"pilot_best")
                result["epochs"].append({"epoch":epoch,"holdout":val,"train":tr,"gate_pass":gate})
                self.emit({"event":"canonical_pilot_epoch","arm":mode,"epoch":epoch,
                           "holdout":{k:v for k,v in val.items() if k!="rows"},"train":{k:v for k,v in tr.items() if k!="rows"},
                           "gate_pass":gate,"best_epoch":result["best_epoch"]})
                self.save()
            del opt,model
            torch.cuda.empty_cache()
        summary={mode:{"best_epoch":r["best_epoch"],"gate_pass":r["gate_pass"],
                        "best_holdout":{k:v for k,v in r["best_holdout"].items() if k!="rows"}} for mode,r in self.report["arms_results"].items()}
        self.report.update(complete=True,summary=summary,stage2_authorized=False)
        self.emit({"event":"canonical_pilot_complete","directory":str(self.output),"summary":summary,"stage2_authorized":False})

def main():
    exp=CanonicalPilot(Path(os.environ["TF_PROJECT"]),Path(os.environ["TF_DB"]),Path(os.environ["TF_RESULTS"])/"canonical_fdg_pilot")
    try:exp.run()
    finally:exp.save()

if __name__=="__main__":main()
