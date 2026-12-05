"""Audit original 220 groups and test observable input corrections against Last500.

No training, template generation, checkpoint modification or target geometry in
condition construction. Ground truth is used only for diagnostics.
"""
import os
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from scipy.spatial import cKDTree
from sindre.lmdb import Reader
from sindre.utils3d.sindremesh import SindreMesh
from sindre.utils3d.core.dental.utils import convert_fdi2idx
from process.process import normalize_record
from tests.molar6_fdg_data import load_molar6_case
from tests.canonical_data_paths import get_manifest_path, get_source_index_map, resolve_db_index
from tests.finetune_fdg_pilot import Pilot
from tests.run_wide_fdg_500 import WideFDGModel,create_light_fdg_model
from tests.compare_wide_fdg_checkpoints import read_checkpoint,write_mesh,write_ply

def get_geometry(raw,entry):
    raw=normalize_record(raw)
    mesh=raw["current_mesh"]
    verts=np.asarray(mesh["vertices"],np.float64)
    faces=np.asarray(mesh["faces"],np.int64)
    labels=np.asarray(mesh.get("vertex_labels",np.full(len(verts),-1)),np.int64).reshape(-1)
    table=mesh.get("fdi")
    if table is not None and len(labels) and labels.min()>=0:
        table=np.asarray(table,np.int64).reshape(-1)
        if labels.max()<len(table):labels=table[labels]
    with np.load(entry["path"],allow_pickle=False) as z:
        tr=np.asarray(z["world_to_local"],np.float64)
        shift=np.asarray(z["center"],np.float64)
        margin=np.asarray(z["margin"],np.float64)
        ref=np.asarray(z["vertices"],np.float64)
    points=verts@tr[:3,:3].T+tr[:3,3]-shift
    fdi=entry["fdi"]
    prep=points[labels==2000+fdi]
    center=margin.mean(0)
    _,_,vh=np.linalg.svd(margin-center,full_matrices=False)
    normal=vh[-1]
    direction=np.median(prep-center,axis=0) if len(prep)>=20 else np.zeros(3)
    n=np.linalg.norm(direction)
    if n>.35:
        axis=direction/n
        if normal@axis<0:normal=-normal
    else:axis=None
    near=[points[labels==t] for t in (fdi-1,fdi+1)]
    # Construct a scan-only canonical frame. MD sign uses ordered adjacent FDI.
    x=None
    if all(len(p)>=20 for p in near):
        x=np.median(near[1],axis=0)-np.median(near[0],axis=0)
        x=x-normal*(x@normal)
        norm=np.linalg.norm(x)
        x=x/norm if norm>1 else None
    frame=None
    if axis is not None and x is not None:
        y=np.cross(normal,x);frame=np.column_stack((x,y,normal))
    # Reference is used *only* to audit the observable frame, not to select it.
    d=ref-center
    crown_vector=d.mean(0)
    magnitude=np.linalg.norm(crown_vector)
    ref_axis=crown_vector/max(magnitude,1e-8)
    old_height=float(np.quantile(d[:,2],.99))
    new_height=float(np.quantile(d@normal,.99)) if axis is not None else None
    row={"fdi":fdi,"source_index":entry["source_index"],"split":entry["split"],
         "prep_points":len(prep),"neighbor_counts":[len(p) for p in near],
         "old_crown_z_cos":float(ref_axis[2]),"old_positive_height_mm":old_height,
         "margin_normal_abs_z":float(abs(normal[2])),
         "prep_axis_z":float(axis[2]) if axis is not None else None,
         "canonical_crown_z_cos":float(ref_axis@normal) if frame is not None else None,
         "canonical_height_mm":new_height,"canonical_available":frame is not None,
         "canonical_det":float(np.linalg.det(frame)) if frame is not None else None,
         "prep_margin_nearest_median_mm":float(np.median(cKDTree(prep).query(margin)[0])) if len(prep) else None}
    return row,{"vertices":verts,"faces":faces,"points":points,"labels":labels,"transform":tr,"margin":margin,"frame":frame}

def corrected_inputs(cond,geom,fdi):
    """Use same cached point locations for label recovery; add prep as a separate intervention."""
    points=geom["points"];labels=geom["labels"]
    scan=cond["jaw_points"][0].detach().cpu().numpy()
    c=cond["jaw_points"].device
    valid=np.isin(labels,np.r_[0, np.arange(11,19),np.arange(21,29)] if fdi<30 else np.r_[0,np.arange(31,39),np.arange(41,49)])&(labels!=fdi)
    valid_ids=np.flatnonzero(valid)
    dist,idx=cKDTree(points[valid_ids]).query(scan[:,:3],k=1)
    raw_fdi=labels[valid_ids[idx]]
    new_labels=np.full(len(scan),17,np.int64)
    known=dist<.08
    new_labels[known]=np.asarray(convert_fdi2idx(raw_fdi[known]),np.int64)
    fixed={**cond,"jaw_labels":torch.as_tensor(new_labels,device=c)[None]}
    prep_ids=np.flatnonzero(labels==2000+fdi)
    if len(prep_ids)<20:raise ValueError("missing labelled preparation")
    rng=np.random.default_rng(1024)
    normals=np.asarray(SindreMesh([geom["vertices"].astype(np.float32),geom["faces"].astype(np.int32)]).vertex_normals,np.float64)
    normals=normals@geom["transform"][:3,:3].T
    # Allocate a fixed quarter of point budget to actual preparation. Label it
    # with the target position (existing embedding), not a new untrained class.
    count=len(scan)//4
    ids=rng.choice(prep_ids,count,replace=len(prep_ids)<count)
    replace=rng.choice(len(scan),count,replace=False)
    mixed=scan.copy();mixed[replace]=np.c_[points[ids],normals[ids]]
    mix_labels=new_labels.copy();mix_labels[replace]=int(cond["target_position"][0])
    added={**fixed,"jaw_points":torch.as_tensor(mixed,device=c,dtype=torch.float32)[None],
           "jaw_labels":torch.as_tensor(mix_labels,device=c)[None]}
    return fixed,added,{"matched_fraction":float(known.mean()),"nearest_distance_p95_mm":float(np.quantile(dist,.95)),
                        "prep_input_points":count,"distinct_labels":int(len(np.unique(new_labels)))}

class Audit(Pilot):
    def run(self):
        manifest=json.loads(get_manifest_path(self.project).read_text())
        rows=[r for r in manifest if r["mode"]=="full"]
        assert len(rows)==220
        mapping={r["path"]:r for r in rows}
        bank,hold=self.get_bank()
        self.report.update(experiment="ai_condition_audit",training=False,stage2_authorized=False,audit=[],comparisons=[])
        source_map=get_source_index_map(self.source)
        with Reader(str(self.source)) as reader:
            for k,r in enumerate(rows):
                row,_=get_geometry(reader[resolve_db_index(r["source_index"],source_map)],r)
                self.report["audit"].append(row)
                if (k+1)%20==0:self.emit({"event":"ai_frame_audit_progress","cases":k+1})
        summary={}
        for split in ("train","val"):
            for fdi in (0,16,26,36,46):
                subset=[r for r in self.report["audit"] if r["split"]==split and (not fdi or r["fdi"]==fdi)]
                canon=[r for r in subset if r["canonical_available"]]
                summary[f"{split}_{fdi or 'all'}"]={"cases":len(subset),"old_z_negative":sum(r["old_crown_z_cos"]<0 for r in subset),
                  "old_z_below_0_7":sum(r["old_crown_z_cos"]<.7 for r in subset),
                  "old_mean_cos":float(np.mean([r["old_crown_z_cos"] for r in subset])),
                  "prep_present":sum(r["prep_points"]>=20 for r in subset),"canonical_available":len(canon),
                  "canonical_mean_cos":float(np.mean([r["canonical_crown_z_cos"] for r in canon])) if canon else None,
                  "canonical_below_0_7":sum(r["canonical_crown_z_cos"]<.7 for r in canon)}
        self.report["frame_summary"]=summary
        self.emit({"event":"ai_frame_audit_complete","summary":summary})
        sample=load_molar6_case(self,bank[0])["sample"]
        base=create_light_fdg_model(image_dim=sample["view_features"].shape[-1],margin_points=sample["margin_line"].shape[0],config=self.mc)
        model=WideFDGModel(base.condition_encoder,self.mc).cuda().eval()
        step,weights=read_checkpoint(self.project/"outputs/training/molar6-wide-fdg-aug500-46544530418/resume.pt")
        assert step==1820000
        model.load_state_dict(weights,strict=True);del weights,base
        entries=hold+[next(e for e in bank if e["fdi"]==f) for f in (16,26,36,46)]
        with torch.no_grad(),Reader(str(self.source)) as reader:
            for e in entries:
                case=load_molar6_case(self,e,evaluation=True);self.activate(case)
                row=mapping[e["original_path"]]
                _,geom=get_geometry(reader[resolve_db_index(row["source_index"],source_map)],row)
                cond={k:v.clone() for k,v in self.condition.items()}
                assert np.allclose(cond["margin_line"][0].cpu().numpy(),geom["margin"],atol=1e-4)
                fixed,added,detail=corrected_inputs(cond,geom,e["fdi"])
                modes={"cached":cond,"labels":fixed,"labels_prep":added}
                # Same coordinate frame, same image tokens, same threshold.
                baseline=None;results={}
                d=self.output/"meshes"/f"{e['split']}_{e['fdi']}_{e['group_index']:03d}"
                d.mkdir(parents=True,exist_ok=True)
                write_mesh(d,"reference",case["vertices"],case["faces"])
                write_ply(d/"margin.ply",geom["margin"])
                for label,c in modes.items():
                    torch.manual_seed(2048);torch.cuda.manual_seed_all(2048)
                    cache=model.encode(c);coords=model.generate_coords(cache)[0]
                    ids=self.ids(coords);mask=torch.zeros_like(self.lookup,dtype=torch.bool);mask[ids]=True
                    hit=int((self.lookup[ids]>=0).sum())
                    if baseline is None:baseline=(mask.clone(),cache["global"].clone())
                    pred={"iou":hit/max(len(coords)+len(self.gt)-hit,1),"recall":hit/len(self.gt),"precision":hit/max(len(coords),1),
                          "jaccard":int((mask&baseline[0]).sum())/max(int((mask|baseline[0]).sum()),1),
                          "global_delta":float((cache["global"]-baseline[1]).norm()/baseline[1].norm().clamp_min(1e-8))}
                    if len(coords):
                        parts=[model.predict_at_coords(cache,p[None]) for p in coords.split(8192)]
                        center,scale=self.converter.get_condition_frame(geom["margin"])
                        try:
                            v,f=self.converter.get_mesh({"coords":coords,"center_mm":center,"scale_mm":scale,"resolution":self.mc.resolution},
                                dual_offsets=torch.cat([p["dual_offsets"][0] for p in parts]),
                                intersected_logits=torch.cat([p["intersected_logits"][0] for p in parts]))
                            if len(f):
                                write_mesh(d,label,v.cpu().numpy(),f.cpu().numpy())
                                pred.update(self.converter.get_roundtrip_geometry(case["vertices"],case["faces"],geom["margin"],v,f))
                        except (ValueError,RuntimeError) as exc:
                            if isinstance(exc,torch.cuda.OutOfMemoryError):raise
                            pred["error"]=str(exc)
                    write_ply(d/(label+"_points.ply"),c["jaw_points"][0].cpu().numpy())
                    results[label]=pred
                item={"split":e["split"],"fdi":e["fdi"],"group_index":e["group_index"],"labels":detail,"modes":results}
                self.report["comparisons"].append(item);self.save()
                print(json.dumps({"event":"ai_input_case",**item},allow_nan=False),flush=True)
        ablation={}
        for split in ("holdout","train"):
            subset=[r for r in self.report["comparisons"] if r["split"]==split]
            ablation[split]={}
            for mode in ("cached","labels","labels_prep"):
                z=[r["modes"][mode] for r in subset]
                ablation[split][mode]={k:float(np.mean([r[k] for r in z if k in r])) for k in ("iou","recall","precision","jaccard","global_delta","surface_p95_mm") if any(k in r for r in z)}
                ablation[split][mode]["decoded"]=sum("surface_p95_mm" in r for r in z)
        self.report.update(complete=True,ablation=ablation)
        self.emit({"event":"ai_condition_audit_complete","directory":str(self.output),"ablation":ablation,"stage2_authorized":False})

def main():
    exp=Audit(Path(os.environ["TF_PROJECT"]),Path(os.environ["TF_DB"]),Path(os.environ["TF_RESULTS"])/"ai_condition_audit")
    try:exp.run()
    finally:exp.save()

if __name__=="__main__":main()
