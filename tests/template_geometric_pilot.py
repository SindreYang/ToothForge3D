"""Direct deformation of independently supplied open crowns. Research only, no AI training.
Fit uses template, FDI and input margin; reference meshes are loaded only after selection.
"""
import os
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from scipy.spatial import cKDTree
from sindre.utils3d.sindremesh import SindreMesh
from src.utils import CrownFDG, FDGConfig
from src.crown_deform import CrownDeformer
from tests.finetune_fdg_pilot import Pilot
from tests.molar6_fdg_data import load_molar6_case, AUG_RUN, SOURCE
from sindre.lmdb import Reader
from process.process import normalize_record
from tests.compare_wide_fdg_checkpoints import write_mesh, write_ply

def get_scan_geometry(raw,entry,margin):
    """Recover observable scan geometry in the original cached local frame."""
    raw=normalize_record(raw)
    mesh=raw["current_mesh"]
    v=np.asarray(mesh["vertices"],np.float64)
    labels=np.asarray(mesh.get("vertex_labels",np.full(len(v),-1)),np.int64).reshape(-1)
    table=mesh.get("fdi")
    if table is not None and len(labels) and labels.min()>=0:
        table=np.asarray(table,np.int64).reshape(-1)
        if labels.max()<len(table):labels=table[labels]
    with np.load(entry["original_path"],allow_pickle=False) as cached:
        transform=np.asarray(cached["world_to_local"],np.float64)
        shift=np.asarray(cached["center"],np.float64)
    local=v@transform[:3,:3].T+transform[:3,3]-shift
    fdi=entry["fdi"]
    prep=local[labels==2000+fdi]
    neighbors={t:local[labels==t] for t in (fdi-1,fdi+1)}
    center=margin.mean(0)
    direction=np.median(prep-center,axis=0) if len(prep)>=20 else np.zeros(3)
    n=np.linalg.norm(direction)
    axis=direction/n if n>.35 else None
    return {"prep":prep,"neighbors":neighbors,"axis":axis}

def main():
    project=Path(os.environ["TF_PROJECT"])
    out=Path(os.environ["TF_RESULTS"])/"template_geometric_pilot"
    out.mkdir(parents=True,exist_ok=True)
    source=project/"outputs/regression/runs/46363372154-1/template_validation"
    info=json.loads((source/"report.json").read_text())
    exp=Pilot(project,Path(os.environ["TF_DB"]),out)
    _,hold=exp.get_bank()
    manifest=json.loads((project/"outputs/regression/runs"/AUG_RUN/"molar6/augmented_manifest.json").read_text())
    source_by_path={row["path"]:row["source_index"] for row in manifest if row["mode"]=="full"}
    templates={}
    for fdi in (16,26,36,46):
        row=next(x for x in info["results"] if x["fdi"]==fdi)
        assert row["source_topology_pass"]
        mesh=SindreMesh(str(source/f"fdi_{fdi}_reference.ply"))
        v=np.asarray(mesh.vertices,dtype=np.float64);f=np.asarray(mesh.faces,dtype=np.int64)
        templates[fdi]=CrownDeformer(v,f)
    report={"event":"template_geometric_pilot","source":str(source),"reference_used_for_fit":False,"source_api":"src.crown_deform.CrownDeformer","research_only":True,
            "case_count":len(hold),"cases":[],"complete":False}
    def save():
        tmp=out/"report.tmp"
        tmp.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))
        tmp.replace(out/"report.json")
    print(json.dumps({"event":"template_geometric_preflight","templates":sorted(templates),"holdout":len(hold),"train":False}),flush=True)
    for entry in hold:
        started=perf_counter()
        fdi=entry["fdi"];deformer=templates[fdi]
        data=load_molar6_case(exp,entry,evaluation=False)["sample"]
        margin=data["margin_line"].numpy().astype(np.float64)
        scan=data["jaw_points"].numpy()
        with Reader(str(SOURCE)) as reader:
            geometry=get_scan_geometry(reader[int(source_by_path[entry["original_path"]])],entry,margin)
        d=out/f"{fdi}_{entry['group_index']:03d}";d.mkdir(exist_ok=True)
        write_ply(d/"input_margin.ply",margin)
        write_ply(d/"input_scan.ply",scan)
        if len(geometry["prep"]):write_ply(d/"input_preparation.ply",geometry["prep"])
        for t,p in geometry["neighbors"].items():
            if len(p):write_ply(d/f"input_neighbor_{t}.ply",p)
        result=deformer.generate(margin,preparation_points=geometry["prep"],neighbor_points=geometry["neighbors"])
        pred,f=result["vertices"],result["faces"]
        rigid,pred_v3=result["aligned_vertices"],result["v3_vertices"]
        chosen,trials,body,body_trials=(result[k] for k in ("chosen","trials","body","body_trials"))
        by_polarity={p:(None,r["vertices"],r["diagnostics"]) for p,r in result["directions"].items()}
        write_mesh(d,"aligned_template",rigid,f)
        write_mesh(d,"deformed_v3",pred_v3,f)
        write_mesh(d,"deformed_review",pred,f)
        for polarity,(_,pv,pr) in by_polarity.items():
            write_mesh(d,"direction_"+("positive" if polarity==1 else "negative"),pv,f)
        # Compare the actual PLY/STL outputs against the accepted V4 run.
        old_dir=project/"outputs/regression/runs/47078118033-1/template_geometric_pilot"/d.name
        parity={}
        for name in ("aligned_template","deformed_v3","deformed_review","direction_positive","direction_negative"):
            for ext in ("ply","stl"):
                filename=name+"."+ext
                parity[filename]=(old_dir/filename).read_bytes()==(d/filename).read_bytes()
        if not all(parity.values()):
            raise AssertionError(f"V4 refactor output mismatch {d.name}: {parity}")
        print(json.dumps({"event":"deformer_parity","case":d.name,"identical_files":sum(parity.values()),"total":len(parity)}),flush=True)
        # Reference is read only after the candidate has been selected by input and quality.
        with np.load(entry["original_path"],allow_pickle=False) as z:
            refv,reff=z["vertices"].copy(),z["faces"].copy()
        write_mesh(d,"reference",refv,reff)
        conv=CrownFDG(FDGConfig(resolution=128))
        metrics={}
        for name,vertices in (("aligned",rigid),("v3",pred_v3),("deformed",pred)):
            try:
                metrics[name]=conv.get_roundtrip_geometry(refv,reff,margin,torch.as_tensor(vertices,device="cuda",dtype=torch.float32),torch.as_tensor(f,device="cuda",dtype=torch.long))
            except (ValueError,RuntimeError) as exc:
                if isinstance(exc,torch.cuda.OutOfMemoryError):raise
                metrics[name]={"error":str(exc)}
        # Oracle comparison is diagnostic only; never select a candidate by reference error.
        polarity_metrics={}
        for polarity,(_,pv,pr) in by_polarity.items():
            try:
                pm=conv.get_roundtrip_geometry(refv,reff,margin,torch.as_tensor(pv,device="cuda",dtype=torch.float32),torch.as_tensor(f,device="cuda",dtype=torch.long))
                polarity_metrics[str(polarity)]={"surface_p95_mm":pm["surface_p95_mm"],"selected":polarity==chosen["polarity"],"topology_pass":pm["topology_pass"]}
            except (ValueError,RuntimeError) as exc:
                if isinstance(exc,torch.cuda.OutOfMemoryError):raise
                polarity_metrics[str(polarity)]={"error":str(exc)}
        # Unsigned proximity is not collision proof.
        if bool(data["jaw_present"]):
            distances=cKDTree(scan[:,:3]).query(pred,k=1)[0]
            scan_proximity=float(np.mean(distances<.15))
        else:scan_proximity=None
        row={"fdi":fdi,"group_index":entry["group_index"],"refactor_parity":parity,"chosen":chosen,"trials":trials,"body":body,"body_trials":body_trials,
             "metrics":metrics,"polarity_metrics":polarity_metrics,"prep_points":len(geometry["prep"]),"neighbor_points":{str(t):len(p) for t,p in geometry["neighbors"].items()},"scan_vertex_fraction_within_0_15mm":scan_proximity,
             "review_gate":bool(chosen["topology_pass"] and max(chosen["boundary_to_margin_max_mm"],chosen["margin_to_boundary_max_mm"])<=.15 and chosen["stretch_p95"]<=2),
             "seconds":perf_counter()-started}
        report["cases"].append(row);save()
        print(json.dumps({"event":"template_geometric_case",**{k:x for k,x in row.items() if k not in ("trials","body_trials")}},ensure_ascii=False,allow_nan=False),flush=True)
    rows=report["cases"]
    summary={"cases":len(rows),"topology_pass":sum(r["chosen"]["topology_pass"] for r in rows),
             "review_gate_pass":sum(r["review_gate"] for r in rows),
             "mean_margin_max_mm":float(np.mean([r["chosen"]["margin_to_boundary_max_mm"] for r in rows])),
             "mean_stretch_p95":float(np.mean([r["chosen"]["stretch_p95"] for r in rows]))}
    for name in ("aligned","v3","deformed"):
        vals=[r["metrics"][name]["surface_p95_mm"] for r in rows if "surface_p95_mm" in r["metrics"][name]]
        summary[name+"_surface_p95_mm"]=float(np.mean(vals)) if vals else None
        summary[name+"_evaluated"]=len(vals)
    oracle=[min(v["surface_p95_mm"] for v in r["polarity_metrics"].values() if "surface_p95_mm" in v) for r in rows if any("surface_p95_mm" in v for v in r["polarity_metrics"].values())]
    summary["direction_oracle_p95_mm"]=float(np.mean(oracle)) if oracle else None
    summary["preparation_available"]=sum(r["prep_points"]>=20 for r in rows)
    summary["body_topology_pass"]=sum(r["body"]["topology_pass"] for r in rows)
    summary["body_height_mean_mm"]=float(np.mean([r["body"]["height_mm"] for r in rows]))
    summary["body_target_height_mean_mm"]=float(np.mean([r["body"]["target_height_mm"] for r in rows]))
    summary["body_improved_cases"]=sum(r["metrics"]["deformed"].get("surface_p95_mm",1e9)<r["metrics"]["v3"].get("surface_p95_mm",-1) for r in rows)
    summary["refactor_parity_cases"]=sum(all(r["refactor_parity"].values()) for r in rows)
    report.update(complete=True,summary=summary);save()
    print(json.dumps({"event":"template_geometric_complete","directory":str(out),**summary}),flush=True)

if __name__=="__main__":main()
