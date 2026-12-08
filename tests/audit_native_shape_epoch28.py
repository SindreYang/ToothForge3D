"""固定第28轮，复用原始几何测量方法与同一20例。"""
import json, os
from pathlib import Path
import numpy as np
from tests.audit_native_exported_geometry import read_ply,audit

def main():
    source=Path(os.environ["TF_INFERENCE"])
    out=Path(os.environ["TF_RESULTS"])
    out.mkdir(parents=True,exist_ok=False)
    original=json.loads((source/"summary.json").read_text())
    assert original["complete"] and original["cases"]==20 and original["models"]["Native"]["step"]==12740
    cases=sorted(p for p in source.glob("case_*") if p.is_dir())
    assert len(cases)==20
    report={"checkpoint_step":12740,"method":"CPU raw triangle BVH; 20000 area-uniform points/direction; max includes all vertices; boundary/line <=0.01mm sampled","cases":[],"errors":[],"complete":False}
    def save():
        tmp=out/"report.tmp"
        tmp.write_text(json.dumps(report,indent=2,allow_nan=False))
        tmp.replace(out/"report.json")
    save()
    for i,folder in enumerate(cases,1):
        try:
            v,f=read_ply(folder/"reference.ply")
            dv,df=read_ply(folder/"native_vae.ply")
            m=np.load(folder/"margin.npy",allow_pickle=False)
            result=audit(v,f,m,dv,df)
            item={"case":i,"folder":folder.name,**result}
            report["cases"].append(item)
            print("EPOCH28_GEOMETRY_CASE",json.dumps({k:v for k,v in item.items() if k!="folder"},allow_nan=False),flush=True)
        except Exception as exc:
            report["errors"].append({"case":i,"type":type(exc).__name__,"error":str(exc)})
            print("EPOCH28_GEOMETRY_ERROR",i,type(exc).__name__,str(exc),flush=True)
        save()
    rows=report["cases"]
    def collect(fn):
        vals=np.asarray([fn(x) for x in rows],np.float64)
        return {"mean":float(vals.mean()),"median":float(np.median(vals)),"worst":float(vals.max()),"best":float(vals.min())} if len(vals) else None
    if rows:
        result={k:collect(fn) for k,fn in {
            "surface_mean_mm":lambda x:x["surface_mean_mm"],
            "surface_p95_mm":lambda x:x["surface_p95_mm"],
            "surface_sample_max_mm":lambda x:x["surface_sample_max_mm"],
            "margin_max_mm":lambda x:x["margin_to_surface"]["max_mm"],
            "nonmanifold_edges":lambda x:x["topology"]["nonmanifold_edges"],
            "degenerate_faces":lambda x:x["topology"]["degenerate_faces"],
            "boundary_edges":lambda x:x["topology"]["boundary_edges"],
            "components":lambda x:x["topology"]["components"],
            "orientation_conflicts":lambda x:x["topology"]["orientation_conflicts"],
        }.items()}
        result.update(cases=len(rows),single_component=sum(x["topology"]["components"]==1 for x in rows),
                      continuous_cases=sum(x["topology"]["largest_area_fraction"]>=.99 for x in rows),
                      zero_nonmanifold=sum(x["topology"]["nonmanifold_edges"]==0 for x in rows),
                      zero_degenerate=sum(x["topology"]["degenerate_faces"]==0 for x in rows),
                      open_boundary_cases=sum(x["boundary"] is not None for x in rows),
                      base_surface_margin_cases=sum(x["surface_mean_mm"]<=.10 and x["surface_p95_mm"]<=.15 and x["margin_to_surface"]["max_mm"]<=.20 for x in rows),
                      ideal_surface_margin_cases=sum(x["surface_mean_mm"]<=.03 and x["surface_p95_mm"]<=.05 and x["margin_to_surface"]["max_mm"]<=.10 for x in rows))
        br=[x for x in rows if x["boundary"] is not None]
        if br:
            result["margin_to_boundary_p95_mm"]=float(np.mean([x["boundary"]["margin_to_boundary"]["p95_mm"] for x in br]))
            result["boundary_to_margin_p95_mm"]=float(np.mean([x["boundary"]["boundary_to_margin"]["p95_mm"] for x in br]))
        report["summary"]=result
    report["complete"]=len(rows)==20 and not report["errors"]
    previous=json.loads((Path(os.environ["TF_PROJECT"])/"outputs/regression/runs/dual-inference-47723928495-2/geometry-audit-47766025718-1/report.json").read_text())
    assert previous["complete"] and previous["checkpoint_step"]==5005
    assert {x["folder"] for x in previous["cases"]}=={x["folder"] for x in rows}
    report["epoch11_summary"]=previous["summary"]
    report["comparison"]={k:{"epoch11":previous["summary"][k]["mean"],"epoch28":result[k]["mean"],"delta_percent":100*(result[k]["mean"]/previous["summary"][k]["mean"]-1) if previous["summary"][k]["mean"] else None} for k in ("surface_mean_mm","surface_p95_mm","surface_sample_max_mm","margin_max_mm","nonmanifold_edges","orientation_conflicts","boundary_edges","components")}
    print("EPOCH28_COMPARISON",json.dumps(report["comparison"],allow_nan=False),flush=True)
    save()
    print("EPOCH28_GEOMETRY_SUMMARY",json.dumps({"complete":report["complete"],"summary":report.get("summary"),"errors":report["errors"]},allow_nan=False),flush=True)
    assert report["complete"]


if __name__=="__main__":
    main()
