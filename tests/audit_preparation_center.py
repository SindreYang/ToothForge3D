"""CPU checks and all-220 observable crown direction audit; no model training."""
import json
import os
from pathlib import Path
from collections import defaultdict

import numpy as np
from src.crown_frame import get_crown_direction,get_preparation_frame

def self_test():
    t=np.linspace(0,2*np.pi,128,endpoint=False)
    line=np.c_[4*np.cos(t),3*np.sin(t),.2*np.cos(2*t)]
    prep=np.c_[2*np.cos(t)+.15,1.5*np.sin(t),np.full(len(t),3.)]
    base=get_preparation_frame(line,prep,x_hint=[1,0,0])
    assert np.allclose(base["frame"].T@base["frame"],np.eye(3),atol=1e-10)
    assert np.linalg.det(base["frame"])>0.999999
    assert np.allclose(base["direction"],(prep.mean(0)-base["origin"])/np.linalg.norm(prep.mean(0)-base["origin"]))
    assert np.allclose(get_crown_direction(np.roll(line,37,axis=0),prep),base["direction"],atol=1e-10)
    assert np.allclose(get_crown_direction(np.vstack((line,line[:1]))[::-1],prep),base["direction"],atol=1e-10)
    rng=np.random.default_rng(17)
    r,_=np.linalg.qr(rng.normal(size=(3,3)))
    if np.linalg.det(r)<0:r[:,0]*=-1
    shift=np.array([15.,-3.,9.])
    new=get_preparation_frame(line@r.T+shift,prep@r.T+shift,x_hint=r[:,0])
    assert np.allclose(new["direction"],r@base["direction"],atol=1e-10)
    assert np.allclose(new["frame"],r@base["frame"],atol=1e-10)
    assert np.allclose((line@r.T+shift-new["origin"])@new["frame"],(line-base["origin"])@base["frame"],atol=1e-10)
    try:get_crown_direction(line,line)
    except ValueError:pass
    else:raise AssertionError("ambiguous crown direction accepted")
    print(json.dumps({"event":"preparation_frame_self_test","passed":True}),flush=True)

def main():
    self_test()
    from sindre.lmdb import Reader
    from tests.audit_ai_conditions import get_geometry
    from tests.molar6_fdg_data import SOURCE,AUG_RUN
    project=Path(os.environ["TF_PROJECT"])
    out=Path(os.environ["TF_RESULTS"])/"preparation_center_audit"
    out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((project/"outputs/regression/runs"/AUG_RUN/"molar6/augmented_manifest.json").read_text())
    full=[r for r in manifest if r["mode"]=="full"]
    assert len(full)==220
    report={"complete":False,"cases":[]}
    with Reader(str(SOURCE)) as reader:
        for row in full:
            old,g=get_geometry(reader[int(row["source_index"])],row)
            prep=g["points"][g["labels"]==2000+row["fdi"]]
            result=get_preparation_frame(g["margin"],prep)
            with np.load(row["path"],allow_pickle=False) as z:
                ref=z["vertices"].astype(np.float64)
            # Reference is diagnostic only; the frame above is built without it.
            crown=ref.mean(0)-result["origin"]
            crown/=np.linalg.norm(crown)
            cosine=float(crown@result["direction"])
            item={"fdi":row["fdi"],"split":row["split"],"source_index":row["source_index"],
                  "center_axis_cosine":cosine,"center_axis_angle_deg":float(np.degrees(np.arccos(np.clip(cosine,-1,1)))),
                  "plane_axis_cosine":old["canonical_crown_z_cos"],"roll_requires_review":result["roll_requires_review"],
                  "center_distance_mm":float(np.linalg.norm(result["preparation_center"]-result["origin"])),
                  "frame_det":float(np.linalg.det(result["frame"]))}
            report["cases"].append(item)
            print(json.dumps({"event":"preparation_center_case",**item}),flush=True)
    summary={}
    for split in ("train","val"):
        items=[r for r in report["cases"] if r["split"]==split]
        summary[split]={"cases":len(items),"negative":sum(r["center_axis_cosine"]<0 for r in items),
                        "cos_below_0_7":sum(r["center_axis_cosine"]<.7 for r in items),
                        "mean_cos":float(np.mean([r["center_axis_cosine"] for r in items])),
                        "angle_p95_deg":float(np.quantile([r["center_axis_angle_deg"] for r in items],.95)),
                        "roll_requires_review":sum(r["roll_requires_review"] for r in items),
                        "plane_mean_cos":float(np.mean([r["plane_axis_cosine"] for r in items if r["plane_axis_cosine"] is not None]))}
    report.update(complete=True,summary=summary)
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps({"event":"preparation_center_audit_complete","directory":str(out),"summary":summary}),flush=True)

if __name__=="__main__":main()
