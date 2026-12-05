"""CPU-only MeshFix comparison on the same D-pilot holdout cases."""
import json,os,subprocess,sys
from pathlib import Path
import numpy as np
from tests.prepare_v4_full50_cache import get_paths,save_json
from tests.pilot_v4_d_watertight import closed_quality
from tests.audit_trellis_shape_vae import write_ply

def worker(row_path,folder,mode):
    from sindre_bind.geometry.meshfix import mesh_fix
    from sindre.utils3d.sindremesh import SindreMesh
    from meshlib import mrmeshpy as mr,mrmeshnumpy as mn
    from importlib.metadata import version
    with np.load(row_path,allow_pickle=False) as t:v=t["vertices"];f=t["faces"];m=t["margin_line"]
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    write_ply(folder/"reference_open.ply",v,f)
    # No component joining or deletion. Compare fill-only versus full cleanup.
    cv,cf=mesh_fix(v.astype(np.float64),f.astype(np.int64),remove_small=False,
                   fill_holes=True,clean=mode=="full",join_components=False,
                   join_distance_threshold=.5)
    cv=np.asarray(cv,np.float32);cf=np.asarray(cf,np.int64)
    assert np.isfinite(cv).all() and len(cf)>0 and cf.min()>=0 and cf.max()<len(cv)
    quality=closed_quality(cv,cf)
    native=mn.meshFromFacesVerts(cf.astype(np.int32),cv)
    quality["self_colliding_faces"]=int(mr.findSelfCollidingTrianglesBS(native).count())
    repaired=SindreMesh([cv,cf])
    points=np.concatenate([v,v[f].mean(axis=1)])
    _,d=repaired.get_closest_point(points,method="meshlib",return_distance=True)
    # Distance from original crown only; the intentional cap is excluded from
    # the reverse-distance penalty. Check cervical line independently.
    _,dm=repaired.get_closest_point(m,method="meshlib",return_distance=True)
    quality.update(mode=mode,version=version("sindre_bind"),original_faces=len(f),
                   outer_p95_mm=float(np.quantile(d,.95)),outer_max_mm=float(np.max(d)),
                   margin_max_mm=float(np.max(dm)))
    quality["gate"]=bool(quality["watertight"] and quality["self_colliding_faces"]==0 and quality["outer_p95_mm"]<=.05 and quality["outer_max_mm"]<=.2 and quality["margin_max_mm"]<=.2)
    write_ply(folder/(mode+".ply"),cv,cf);save_json(folder/(mode+".json"),quality)
    print("D_MESHFIX_CASE",json.dumps(quality),flush=True)

def main():
    root,digest,rows,unique=get_paths()
    out=Path(os.environ["TF_RESULTS"]);out.mkdir(parents=True,exist_ok=True)
    held=sorted([r for r in rows if r["split"]=="val" and r["slot"]==0],key=lambda r:(r["fdi"],r["source_index"]))
    report={"cases":[],"manifest_sha256":digest}
    for j in (0,5,10):
        row=held[j];folder=out/f"case_{j//5+1:02d}_{row['fdi']}";folder.mkdir(exist_ok=True)
        for mode in ("fill_only","full"):
            item={"case":folder.name,"mode":mode}
            try:
                # A native crash or timeout cannot kill the other cases.
                p=subprocess.run([sys.executable,"-m","tests.audit_v4_d_meshfix","worker",row["target"],str(folder),mode],
                                 capture_output=True,text=True,timeout=120)
                print(p.stdout,flush=True)
                if p.returncode!=0:raise RuntimeError(f"exit {p.returncode}: {p.stderr[-1800:]}")
                item.update(json.loads((folder/(mode+".json")).read_text()))
            except Exception as e:item.update(gate=False,error=str(e))
            report["cases"].append(item);save_json(out/"report.json",report)
            print("D_MESHFIX_RESULT",json.dumps(item),flush=True)
    print("D_MESHFIX_SUMMARY",json.dumps(report),flush=True)

if __name__=="__main__":
    if len(sys.argv)>1:worker(*sys.argv[2:])
    else:main()
