"""CPU crop validation with nonplanar measured margin, no GT-driven side selection."""
import json,os,sys,subprocess
from pathlib import Path
import numpy as np
from tests.prepare_v4_full50_cache import get_paths,save_json
from tests.diagnose_v4_b_mesh import connectivity
from tests.audit_trellis_shape_vae import write_ply
from src.utils import CrownFDG

def crop_crown(v,f,margin,ref_v,ref_f):
    from sindre.utils3d.core.algorithm import cut_mesh_by_meshlib
    from sindre.utils3d.sindremesh import SindreMesh
    from scipy.spatial import cKDTree
    v=np.asarray(v,np.float32);f=np.asarray(f,np.int32);margin=np.asarray(margin,np.float32)
    parts=cut_mesh_by_meshlib(v,f,margin,get_bigger_part=False,smooth_boundary=False)
    candidates=[]
    # Z axis is already fixed by the preparation-to-margin direction.
    # Choose the occlusal side by height, not by comparing with the target.
    for a,b in ((parts[0],parts[1]),(parts[2],parts[3])):
        a=np.asarray(a,np.float32);b=np.asarray(b,np.int32)
        if len(a) and len(b):
            candidates.append((float(np.quantile(a[b].mean(1)[:,2],.9)),a,b))
    assert len(candidates)==2,"cut did not produce two nonempty parts"
    candidates.sort(key=lambda t:t[0],reverse=True)
    _,cv,cf=candidates[0]
    q=connectivity(cv,cf)
    edges=np.sort(np.concatenate([cf[:,[0,1]],cf[:,[1,2]],cf[:,[2,0]]]),axis=1)
    ue,counts=np.unique(edges,axis=0,return_counts=True)
    boundary=ue[counts==1]
    assert len(boundary),"no open margin after cut"
    # Dense sampling of edges in both directions for margin fidelity.
    def sample(a,b,step=.05):
        return np.concatenate([np.linspace(x,y,max(2,int(np.ceil(np.linalg.norm(x-y)/step))+1)) for x,y in zip(a,b)])
    rim=sample(cv[boundary[:,0]],cv[boundary[:,1]])
    line=sample(margin,np.roll(margin,-1,axis=0))
    d1=cKDTree(rim).query(line)[0];d2=cKDTree(line).query(rim)[0]
    q.update(margin_to_boundary_p95_mm=float(np.quantile(d1,.95)),margin_to_boundary_max_mm=float(d1.max()),boundary_to_margin_p95_mm=float(np.quantile(d2,.95)),nonmanifold_edges=int((counts>2).sum()))
    # Both directions: missing outer crown and retained artificial cap.
    ref=SindreMesh([ref_v,ref_f]);pred=SindreMesh([cv,cf])
    rp=np.concatenate([ref_v,ref_v[ref_f].mean(1)])
    pp=np.concatenate([cv,cv[cf].mean(1)])
    _,rd=pred.get_closest_point(rp,method="meshlib",return_distance=True)
    _,pd=ref.get_closest_point(pp,method="meshlib",return_distance=True)
    q.update(outer_coverage_02=float(np.mean(rd<=.2)),reference_to_crop_p95_mm=float(np.quantile(rd,.95)),crop_to_reference_p95_mm=float(np.quantile(pd,.95)),off_reference_fraction_02=float(np.mean(pd>.2)))
    try:
        CrownFDG.get_mesh_quality(cv,cf);q["topology_pass"]=True
    except Exception as e:q["topology_pass"]=False;q["topology_error"]=str(e)
    q["pass"]=bool(q["topology_pass"] and q["components"]==1 and q["margin_to_boundary_max_mm"]<=.3 and q["boundary_to_margin_p95_mm"]<=.3 and q["outer_coverage_02"]>=.95 and q["off_reference_fraction_02"]<=.05)
    return cv,cf,q

def worker(target,mesh_path,folder,label):
    from meshlib import mrmeshnumpy as mn,mrmeshpy as mr
    from tests.pilot_v4_d_watertight import cap
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    with np.load(target,allow_pickle=False) as t:v=t["vertices"];f=t["faces"];m=t["margin_line"]
    if mesh_path=="CAP":
        cv,cf,_=cap(v,f)
    else:
        import trimesh
        mesh=trimesh.load(mesh_path,process=False)
        cv,cf=np.asarray(mesh.vertices),np.asarray(mesh.faces)
    write_ply(folder/(label+"_input.ply"),cv,cf)
    a,b,q=crop_crown(cv,cf,m,v,f)
    write_ply(folder/(label+"_cropped.ply"),a,b)
    save_json(folder/(label+".json"),q)
    print("D_CUT_CASE",json.dumps(q),flush=True)

def main():
    _,digest,rows,_=get_paths();project=Path(os.environ["TF_PROJECT"])
    out=Path(os.environ["TF_RESULTS"]);out.mkdir(parents=True,exist_ok=True)
    held=sorted([r for r in rows if r["split"]=="val" and r["slot"]==0],key=lambda r:(r["fdi"],r["source_index"]))
    prior=project/"outputs/regression/runs/v4-d-pilot-47518294973-1"
    fit=project/"outputs/regression/runs/v4-d-matched-47518830420-1/closed/train_case/predicted_2000.ply"
    tasks=[]
    for j in (0,5,10):
        row=held[j];name=f"case_{j//5+1:02d}_{row['fdi']}"
        tasks.extend([(row,name,"source_cap","CAP"),(row,name,"oracle",str(prior/name/"oracle_closed.ply"))])
    train=next(r for r in rows if r["split"]=="train" and r["slot"]==0)
    tasks.append((train,"train_fit","predicted",str(fit)))
    report={"manifest_sha256":digest,"cases":[],"complete":False}
    for row,name,label,mesh in tasks:
        folder=out/name;folder.mkdir(exist_ok=True)
        item={"case":name,"mode":label}
        try:
            p=subprocess.run([sys.executable,"-m","tests.audit_v4_d_cut","worker",row["target"],mesh,str(folder),label],capture_output=True,text=True,timeout=180)
            print(p.stdout,flush=True)
            if p.returncode:raise RuntimeError(f"exit {p.returncode}: {p.stderr[-2000:]}")
            item.update(json.loads((folder/(label+".json")).read_text()))
        except Exception as e:item.update({"pass":False,"error":str(e)})
        report["cases"].append(item);save_json(out/"report.json",report)
        print("D_CUT_RESULT",json.dumps(item),flush=True)
    report["complete"]=True;save_json(out/"report.json",report)
    print("D_CUT_COMPLETE",json.dumps({"passed":sum(x["pass"] for x in report["cases"]),"total":len(tasks)}),flush=True)

if __name__=="__main__":
    if len(sys.argv)>1:worker(*sys.argv[2:])
    else:main()
