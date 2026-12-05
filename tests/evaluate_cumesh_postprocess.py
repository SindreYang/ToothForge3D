"""Evaluate CuMesh cleanup of AI meshes. No GT information in postprocessing."""
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from cumesh import CuMesh
from tests.run_wide_fdg_500 import MultiCaseExperiment
from tests.train_canonical_full_originals import DiskCases
from tests.prepare_canonical_full import POLICY
from tests.molar6_fdg_data import AUG_RUN
from tests.repair_fdg_oracle import OracleRepair
from tests.compare_wide_fdg_checkpoints import write_mesh
from diagnose_canonical_connections import metrics,incidence
from repair_canonical_oracle import line_distance

def boundary(v,f,line):
    b=np.asarray([e for e,n in incidence(f).items() if n==1],dtype=np.int64).reshape(-1,2)
    if not len(b):return np.empty((0,3)),[]
    p=v[b].mean(1)
    near=line_distance(p,line)<=.6
    es=b
    graph=coo_matrix((np.ones(len(es)),(es[:,0],es[:,1])),shape=(len(v),len(v))).tocsr()
    _,labels=connected_components(graph,directed=False)
    groups=defaultdict(list)
    for i,e in enumerate(b):groups[int(labels[e[0]])].append(i)
    protected=[]
    for ids in groups.values():
        ids=np.asarray(ids)
        if near[ids].any():
            protected.append(float(np.linalg.norm(v[b[ids,0]]-v[b[ids,1]],axis=1).sum()))
    return p[near],protected

def process(v,f,line):
    """CuMesh on millimeter coordinates. Safe small-hole filling only."""
    mesh=CuMesh()
    mesh.init(torch.as_tensor(v,device="cuda").float().contiguous(),
              torch.as_tensor(f,device="cuda").int().contiguous())
    def read():
        a,b=mesh.read()
        return a.cpu().numpy().copy(),b.cpu().numpy().astype(np.int64)
    def compact(a,b):
        ids,idx=np.unique(b.reshape(-1),return_inverse=True)
        return a[ids],idx.reshape(-1,3)
    stages={}
    started=perf_counter()
    mesh.remove_duplicate_faces()
    mesh.remove_degenerate_faces(1e-10,1e-8)
    mesh.remove_unreferenced_vertices()
    mesh.repair_non_manifold_edges()
    mesh.unify_face_orientations()
    a,b=read();a,b=compact(a,b)
    stages["clean_split"]=(a,b,{"seconds":perf_counter()-started})
    # Conservative area threshold in mm^2; do not remove large disconnected
    # regions simply to improve the component metric.
    mesh.remove_small_connected_components(.05)
    mesh.remove_unreferenced_vertices()
    mesh.unify_face_orientations()
    a,b=read();a,b=compact(a,b)
    stages["small_components"]=(a,b,{"seconds":perf_counter()-started})
    p,perimeters=boundary(a,b,line)
    # Any boundary component touching the margin is protected. Limit the
    # perimeter below the smallest protected component and verify afterwards.
    limit=min(1.5,.9*min(perimeters)) if perimeters else 0.
    info={"max_hole_perimeter_mm":limit,"protected_components":len(perimeters),"fill_accepted":False}
    if len(p) and limit>1e-5:
        mesh.fill_holes(max_hole_perimeter=limit)
        mesh.repair_non_manifold_edges()
        mesh.unify_face_orientations()
        c,d=read();c,d=compact(c,d)
        q,_=boundary(c,d,line)
        if len(q) and float(cKDTree(q).query(p)[0].max())<=1e-4:
            a,b=c,d;info["fill_accepted"]=True
        else:info["reason"]="protected boundary changed; rollback"
    else:info["reason"]="no reliably identifiable protected margin boundary"
    # Determine global orientation from signed surface volume about the
    # input margin center only if nonzero; this is a heuristic on open meshes.
    t=a[b]-line.mean(0)
    volume=float(np.einsum("ij,ij->i",t[:,0],np.cross(t[:,1],t[:,2])).sum()/6)
    if volume<0:b=b[:,[0,2,1]]
    info.update(seconds=perf_counter()-started,orientation_volume_mm3=volume)
    stages["protected_fill"]=(a,b,info)
    return stages

def main():
    project=Path(os.environ["TF_PROJECT"]);out=Path(os.environ["TF_RESULTS"])/"cumesh_postprocess"
    exp=MultiCaseExperiment(project,Path(os.environ["TF_DB"]),out)
    manifest=project/"outputs/regression/runs"/AUG_RUN/"molar6/augmented_manifest.json"
    digest=hashlib.sha256(manifest.read_bytes()).hexdigest()
    inv=json.loads((project/"outputs/training/molar6_canonical_original_cache_v1"/digest[:16]/"inventory.json").read_text())
    assert inv["complete"] and inv["policy"]==POLICY and inv["manifest_sha256"]==digest
    entries=[e for e in inv["entries"] if e["split"]=="holdout"]
    assert len(entries)==20
    cases=DiskCases(inv["entries"],POLICY,digest)
    source=project/"outputs/regression/runs/47270175048-1/canonical_connection_diagnosis"
    assert json.loads((source/"diagnosis.json").read_text())["complete"]
    rows=[]
    def save(complete=False):
        p=out/"postprocess.json";tmp=p.with_suffix(".tmp")
        tmp.write_text(json.dumps({"complete":complete,"cases":rows},ensure_ascii=False,indent=2,allow_nan=False));tmp.replace(p)
    with torch.no_grad():
        for e in entries:
            exp.activate(cases[e["group_index"]])
            name=f"{e['fdi']}_{e['group_index']:03d}"
            d=out/name;d.mkdir()
            line=exp.sample["margin_line"].numpy()
            write_mesh(d,"reference",exp.ref_v,exp.ref_f)
            for tag in ("best","stage3_last","stage4_last"):
                v,f=OracleRepair.read(source/name/(tag+"_raw.ply"))
                def evaluate(a,b):
                    return metrics(exp,torch.as_tensor(a,device="cuda").float(),torch.as_tensor(b,device="cuda").long())
                row={"case":name,"model":tag,"raw":evaluate(v,f)}
                write_mesh(d,tag+"_raw",v,f)
                try:
                    for stage,(a,b,detail) in process(v,f,line).items():
                        write_mesh(d,tag+"_"+stage,a,b)
                        row[stage]={**evaluate(a,b),**detail}
                except (ValueError,RuntimeError,AttributeError,TypeError) as err:
                    if isinstance(err,torch.cuda.OutOfMemoryError):raise
                    row["error"]=str(err)
                rows.append(row);save()
                print(json.dumps({"event":"cumesh_case",**row},ensure_ascii=False,allow_nan=False),flush=True)
    summary={}
    for tag in ("best","stage3_last","stage4_last"):
        rr=[r for r in rows if r["model"]==tag]
        summary[tag]={"errors":sum("error" in r for r in rr)}
        for stage in ("raw","clean_split","small_components","protected_fill"):
            xs=[r[stage] for r in rr if r.get(stage,{}).get("decoded")]
            item={"decoded":len(xs),"topology_pass":sum(bool(x.get("topology_pass")) for x in xs),
                  "fill_accepted":sum(bool(x.get("fill_accepted")) for x in xs)}
            for k in ("faces","components","largest_component","nonmanifold","boundary","off_margin_boundary","winding_conflicts","surface_p95_mm","margin_to_surface_max_mm","seconds"):
                vv=[x[k] for x in xs if k in x]
                if vv:item[k]=float(np.mean(vv))
            summary[tag][stage]=item
    save(True)
    print(json.dumps({"event":"cumesh_complete","directory":str(out),"summary":summary},ensure_ascii=False,allow_nan=False),flush=True)

if __name__=="__main__":main()
