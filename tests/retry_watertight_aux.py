"""Retry only rejected water-tight references, separate from active FDG caches."""
import os
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np

def area2(v,f):
    return np.linalg.norm(np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]),axis=1)

def validate(v,rv,rf):
    from scipy.spatial import cKDTree
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    assert np.isfinite(rv).all() and len(rv) and len(rf)
    assert rf.min()>=0 and rf.max()<len(rv)
    directed = np.concatenate([rf[:, [0,1]], rf[:, [1,2]], rf[:, [2,0]]])
    edges, inverse, counts = np.unique(np.sort(directed,axis=1),axis=0,return_inverse=True,return_counts=True)
    assert np.all(counts == 2), "not watertight: boundary or nonmanifold edges"
    signs = np.where(directed[:,0] < directed[:,1], 1, -1)
    assert np.all(np.bincount(inverse,weights=signs,minlength=len(edges)) == 0), "inconsistent winding"
    assert len(np.unique(np.sort(rf,axis=1),axis=0)) == len(rf), "duplicate triangles"
    area = np.linalg.norm(np.cross(rv[rf[:,1]]-rv[rf[:,0]],rv[rf[:,2]]-rv[rf[:,0]]),axis=1)
    assert np.all(area > 1e-12), "degenerate faces"
    used = np.unique(rf)
    assert len(used)==len(rv), "unused vertices"
    graph = coo_matrix((np.ones(len(edges)),(edges[:,0],edges[:,1])),shape=(len(rv),len(rv))).tocsr()
    assert connected_components(graph,directed=False,return_labels=False)==1, "multiple components"
    volume = float(np.einsum("ij,ij->i",rv[rf[:,0]],np.cross(rv[rf[:,1]],rv[rf[:,2]])).sum()/6)
    assert abs(volume)>1e-6
    # Original surface-to-repaired vertex distance is conservative; cap vertices
    # are not penalized for closing the intentional margin opening.
    p95=float(np.percentile(cKDTree(rv).query(v)[0],95))
    assert p95<=.3, "original surface vertex displacement exceeds 0.3 mm P95"

    return p95,abs(volume)

def compact_clean(v,f):
    # Quantize to actual storage precision before validating topology.
    v=np.asarray(v,np.float32).astype(np.float64)
    v,idx=np.unique(v,axis=0,return_inverse=True)
    f=idx[f]
    keep=(f[:,0]!=f[:,1])&(f[:,1]!=f[:,2])&(f[:,0]!=f[:,2])
    f=f[keep];f=f[area2(v,f)>1e-12]
    _,first=np.unique(np.sort(f,axis=1),axis=0,return_index=True)
    f=f[np.sort(first)]
    used,idx=np.unique(f,return_inverse=True)
    return v[used],idx.reshape(-1,3)

def retry(task):
    from sindre.utils3d import fix_mesh_by_sindrebind
    gi,source,dest=task
    with np.load(source,allow_pickle=False) as z:
        v=np.asarray(z["vertices"],np.float64);f=np.asarray(z["faces"],np.int64);margin=z["margin"].copy()
    rv,rf=compact_clean(v,f)
    messages=[]
    for attempt in range(1,4):
        rv,rf=fix_mesh_by_sindrebind(rv,rf,remove_small=True,fill_holes=True,clean=True,join_components=False)
        rv=rv.astype(np.float32).astype(np.float64)
        try:
            p95,volume=validate(v,rv,rf)
        except AssertionError as exc:
            messages.append(str(exc))
            rv,rf=compact_clean(rv,rf)
            if not len(rf):break
            continue
        tmp=dest.with_suffix(".tmp.npz")
        np.savez_compressed(tmp,vertices=rv.astype(np.float32),faces=rf,margin=margin)
        tmp.replace(dest)
        return {"group_index":gi,"attempt":attempt,"surface_vertex_p95_mm":p95,"volume_mm3":volume,"file":str(dest)}
    raise RuntimeError(" | ".join(messages))

def main():
    from tests.canonical_data_paths import get_manifest_path,resolve_project_path
    from sindre_bind.geometry.meshfix import mesh_fix
    from multiprocessing import get_context
    project=Path(os.environ["TF_PROJECT"])
    raw=get_manifest_path(project).read_bytes()
    sha=hashlib.sha256(raw).hexdigest()
    rows=sorted([r for r in json.loads(raw) if r["mode"]=="full"],key=lambda r:r["group"])
    assert len(rows)==220
    previous=project/"outputs/training/molar6_watertight_aux_v1"/sha[:16]/"inventory.json"
    inv=json.loads(previous.read_text())
    assert inv["manifest_sha256"]==sha and inv["open_targets_preserved"]
    rejected={int(x["group_index"]) for x in inv["errors"]}
    approved={int(x["group_index"]) for x in inv["results"]}
    assert not rejected&approved and rejected|approved==set(range(220))
    out=project/"outputs/training/molar6_watertight_retry_v2"/sha[:16]
    out.mkdir(parents=True,exist_ok=True)
    workers=min(int(os.environ.get("TF_CPU_WORKERS","8")),len(os.sched_getaffinity(0)),max(1,len(rejected)))
    print("MESHFIX_RETRY_START",len(rejected),"workers",workers,"previous_passed",len(approved),flush=True)
    jobs=[(i,resolve_project_path(project,rows[i]["path"]),out/f"{i:03d}.npz") for i in sorted(rejected)]
    results=[];errors=[]
    with ProcessPoolExecutor(max_workers=workers,mp_context=get_context("spawn")) as pool:
        futures={pool.submit(retry,j):j[0] for j in jobs}
        for fut in as_completed(futures):
            i=futures[fut]
            try:
                results.append(fut.result())
                print("MESHFIX_RETRY_OK",i,"completed",len(results),flush=True)
            except Exception as exc:
                errors.append({"group_index":i,"error":str(exc)})
                print("MESHFIX_RETRY_ERROR",i,type(exc).__name__,str(exc),flush=True)
    report={"manifest_sha256":sha,"previous_passed":len(approved),"retry_passed":len(results),
            "total_passed":len(approved)+len(results),"complete":not errors,"results":results,"errors":errors,
            "open_targets_preserved":True,"used_for_training":False}
    tmp=out/"inventory.tmp";tmp.write_text(json.dumps(report,indent=2));tmp.replace(out/"inventory.json")
    print("MESHFIX_RETRY_SUMMARY",report["total_passed"],"/220","errors",len(errors),flush=True)
    assert report["complete"],"remaining auxiliary repair failures"

if __name__=="__main__":
    main()
