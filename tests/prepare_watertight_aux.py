"""Build independent watertight references; never replace the open FDG target."""
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from pathlib import Path
import numpy as np

def repair(task):
    from scipy.spatial import cKDTree
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from sindre.utils3d import fix_mesh_by_sindrebind
    source, dest, gi = task
    with np.load(source, allow_pickle=False) as z:
        v = np.asarray(z["vertices"], np.float64)
        f = np.asarray(z["faces"], np.int64)
        margin = np.asarray(z["margin"], np.float32)
    rv, rf = fix_mesh_by_sindrebind(v, f, remove_small=True, fill_holes=True,
                                    clean=True, join_components=False)
    assert np.isfinite(rv).all() and len(rv) and len(rf)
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
    tmp=dest.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,vertices=rv.astype(np.float32),faces=rf,margin=margin)
    tmp.replace(dest)
    return {"group_index":gi,"vertices":len(rv),"faces":len(rf),"surface_vertex_p95_mm":p95,"volume_mm3":abs(volume)}

def main():
    from tests.canonical_data_paths import get_manifest_path,resolve_project_path
    from sindre.utils3d import fix_mesh_by_sindrebind
    import sindre
    project=Path(os.environ["TF_PROJECT"])
    raw=get_manifest_path(project).read_bytes()
    sha=hashlib.sha256(raw).hexdigest()
    rows=sorted([r for r in json.loads(raw) if r["mode"]=="full"],key=lambda r:r["group"])
    assert len(rows)==220 and Counter(r["split"] for r in rows)=={"train":200,"val":20}
    out=project/"outputs/training/molar6_watertight_aux_v1"/sha[:16]
    out.mkdir(parents=True,exist_ok=True)
    print("MESHFIX_BACKEND",sindre.__file__,fix_mesh_by_sindrebind.__module__,flush=True)
    jobs=[(resolve_project_path(project,r["path"]),out/f"{i:03d}.npz",i) for i,r in enumerate(rows)]
    results=[];errors=[]
    import multiprocessing as mp
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context("spawn")) as pool:
        futures=[pool.submit(repair,j) for j in jobs]
        for i,future in enumerate(futures):
            try:
                result=future.result()
                results.append(result)
                if len(results)%20==0:print("MESHFIX_PROGRESS",len(results),"/220",flush=True)
            except Exception as exc:
                errors.append({"group_index":i,"error":str(exc)})
                print("MESHFIX_ERROR",i,type(exc).__name__,str(exc),flush=True)
    report={"manifest_sha256":sha,"complete":len(results)==220 and not errors,"closed_reference_only":True,
            "open_targets_preserved":True,"results":results,"errors":errors}
    tmp=out/"inventory.tmp";tmp.write_text(json.dumps(report,indent=2));tmp.replace(out/"inventory.json")
    print("MESHFIX_SUMMARY",len(results),"/220","errors",len(errors),flush=True)
    assert report["complete"], "watertight auxiliary reference gate failed"

if __name__=="__main__":
    main()
