"""仅验收已导出的原始网格。CPU点到三角面距离，无修复、无配准、无重新推理。"""
import json
import os
from pathlib import Path
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
from tests.pilot_v4_d_watertight import closed_quality


def read_ply(path):
    # 与本仓库 write_ply 的二进制三角面格式严格对应，保留原始拓扑。
    with path.open("rb") as stream:
        header = []
        while True:
            line = stream.readline()
            assert line, "incomplete PLY header"
            header.append(line.decode("ascii").strip())
            if header[-1] == "end_header":
                break
        assert "format binary_little_endian 1.0" in header
        nv = int(next(x.split()[-1] for x in header if x.startswith("element vertex ")))
        nf = int(next(x.split()[-1] for x in header if x.startswith("element face ")))
        assert header[3:6] == ["property float x", "property float y", "property float z"]
        v = np.fromfile(stream, dtype="<f4", count=nv*3).reshape(nv,3)
        f = np.fromfile(stream, dtype=[("n","u1"),("v","<i4",(3,))], count=nf)
        assert nv and nf and len(f)==nf and (f["n"]==3).all() and not stream.read(1)
        f = f["v"].copy()
    assert np.isfinite(v).all() and f.min()>=0 and f.max()<len(v)
    return v, f


def scene(v,f):
    # Open3D CPU BVH supports unsigned triangle-soup distances, including
    # nonmanifold open surfaces. No face deletion or topology repair.
    mesh = o3d.t.geometry.TriangleMesh(o3d.core.Tensor(v), o3d.core.Tensor(f.astype(np.int32)))
    s = o3d.t.geometry.RaycastingScene(nthreads=2)
    s.add_triangles(mesh)
    return s


def distance(s,p):
    d=s.compute_distance(o3d.core.Tensor(np.ascontiguousarray(p,dtype=np.float32)),nthreads=2).numpy()
    assert np.isfinite(d).all() and (d>=0).all()
    return d


def samples(v,f,seed):
    # 面积均匀采样，避免不同网格顶点密度导致均值偏差。
    rng=np.random.default_rng(seed)
    tri=v[f].astype(np.float64)
    area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
    assert area.sum()>0
    tri=tri[rng.choice(len(f),size=20000,p=area/area.sum())]
    u=rng.random((20000,2))
    u[u.sum(axis=1)>1]=1-u[u.sum(axis=1)>1]
    return (tri[:,0]+u[:,0,None]*(tri[:,1]-tri[:,0])+u[:,1,None]*(tri[:,2]-tri[:,0])).astype(np.float32)


def segments(a,b):
    # 颈缘/边界按 <=0.01 mm 采样，保留开放边界。
    n=np.maximum(1,np.ceil(np.linalg.norm(b-a,axis=1)/.01).astype(int))
    return np.concatenate([x+(y-x)*np.linspace(0,1,int(k)+1)[:,None] for x,y,k in zip(a,b,n)])


def stats(d):
    return {"mean_mm":float(np.mean(d)),"p95_mm":float(np.quantile(d,.95)),"max_mm":float(np.max(d))}


def audit(v,f,m,dv,df):
    ref,dec=scene(v,f),scene(dv,df)
    a=distance(dec,samples(v,f,20261207))
    b=distance(ref,samples(dv,df,20261208))
    # 最大值额外包含所有顶点，仍只是采样最大值（真实 Hausdorff 距离的下界），不是精确 Hausdorff。
    av=distance(dec,v)
    bv=distance(ref,dv)
    curve=segments(m,np.roll(m,-1,axis=0))
    md=distance(dec,curve)
    edges=np.sort(np.concatenate([df[:,[0,1]],df[:,[1,2]],df[:,[2,0]]]),axis=1)
    unique,cnt=np.unique(edges,axis=0,return_counts=True)
    boundary=unique[cnt==1]
    boundary_metrics=None
    if len(boundary):
        bp=segments(dv[boundary[:,0]],dv[boundary[:,1]])
        boundary_metrics={"boundary_to_margin":stats(cKDTree(curve).query(bp)[0]),
                          "margin_to_boundary":stats(cKDTree(bp).query(curve)[0])}
    q=closed_quality(dv,df)
    q0=closed_quality(v,f)
    # 顶点、面片数量不要求一致。原始开口冠不要求水密。
    return {"reference_to_decoded":stats(a),"decoded_to_reference":stats(b),
            "surface_mean_mm":float((a.mean()+b.mean())/2),
            "surface_p95_mm":float(max(np.quantile(a,.95),np.quantile(b,.95))),
            "surface_sample_max_mm":float(max(a.max(),b.max(),av.max(),bv.max())),
            "margin_to_surface":stats(md),"boundary":boundary_metrics,"topology":q,"reference_topology":q0}


def main():
    source=Path(os.environ["TF_INFERENCE"])
    out=Path(os.environ["TF_RESULTS"])
    out.mkdir(parents=True,exist_ok=False)
    original=json.loads((source/"summary.json").read_text())
    assert original["complete"] and original["cases"]==20 and original["models"]["Native"]["step"]==5005
    cases=sorted(p for p in source.glob("case_*") if p.is_dir())
    assert len(cases)==20
    report={"checkpoint_step":5005,"method":"CPU raw triangle BVH; 20000 area-uniform points/direction; max includes all vertices; boundary/line <=0.01mm sampled","cases":[],"errors":[],"complete":False}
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
            print("NATIVE_GEOMETRY_CASE",json.dumps({k:v for k,v in item.items() if k!="folder"},allow_nan=False),flush=True)
        except Exception as exc:
            report["errors"].append({"case":i,"type":type(exc).__name__,"error":str(exc)})
            print("NATIVE_GEOMETRY_ERROR",i,type(exc).__name__,str(exc),flush=True)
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
    save()
    print("NATIVE_GEOMETRY_SUMMARY",json.dumps({"complete":report["complete"],"summary":report.get("summary"),"errors":report["errors"]},allow_nan=False),flush=True)
    assert report["complete"]


if __name__=="__main__":
    main()
