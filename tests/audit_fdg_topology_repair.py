"""只读拓扑专项：保留原始三角形几何，独立记录新增边界，不修改训练。"""
import json
import os
from collections import deque
from pathlib import Path
import numpy as np
import torch
from cumesh import CuMesh
from tests.audit_native_exported_geometry import read_ply, audit
from tests.audit_trellis_shape_vae import write_ply
from tests.pilot_v4_d_watertight import closed_quality
from tests.prepare_v4_full50_cache import save_json


def orient(f):
    # 仅在恰好两面共享的边上约束绕序；非流形边留给拆分专项。
    f=f.copy()
    edges=np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]])
    _,inv,cnt=np.unique(np.sort(edges,axis=1),axis=0,return_inverse=True,return_counts=True)
    order=np.argsort(inv,kind="stable")
    start=np.cumsum(cnt)-cnt
    a=order[start[cnt==2]]
    b=order[start[cnt==2]+1]
    same=(edges[a,0]<edges[a,1])==(edges[b,0]<edges[b,1])
    adj=[[] for _ in f]
    for i,j,flip in zip(a%len(f),b%len(f),same):
        adj[i].append((j,int(flip)))
        adj[j].append((i,int(flip)))
    state=np.full(len(f),-1,dtype=np.int8)
    conflicts=0
    for i in range(len(f)):
        if state[i]>=0:
            continue
        state[i]=0
        queue=deque([i])
        while queue:
            u=queue.popleft()
            for v,flip in adj[u]:
                want=int(state[u])^flip
                if state[v]<0:
                    state[v]=want
                    queue.append(v)
                elif state[v]!=want:
                    conflicts+=1
    f[state==1]=f[state==1][:,[0,2,1]]
    return f,conflicts//2


def canonical_triangles(v,f):
    # 逐三角形排序坐标，再排序三角形全集，验证坐标和面片多重集完全不变。
    t=v[f]
    idx=np.lexsort((t[:,:,2],t[:,:,1],t[:,:,0]),axis=1)
    t=np.take_along_axis(t,idx[:,:,None],axis=1).reshape(-1,9)
    return t[np.lexsort(t.T[::-1])]


def split(v,f):
    obj=CuMesh()
    obj.init(torch.as_tensor(v,device="cuda",dtype=torch.float32).contiguous(),
             torch.as_tensor(f,device="cuda",dtype=torch.int32).contiguous())
    obj.repair_non_manifold_edges()
    a,b=obj.read()
    return a.cpu().numpy(),b.cpu().numpy()


def verify(v,f,a,b):
    assert len(b)==len(f),"triangle count changed"
    assert np.array_equal(canonical_triangles(v,f),canonical_triangles(a,b)),"triangle geometry changed"


def main():
    assert torch.cuda.device_count()==1 and "L40S" in torch.cuda.get_device_name(0)
    torch.cuda.set_per_process_memory_fraction(.08,0)
    root=Path(os.environ["TF_INFERENCE"])
    oracle=root/"fdg-oracle-47790498619-1"
    assert json.loads((oracle/"report.json").read_text())["complete"]
    out=Path(os.environ["TF_RESULTS"])
    out.mkdir(parents=True,exist_ok=False)
    report={"rows":[],"errors":[],"complete":False}
    cases=sorted(p for p in root.glob("case_*") if p.is_dir())
    assert len(cases)==20
    for i,folder in enumerate(cases,1):
        rv,rf=read_ply(folder/"reference.ply")
        margin=np.load(folder/"margin.npy",allow_pickle=False)
        dest=out/folder.name
        dest.mkdir()
        for model,path in (("oracle",oracle/folder.name/"fdg_oracle.ply"),("native",folder/"native_vae.ply")):
            try:
                assert torch.cuda.mem_get_info()[0]>=8*1024**3
                v,f=read_ply(path)
                raw=closed_quality(v,f)
                of,conflicts=orient(f)
                verify(v,f,v,of)
                oriented=closed_quality(v,of)
                oriented["constraint_conflicts"]=conflicts
                write_ply(dest/f"{model}_oriented.ply",v,of)
                item={"case":i,"model":model,"raw":raw,"oriented":oriented}
                try:
                    sv,sf=split(v,of)
                    verify(v,f,sv,sf)
                    sf,conflicts=orient(sf)
                    verify(v,f,sv,sf)
                    result=audit(rv,rf,margin,sv,sf)
                    result["topology"]["constraint_conflicts"]=conflicts
                    item["split_oriented"]=result
                    write_ply(dest/f"{model}_split_oriented.ply",sv,sf)
                except Exception as exc:
                    item["split_rejected"]=str(exc)
                report["rows"].append(item)
                print("FDG_REPAIR_CASE",json.dumps(item,allow_nan=False),flush=True)
            except Exception as exc:
                report["errors"].append({"case":i,"model":model,"error":str(exc)})
                print("FDG_REPAIR_ERROR",i,model,type(exc).__name__,str(exc),flush=True)
            save_json(out/"report.json",report)
    report["summary"]={}
    for model in ("oracle","native"):
        rs=[x for x in report["rows"] if x["model"]==model]
        s={}
        for name in ("raw","oriented","split_oriented"):
            qs=[x[name] if name!="split_oriented" else x[name]["topology"] for x in rs if name in x]
            if qs:
                s[name]={"cases":len(qs),"zero_nonmanifold":sum(q["nonmanifold_edges"]==0 for q in qs),
                         "zero_orientation_conflicts":sum(q["orientation_conflicts"]==0 for q in qs),
                         "single_component":sum(q["components"]==1 for q in qs),
                         **{k+"_mean":float(np.mean([q[k] for q in qs])) for k in ("nonmanifold_edges","orientation_conflicts","boundary_edges","components","degenerate_faces","largest_area_fraction")}}
        s["split_rejected"]=sum("split_rejected" in x for x in rs)
        report["summary"][model]=s
    report["complete"]=len(report["rows"])==40 and not report["errors"]
    save_json(out/"report.json",report)
    print("FDG_REPAIR_SUMMARY",json.dumps({k:v for k,v in report.items() if k!="rows"},allow_nan=False),flush=True)
    assert report["complete"]


if __name__=="__main__":
    main()
