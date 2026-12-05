"""Diagnostic only: local integer-program repair of true FDG connectivity.
Preserve existing coordinates and offsets. Never modify caches or weights.
"""
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix
from tests.run_wide_fdg_500 import MultiCaseExperiment
from tests.train_canonical_full_originals import DiskCases
from tests.prepare_canonical_full import POLICY
from tests.molar6_fdg_data import AUG_RUN
from tests.compare_wide_fdg_checkpoints import write_mesh
from diagnose_canonical_connections import stencil,candidates,decode,metrics,orient

def line_distance(p,line):
    delta=np.roll(line,-1,axis=0)-line
    norm=np.maximum((delta**2).sum(1),1e-12)
    out=[]
    for part in np.array_split(p,max(1,(len(p)+511)//512)):
        diff=part[:,None]-line[None]
        t=np.clip((diff*delta[None]).sum(2)/norm[None],0,1)
        out.extend(np.sqrt(((diff-t[:,:,None]*delta[None])**2).sum(2).min(1)))
    return np.asarray(out)

def solve(exp,coords,offsets,flags,cycles,frame):
    from sindre.utils3d.sindremesh import SindreMesh
    old,orphan=candidates(coords,flags,cycles)
    assert orphan==0,"GT has orphan flags"
    possible,_=candidates(coords,np.ones_like(flags,bool),cycles)
    old_keys={(i,a) for i,a,_,_ in old}
    old_inc=Counter(e for _,_,_,edges in old for e in edges)
    v=((coords+offsets)/exp.mc.resolution-.5)*float(frame["scale_mm"])+np.asarray(frame["center_mm"])
    line=exp.sample["margin_line"].numpy()
    be=[e for e,n in old_inc.items() if n==1]
    near=line_distance(v[np.asarray(be)].mean(1),line) if be else []
    defects={e for e,n in old_inc.items() if n>2}
    defects.update(e for e,d in zip(be,near) if d>.3)
    if not defects:return flags.copy(),{"status":"no_defects"}
    region={i for e in defects for i in e}
    # Expand twice, allowing new local faces across existing active cells.
    for _ in range(2):
        previous=region.copy()
        region.update(i for _,_,q,_ in possible if any(j in previous for j in q) for i in q)
    active=[p for p in possible if any(i in region for i in p[2])]
    new=[p for p in active if p[:2] not in old_keys]
    # New faces must lie near the actual design crown, training-label repair only.
    ref=SindreMesh([exp.ref_v,exp.ref_f])
    keep_new=set()
    if new:
        q=np.asarray([p[2] for p in new])
        pts=v[q]
        probes=np.concatenate((pts.mean(1)[:,None],(pts+np.roll(pts,-1,axis=1))*.5),axis=1)
        _,dist=ref.get_closest_point(probes.reshape(-1,3),method="meshlib",return_distance=True)
        for p,d in zip(new,np.asarray(dist).reshape(-1,5).max(1)):
            if d<=.15:keep_new.add(p[:2])
    variable=[p for p in active if p[:2] in old_keys or p[:2] in keep_new]
    keys={p[:2] for p in variable}
    fixed=[p for p in old if p[:2] not in keys]
    fixed_inc=Counter(e for _,_,_,es in fixed for e in es)
    var_inc=defaultdict(list)
    for j,(_,_,_,es) in enumerate(variable):
        for e in es:var_inc[e].append(j)
    assert all(n<=2 for e,n in fixed_inc.items() if e not in var_inc)
    edges=list(var_inc);m=len(variable);n=len(edges)
    if not m:return flags.copy(),{"status":"no_variables"}
    # Each edge incidence is 0,1,2. y=interior edge, b=boundary edge.
    # sum(selected incident quads)+fixed_inc=2*y+b; y+b<=1.
    # Penalize off-margin boundary strongly, keep original quads where possible.
    mids=v[np.asarray(edges)].mean(1)
    margin_distance=line_distance(mids,line)
    cost=np.zeros(m+2*n,np.float64)
    cost[:m]=[-1. if p[:2] in old_keys else 1.5 for p in variable]
    cost[m+n:]=np.where(margin_distance>.3,4.,.1)
    rr=[];cc=[];dd=[];lo=[];hi=[]
    for i,e in enumerate(edges):
        for j in var_inc[e]:rr.append(i);cc.append(j);dd.append(1.)
        rr.extend((i,i));cc.extend((m+i,m+n+i));dd.extend((-2.,-1.))
        lo.append(-fixed_inc[e]);hi.append(-fixed_inc[e])
    for i in range(n):
        rr.extend((n+i,n+i));cc.extend((m+i,m+n+i));dd.extend((1.,1.))
        lo.append(0.);hi.append(1.)
    mat=coo_matrix((dd,(rr,cc)),shape=(2*n,m+2*n)).tocsc()
    result=milp(cost,integrality=np.ones(m+2*n),bounds=Bounds(0.,1.),
                constraints=LinearConstraint(mat,np.asarray(lo),np.asarray(hi)),
                options={"time_limit":20.,"mip_rel_gap":.01})
    detail={"status":int(result.status),"message":str(result.message),"defect_edges":len(defects),
            "candidate_quads":m,"candidate_new":len(keep_new)}
    if result.x is None:return flags.copy(),{**detail,"accepted_solution":False}
    x=np.rint(result.x).astype(np.int64)
    residual=mat@x
    if np.any(residual<np.asarray(lo)-1e-6) or np.any(residual>np.asarray(hi)+1e-6):
        return flags.copy(),{**detail,"accepted_solution":False,"reason":"infeasible integer incumbent"}
    out=np.zeros_like(flags,bool)
    for i,a,_,_ in fixed:out[i,a]=True
    for p,t in zip(variable,x[:m]):
        if t:out[p[0],p[1]]=True
    detail.update(accepted_solution=True,added=int((out&~flags).sum()),removed=int((flags&~out).sum()))
    return out,detail

def main():
    project=Path(os.environ["TF_PROJECT"])
    out=Path(os.environ["TF_RESULTS"])/"canonical_oracle_repair"
    exp=MultiCaseExperiment(project,Path(os.environ["TF_DB"]),out)
    manifest=project/"outputs/regression/runs"/AUG_RUN/"molar6/augmented_manifest.json"
    digest=hashlib.sha256(manifest.read_bytes()).hexdigest()
    inv=json.loads((project/"outputs/training/molar6_canonical_original_cache_v1"/digest[:16]/"inventory.json").read_text())
    assert inv["complete"] and inv["policy"]==POLICY and inv["manifest_sha256"]==digest
    entries=[e for e in inv["entries"] if e["split"]=="holdout"]
    assert len(entries)==20
    cases=DiskCases(inv["entries"],POLICY,digest)
    cycles=stencil(exp)
    rows=[]
    def save(complete=False):
        p=out/"repair.json";tmp=p.with_suffix(".tmp")
        tmp.write_text(json.dumps({"complete":complete,"cases":rows},ensure_ascii=False,indent=2,allow_nan=False));tmp.replace(p)
    with torch.no_grad():
        for e in entries:
            case=cases[e["group_index"]];exp.activate(case)
            name=f"{e['fdi']}_{e['group_index']:03d}"
            d=out/name;d.mkdir()
            center,scale=exp.converter.get_condition_frame(exp.sample["margin_line"].numpy())
            frame={"center_mm":center,"scale_mm":scale,"resolution":exp.mc.resolution}
            coords=exp.gt.cpu().numpy();offsets=exp.offsets.cpu().numpy();flags=exp.flags.cpu().numpy().astype(bool)
            v,f=decode(exp,coords,offsets,flags,frame);raw=metrics(exp,v,f)
            write_mesh(d,"reference",case["vertices"],case["faces"])
            write_mesh(d,"raw",v.cpu().numpy(),f.cpu().numpy())
            fixed,detail=solve(exp,coords,offsets,flags,cycles,frame)
            v,f=decode(exp,coords,offsets,fixed,frame)
            ff,flipped,unresolved=orient(f.cpu().numpy())
            f=torch.as_tensor(ff,device=v.device)
            repair=metrics(exp,v,f)
            write_mesh(d,"repaired",v.cpu().numpy(),ff)
            np.savez_compressed(d/"candidate_flags.npz",coords=coords,offsets=offsets,intersected=fixed)
            gate=bool(repair.get("decoded") and repair.get("components")==1 and repair.get("nonmanifold")==0
                      and repair.get("off_margin_boundary",1e9)<=raw["off_margin_boundary"]
                      and repair.get("surface_p95_mm",1e9)<=.05
                      and repair.get("margin_to_surface_max_mm",1e9)<=raw["margin_to_surface_max_mm"]+.03
                      and unresolved==0)
            row={"case":name,"raw":raw,"repair":repair,"solver":detail,"flipped":flipped,
                 "unresolved":unresolved,"gate":gate}
            rows.append(row);save()
            print(json.dumps({"event":"oracle_repair_case",**row},ensure_ascii=False,allow_nan=False),flush=True)
    summary={}
    for variant in ("raw","repair"):
        summary[variant]={k:float(np.mean([x[variant][k] for x in rows if k in x[variant]])) for k in
            ("nonmanifold","boundary","off_margin_boundary","components","surface_p95_mm","margin_to_surface_max_mm","winding_conflicts")
            if any(k in x[variant] for x in rows)}
        summary[variant]["topology_pass"]=sum(bool(x[variant].get("topology_pass")) for x in rows)
    save(True)
    print(json.dumps({"event":"oracle_repair_complete","directory":str(out),"gate_pass":sum(x["gate"] for x in rows),
                      "cases":len(rows),"summary":summary},ensure_ascii=False,allow_nan=False),flush=True)

if __name__=="__main__":main()
