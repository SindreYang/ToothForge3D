"""Direct deformation of independently supplied open crowns. Research only, no AI training.
Fit uses template, FDI and input margin; reference meshes are loaded only after selection.
"""
import os
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
from sindre.utils3d.sindremesh import SindreMesh
from src.utils import CrownFDG, FDGConfig
from tests.finetune_fdg_pilot import Pilot
from tests.molar6_fdg_data import load_molar6_case
from tests.compare_wide_fdg_checkpoints import write_mesh, write_ply

def boundary_loop(v,f):
    edges=np.sort(np.concatenate((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]])),axis=1)
    e,n=np.unique(edges,axis=0,return_counts=True)
    if (n>2).any():raise ValueError("nonmanifold template")
    b=e[n==1]
    adj={}
    for i,j in b:
        adj.setdefault(int(i),[]).append(int(j))
        adj.setdefault(int(j),[]).append(int(i))
    if not adj or any(len(x)!=2 for x in adj.values()):raise ValueError("invalid boundary")
    start=min(adj);loop=[start];previous=-1;cur=start
    while True:
        nxt=next(x for x in adj[cur] if x!=previous)
        if nxt==start:break
        if nxt in loop:raise ValueError("boundary repeats")
        loop.append(nxt);previous,cur=cur,nxt
    if len(loop)!=len(adj):raise ValueError("multiple loops")
    return np.asarray(loop),e

def parameter(line):
    length=np.linalg.norm(np.roll(line,-1,axis=0)-line,axis=1)
    if (length<=1e-10).any():raise ValueError("degenerate margin segment")
    return np.r_[0,np.cumsum(length[:-1])]/length.sum()

def sample(line,u):
    t=parameter(line)
    return np.stack([np.interp(np.mod(u,1),np.r_[t,1.],np.r_[line[:,j],line[0,j]]) for j in range(3)],axis=1)

def frame(line,v):
    center=line.mean(0)
    _,_,vh=np.linalg.svd(line-center,full_matrices=False)
    z=vh[-1]
    if (v.mean(0)-center)@z<0:z=-z
    x=vh[0];y=np.cross(z,x)
    return center,np.column_stack((x,y,z))

def distance_to_curve(points,line):
    result=[]
    for p in np.array_split(points,max(1,(len(points)+511)//512)):
        d=np.roll(line,-1,axis=0)-line
        a=p[:,None]-line[None]
        u=np.clip((a*d[None]).sum(-1)/np.maximum((d*d).sum(-1),1e-12)[None],0,1)
        result.append(np.sqrt(((a-u[...,None]*d[None])**2).sum(-1).min(1)))
    return np.concatenate(result)

def align(v,boundary,margin):
    # Source crown side determines its +Z; never use a target design crown.
    line=v[boundary]
    origin,axes=frame(line,v)
    vv=(v-origin)@axes
    ll=vv[boundary]
    uu=parameter(ll)
    # Target coordinate convention: MD/BL/occlusal height, +Z outward.
    target_center=margin.mean(0)
    t=np.arange(128)/128
    src=sample(ll,t)
    src_mean=src.mean(0)
    sc=src-src_mean
    candidates=[]
    for sign in (1,-1):
        for phase in t:
            dst=sample(margin,phase+sign*t)
            dc=dst-dst.mean(0)
            u,_,vt=np.linalg.svd(sc[:,:2].T@dc[:,:2])
            fix=np.eye(2);fix[-1,-1]=np.linalg.det(u@vt)
            rot=u@fix@vt
            xy=sc[:,:2]@rot
            scale=np.clip((xy*dc[:,:2]).sum()/max((xy*xy).sum(),1e-8),.65,1.55)
            # Uniform and mildly anisotropic variants. Z scale tied to XY only.
            for anis in (False,True):
                scales=np.full(2,scale)
                if anis:scales=np.clip((xy*dc[:,:2]).sum(0)/np.maximum((xy*xy).sum(0),1e-8),.7,1.45)
                q=np.column_stack((xy*scales,sc[:,2]*np.sqrt(scales.prod())))+dst.mean(0)
                err=np.sqrt(((q-dst)**2).sum(-1).mean())
                objective=err+.12*np.linalg.norm(np.log(scales))
                candidates.append((float(objective),float(err),sign,float(phase),rot,scales,dst.mean(0)))
    candidates.sort(key=lambda x:x[0])
    # Keep distinct phases and orientations; do not rank on reference accuracy.
    selected=[]
    for c in candidates:
        if any(c[2]==p[2] and abs((c[3]-p[3]+.5)%1-.5)<.08 for p in selected):continue
        selected.append(c)
        if len(selected)==6:break
    for obj,err,sign,phase,rot,scale,translation in selected:
        a=vv-src_mean
        rigid=np.column_stack((a[:,:2]@rot*scale,a[:,2]*np.sqrt(scale.prod())))+translation
        goal=sample(margin,phase+sign*uu)
        yield rigid,goal,{"alignment_score":obj,"initial_margin_rms_mm":err,"phase":phase,"direction":sign,"xy_scale":scale.tolist()}

def deform(v,edges,boundary,goal,strength):
    # Screened harmonic displacement preserves cusp shape away from the margin.
    n=len(v);i,j=edges.T
    weight=1/np.maximum(np.linalg.norm(v[i]-v[j],axis=1),.05)
    A=coo_matrix((np.r_[weight,weight],(np.r_[i,j],np.r_[j,i])),shape=(n,n)).tocsr()
    degree=np.asarray(A.sum(1)).ravel()
    L=diags(degree)-A
    # Screening in graph units, stronger toward occlusal surface.
    h=np.clip((v[:,2]-v[boundary,2].mean())/max(np.ptp(v[:,2]),1e-6),0,1)
    L=L+diags(degree*strength*(.1+h*h))
    interior=np.setdiff1d(np.arange(n),boundary)
    d=np.zeros_like(v);d[boundary]=goal-v[boundary]
    d[interior]=spsolve(L[interior][:,interior],-L[interior][:,boundary]@d[boundary])
    return v+d

def quality(v,f):
    try:return True,CrownFDG.get_mesh_quality(v,f)
    except (ValueError,RuntimeError) as exc:return False,{"error":str(exc)}

def main():
    project=Path(os.environ["TF_PROJECT"])
    out=Path(os.environ["TF_RESULTS"])/"template_geometric_pilot"
    out.mkdir(parents=True,exist_ok=True)
    source=project/"outputs/regression/runs/46363372154-1/template_validation"
    info=json.loads((source/"report.json").read_text())
    exp=Pilot(project,Path(os.environ["TF_DB"]),out)
    _,hold=exp.get_bank()
    templates={}
    for fdi in (16,26,36,46):
        row=next(x for x in info["results"] if x["fdi"]==fdi)
        assert row["source_topology_pass"]
        mesh=SindreMesh(str(source/f"fdi_{fdi}_reference.ply"))
        v=np.asarray(mesh.vertices,dtype=np.float64);f=np.asarray(mesh.faces,dtype=np.int64)
        good,q=quality(v,f)
        if not good:raise RuntimeError(f"template {fdi}: {q}")
        b,e=boundary_loop(v,f)
        templates[fdi]=(v,f,b,e)
    report={"event":"template_geometric_pilot","source":str(source),"reference_used_for_fit":False,"research_only":True,
            "case_count":len(hold),"cases":[],"complete":False}
    def save():
        tmp=out/"report.tmp"
        tmp.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))
        tmp.replace(out/"report.json")
    print(json.dumps({"event":"template_geometric_preflight","templates":sorted(templates),"holdout":len(hold),"train":False}),flush=True)
    for entry in hold:
        started=perf_counter()
        fdi=entry["fdi"];v,f,b,edges=templates[fdi]
        data=load_molar6_case(exp,entry,evaluation=False)["sample"]
        margin=data["margin_line"].numpy().astype(np.float64)
        scan=data["jaw_points"].numpy()
        d=out/f"{fdi}_{entry['group_index']:03d}";d.mkdir(exist_ok=True)
        write_ply(d/"input_margin.ply",margin)
        write_ply(d/"input_scan.ply",scan)
        selected=None;trials=[]
        for k,(rigid,goal,meta) in enumerate(align(v,b,margin)):
            for strength in (.025,.1):
                deformed=deform(rigid,edges,b,goal,strength)
                if not np.isfinite(deformed).all():continue
                valid,detail=quality(deformed,f)
                lengths=np.linalg.norm(rigid[edges[:,0]]-rigid[edges[:,1]],axis=1)
                newlen=np.linalg.norm(deformed[edges[:,0]]-deformed[edges[:,1]],axis=1)
                stretch=np.maximum(newlen/np.maximum(lengths,1e-9),lengths/np.maximum(newlen,1e-9))
                boundary_error=distance_to_curve(deformed[b],margin)
                reverse_error=distance_to_curve(sample(margin,np.arange(512)/512),deformed[b])
                disp=np.linalg.norm(deformed-rigid,axis=1)
                score=meta["alignment_score"]+.2*float(np.quantile(stretch,.95)-1)+.2*float(reverse_error.max())
                row={**meta,"candidate":k,"strength":strength,"topology_pass":valid,"quality":detail,
                     "boundary_to_margin_max_mm":float(boundary_error.max()),"margin_to_boundary_max_mm":float(reverse_error.max()),
                     "stretch_p95":float(np.quantile(stretch,.95)),"max_displacement_mm":float(disp.max()),"score":float(score)}
                trials.append(row)
                key=(not valid,score)
                if selected is None or key<selected[0]:selected=(key,rigid,deformed,row)
        if selected is None:raise RuntimeError("all candidates invalid")
        _,rigid,pred,chosen=selected
        write_mesh(d,"aligned_template",rigid,f)
        write_mesh(d,"deformed_review",pred,f)
        # Reference is read only after the candidate has been selected by input and quality.
        with np.load(entry["original_path"],allow_pickle=False) as z:
            refv,reff=z["vertices"].copy(),z["faces"].copy()
        write_mesh(d,"reference",refv,reff)
        conv=CrownFDG(FDGConfig(resolution=128))
        metrics={}
        for name,vertices in (("aligned",rigid),("deformed",pred)):
            try:
                metrics[name]=conv.get_roundtrip_geometry(refv,reff,margin,torch.as_tensor(vertices,device="cuda",dtype=torch.float32),torch.as_tensor(f,device="cuda",dtype=torch.long))
            except (ValueError,RuntimeError) as exc:
                if isinstance(exc,torch.cuda.OutOfMemoryError):raise
                metrics[name]={"error":str(exc)}
        # Unlabelled scan is preparation/neighbor mixture: proximity is not collision proof.
        if bool(data["jaw_present"]):
            distances=cKDTree(scan[:,:3]).query(pred,k=1)[0]
            scan_proximity=float(np.mean(distances<.15))
        else:scan_proximity=None
        row={"fdi":fdi,"group_index":entry["group_index"],"chosen":chosen,"trials":trials,
             "metrics":metrics,"scan_vertex_fraction_within_0_15mm":scan_proximity,
             "review_gate":bool(chosen["topology_pass"] and chosen["margin_to_boundary_max_mm"]<=.15 and chosen["stretch_p95"]<=2),
             "seconds":perf_counter()-started}
        report["cases"].append(row);save()
        print(json.dumps({"event":"template_geometric_case",**{k:x for k,x in row.items() if k!="trials"}},ensure_ascii=False,allow_nan=False),flush=True)
    rows=report["cases"]
    summary={"cases":len(rows),"topology_pass":sum(r["chosen"]["topology_pass"] for r in rows),
             "review_gate_pass":sum(r["review_gate"] for r in rows),
             "mean_margin_max_mm":float(np.mean([r["chosen"]["margin_to_boundary_max_mm"] for r in rows])),
             "mean_stretch_p95":float(np.mean([r["chosen"]["stretch_p95"] for r in rows]))}
    for name in ("aligned","deformed"):
        vals=[r["metrics"][name]["surface_p95_mm"] for r in rows if "surface_p95_mm" in r["metrics"][name]]
        summary[name+"_surface_p95_mm"]=float(np.mean(vals)) if vals else None
        summary[name+"_evaluated"]=len(vals)
    report.update(complete=True,summary=summary);save()
    print(json.dumps({"event":"template_geometric_complete","directory":str(out),**summary}),flush=True)

if __name__=="__main__":main()
