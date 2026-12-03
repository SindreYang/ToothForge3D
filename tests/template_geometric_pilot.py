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
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from sindre.utils3d.sindremesh import SindreMesh
from src.utils import CrownFDG, FDGConfig
from tests.finetune_fdg_pilot import Pilot
from tests.molar6_fdg_data import load_molar6_case, AUG_RUN, SOURCE
from sindre.lmdb import Reader
from process.process import normalize_record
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

def get_scan_geometry(raw,entry,margin):
    """Recover observable scan geometry in the original cached local frame."""
    raw=normalize_record(raw)
    mesh=raw["current_mesh"]
    v=np.asarray(mesh["vertices"],np.float64)
    labels=np.asarray(mesh.get("vertex_labels",np.full(len(v),-1)),np.int64).reshape(-1)
    table=mesh.get("fdi")
    if table is not None and len(labels) and labels.min()>=0:
        table=np.asarray(table,np.int64).reshape(-1)
        if labels.max()<len(table):labels=table[labels]
    with np.load(entry["original_path"],allow_pickle=False) as cached:
        transform=np.asarray(cached["world_to_local"],np.float64)
        shift=np.asarray(cached["center"],np.float64)
    local=v@transform[:3,:3].T+transform[:3,3]-shift
    fdi=entry["fdi"]
    prep=local[labels==2000+fdi]
    neighbors={t:local[labels==t] for t in (fdi-1,fdi+1)}
    center=margin.mean(0)
    direction=np.median(prep-center,axis=0) if len(prep)>=20 else np.zeros(3)
    n=np.linalg.norm(direction)
    axis=direction/n if n>.35 else None
    return {"prep":prep,"neighbors":neighbors,"axis":axis}

def align(v,boundary,margin,geometry):
    origin,axes=frame(v[boundary],v)
    vv=(v-origin)@axes;ll=vv[boundary];uu=parameter(ll)
    target_center=margin.mean(0)
    _,_,vh=np.linalg.svd(margin-target_center,full_matrices=False)
    normal=vh[-1]
    prep=geometry["prep"];axis=geometry["axis"]
    if axis is None:
        votes=[float(np.median((p-target_center)@normal)) for p in geometry["neighbors"].values() if len(p)>=20]
        vote=float(np.median(votes)) if votes else 0.
        confidence="neighbor_median" if abs(vote)>.8 else "unresolved"
        preferred=normal*(1 if vote>=0 else -1) if confidence!="unresolved" else np.array([0.,0.,1.])
    else:
        vote=float(axis@normal)
        confidence="preparation" if abs(vote)>.35 else "preparation_tilted"
        preferred=axis
    if normal@preferred<0:normal=-normal
    for polarity in (1,-1):
        z=normal*polarity;x=vh[0];y=np.cross(z,x)
        target_axes=np.column_stack((x,y,z))
        mp=(margin-target_center)@target_axes
        t=np.arange(128)/128
        src=sample(ll,t);src_mean=src.mean(0);sc=src-src_mean
        # Only same oriented boundary traversal in the crown-facing plane.
        area=lambda q:float(np.sum(q[:,0]*np.roll(q[:,1],-1)-q[:,1]*np.roll(q[:,0],-1)))
        sign=1 if area(src)*area(mp)>0 else -1
        candidates=[]
        for phase in t:
            dst=sample(mp,phase+sign*t);dc=dst-dst.mean(0)
            u,_,vt=np.linalg.svd(sc[:,:2].T@dc[:,:2])
            fix=np.eye(2);fix[-1,-1]=np.linalg.det(u@vt)
            rot=u@fix@vt;xy=sc[:,:2]@rot
            scale=np.clip((xy*dc[:,:2]).sum()/max((xy*xy).sum(),1e-8),.65,1.55)
            for anis in (False,True):
                scales=np.full(2,scale)
                if anis:scales=np.clip((xy*dc[:,:2]).sum(0)/np.maximum((xy*xy).sum(0),1e-8),.7,1.45)
                q=np.column_stack((xy*scales,sc[:,2]*np.sqrt(scales.prod())))+dst.mean(0)
                err=np.sqrt(((q-dst)**2).sum(-1).mean())
                objective=err+.12*np.linalg.norm(np.log(scales))
                candidates.append((float(objective),float(err),float(phase),rot,scales,dst.mean(0)))
        candidates.sort(key=lambda x:x[0]);selected=[]
        for c in candidates:
            if any(abs((c[2]-p[2]+.5)%1-.5)<.08 for p in selected):continue
            selected.append(c)
            if len(selected)==6:break
        for obj,err,phase,rot,scale,translation in selected:
            a=vv-src_mean
            rigid=np.column_stack((a[:,:2]@rot*scale,a[:,2]*np.sqrt(scale.prod())))+translation
            goal=sample(mp,phase+sign*uu)
            yield rigid,goal,{"alignment_score":obj,"initial_margin_rms_mm":err,"phase":phase,"direction":sign,
                             "xy_scale":scale.tolist(),"target_normal":target_axes[:,2].tolist(),
                             "polarity":polarity,"axis_confidence":confidence,"axis_vote":vote,"prep_count":len(prep),"axis_alignment":float(z@preferred)},target_axes,target_center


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

def scan_score(v,margin,geometry,meta):
    center=margin.mean(0);z=np.asarray(meta["target_normal"])
    prep=geometry["prep"]
    height=float(np.quantile((v-center)@z,.98))
    score=0.;details={"height_mm":height}
    if len(prep)>=20:
        ph=(prep-center)@z
        p95=float(np.quantile(ph,.95))
        penalty=max(0.,-float(np.median(ph)))+max(0.,p95+.4-height)
        score+=3*penalty
        details.update(prep_median_height_mm=float(np.median(ph)),prep_p95_height_mm=p95,prep_height_penalty=penalty)
    elif meta["axis_confidence"]!="unresolved":
        score+=3*max(0.,-meta["axis_alignment"])
    for tooth,points in geometry["neighbors"].items():
        if len(points)<20:continue
        dd=cKDTree(points).query(v,k=1)[0]
        contact=float(np.quantile(dd,.01))
        details["neighbor_"+str(tooth)+"_distance_q01_mm"]=contact
        score+=.15*max(0.,contact-.6)
    return float(score),details

def adapt_body(v,f,b,edges,margin,geometry,meta):
    """Bounded, margin-preserving height and tilt search using observed anatomy only."""
    v=np.asarray(v,dtype=np.float64)
    z=np.asarray(meta["target_normal"],dtype=np.float64)
    center=margin.mean(0)
    q=v-center;h=q@z
    height=float(np.quantile(h,.98))
    prep=geometry["prep"]
    min_height=float(np.quantile((prep-center)@z,.95)+.55) if len(prep)>=20 else 3.
    neighbor_heights=[]
    trees={}
    for tooth,p in geometry["neighbors"].items():
        if len(p)<20:continue
        ph=(p-center)@z
        neighbor_heights.append(float(np.quantile(ph,.95)))
        trees[tooth]=cKDTree(p)
    target=float(np.clip(np.median(neighbor_heights),max(3.,min_height),max(10.,min_height))) if neighbor_heights else max(height,min_height)
    i,j=edges.T
    lengths=np.linalg.norm(v[i]-v[j],axis=1)
    graph=coo_matrix((np.r_[lengths,lengths],(np.r_[i,j],np.r_[j,i])),shape=(len(v),len(v))).tocsr()
    gd=dijkstra(graph,directed=False,indices=b,min_only=True)
    assert np.isfinite(gd).all()
    # Smooth transition: exactly zero displacement on the cervical boundary.
    w=np.clip(gd/3.,0.,1.);w=w*w*(3-2*w)
    direction=geometry["axis"]
    tilt=np.zeros(3)
    if direction is not None and direction@z>.35:
        lateral=direction-z*(direction@z)
        tilt=lateral/max(float(direction@z),.35)
        norm=np.linalg.norm(tilt)
        if norm>.35:tilt*=.35/norm
    # For height and tilt, evaluate a compact bounded candidate grid; retain V3 as fallback.
    # Axial shortening uses a smooth geodesic weight to keep the entire margin fixed.
    desired=float(np.clip(target/max(height,1e-6),.60,1.25))
    factors=sorted(set(round(x,5) for x in (1.,desired,np.clip(desired-.10,.60,1.25),np.clip(desired+.10,.60,1.25),.5*(1+desired))))
    def score(p):
        hh=(p-center)@z
        actual=float(np.quantile(hh,.98))
        shortfall=max(0.,min_height-actual)
        # Robust approximation to adjacent occlusal level, not a clinical bite assessment.
        height_loss=abs(actual-target) if neighbor_heights else 0.
        contact_loss=0.;contacts={}
        for tooth,tree in trees.items():
            dist=tree.query(p,k=1)[0]
            near=float(np.quantile(dist,.01));contacts[str(tooth)]=near
            contact_loss+=max(0.,near-.4)+.5*max(0.,.08-near)
        reg=float(np.quantile(np.linalg.norm(p-v,axis=1),.95))
        score=height_loss+3*shortfall+.20*contact_loss+.08*reg
        return score,{"height_mm":actual,"target_height_mm":target,"prep_min_height_mm":min_height,
                      "neighbor_heights_mm":neighbor_heights,"contact_proxy_mm":contacts,"displacement_p95_mm":reg}
    best=None; trials=[]
    for factor in factors:
        for blend in (0.,.5,1.):
            p=v+w[:,None]*(h[:,None]*((factor-1)*z+blend*tilt)[None,:])
            p[b]=v[b]
            p=p.astype(np.float32)
            sc,details=score(p)
            # Avoid pathological deformation and retain existing triangle connectivity.
            ll=np.linalg.norm(p[i]-p[j],axis=1)
            stretch=np.maximum(ll/np.maximum(lengths,1e-9),lengths/np.maximum(ll,1e-9))
            stretch95=float(np.quantile(stretch,.95))
            valid,quality_detail=quality(p,f)
            row={"height_factor":factor,"tilt_blend":blend,"score":float(sc),"topology_pass":valid,
                 "stretch_p95":stretch95,"quality":quality_detail,**details}
            trials.append(row)
            if not valid or stretch95>1.5:continue
            key=(sc,abs(factor-1)+blend*.1)
            if best is None or key<best[0]:best=(key,p,row)
    if best is None:raise RuntimeError("no topology-preserving body candidate")
    _,p,row=best
    assert np.array_equal(p[b],v[b].astype(np.float32))
    return p,row,trials

def main():
    project=Path(os.environ["TF_PROJECT"])
    out=Path(os.environ["TF_RESULTS"])/"template_geometric_pilot"
    out.mkdir(parents=True,exist_ok=True)
    source=project/"outputs/regression/runs/46363372154-1/template_validation"
    info=json.loads((source/"report.json").read_text())
    exp=Pilot(project,Path(os.environ["TF_DB"]),out)
    _,hold=exp.get_bank()
    manifest=json.loads((project/"outputs/regression/runs"/AUG_RUN/"molar6/augmented_manifest.json").read_text())
    source_by_path={row["path"]:row["source_index"] for row in manifest if row["mode"]=="full"}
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
        with Reader(str(SOURCE)) as reader:
            geometry=get_scan_geometry(reader[int(source_by_path[entry["original_path"]])],entry,margin)
        d=out/f"{fdi}_{entry['group_index']:03d}";d.mkdir(exist_ok=True)
        write_ply(d/"input_margin.ply",margin)
        write_ply(d/"input_scan.ply",scan)
        if len(geometry["prep"]):write_ply(d/"input_preparation.ply",geometry["prep"])
        for t,p in geometry["neighbors"].items():
            if len(p):write_ply(d/f"input_neighbor_{t}.ply",p)
        selected=None;trials=[];by_polarity={}
        for k,(rigid,goal,meta,axes,center) in enumerate(align(v,b,margin,geometry)):
            for strength in (.025,.1):
                deformed=deform(rigid,edges,b,goal,strength)
                if not np.isfinite(deformed).all():continue
                # Backtrack instead of collapsing boundary triangles onto the same
                # piecewise linear segment; measure the actual float32 output.
                for alpha in (1.,.995,.98,.95,.90,.80,.65):
                    candidate=rigid+alpha*(deformed-rigid)
                    world=(candidate@axes.T+center).astype(np.float32)
                    valid,detail=quality(world,f)
                    lengths=np.linalg.norm(rigid[edges[:,0]]-rigid[edges[:,1]],axis=1)
                    newlen=np.linalg.norm(candidate[edges[:,0]]-candidate[edges[:,1]],axis=1)
                    stretch=np.maximum(newlen/np.maximum(lengths,1e-9),lengths/np.maximum(newlen,1e-9))
                    boundary_error=distance_to_curve(world[b],margin)
                    reverse_error=distance_to_curve(sample(margin,np.arange(512)/512),world[b])
                    disp=np.linalg.norm(candidate-rigid,axis=1)
                    margin_max=max(float(boundary_error.max()),float(reverse_error.max()))
                    penalty,scan_detail=scan_score(world,margin,geometry,meta)
                    score=meta["alignment_score"]+.2*float(np.quantile(stretch,.95)-1)+4*margin_max+penalty
                    row={**meta,"candidate":k,"strength":strength,"alpha":alpha,"topology_pass":valid,"quality":detail,
                         "boundary_to_margin_max_mm":float(boundary_error.max()),"margin_to_boundary_max_mm":float(reverse_error.max()),
                         "stretch_p95":float(np.quantile(stretch,.95)),"max_displacement_mm":float(disp.max()),"score":score,"scan_score":penalty,"scan_detail":scan_detail}
                    trials.append(row)
                    gate=valid and margin_max<=.15 and row["stretch_p95"]<=2
                    key=(not gate,not valid,score)
                    if selected is None or key<selected[0]:
                        selected=(key,(rigid@axes.T+center).astype(np.float32),world,row)
                    if meta["polarity"] not in by_polarity or key<by_polarity[meta["polarity"]][0]:
                        by_polarity[meta["polarity"]]=(key,world,row)
                    if gate:break
        if selected is None:raise RuntimeError("all candidates invalid")
        _,rigid,pred,chosen=selected
        write_mesh(d,"aligned_template",rigid,f)
        write_mesh(d,"deformed_v3",pred,f)
        pred_v3=pred.copy()
        pred,body,body_trials=adapt_body(pred,f,b,edges,margin,geometry,chosen)
        write_mesh(d,"deformed_review",pred,f)
        for polarity,(_,pv,pr) in by_polarity.items():
            write_mesh(d,"direction_"+("positive" if polarity==1 else "negative"),pv,f)
        # Reference is read only after the candidate has been selected by input and quality.
        with np.load(entry["original_path"],allow_pickle=False) as z:
            refv,reff=z["vertices"].copy(),z["faces"].copy()
        write_mesh(d,"reference",refv,reff)
        conv=CrownFDG(FDGConfig(resolution=128))
        metrics={}
        for name,vertices in (("aligned",rigid),("v3",pred_v3),("deformed",pred)):
            try:
                metrics[name]=conv.get_roundtrip_geometry(refv,reff,margin,torch.as_tensor(vertices,device="cuda",dtype=torch.float32),torch.as_tensor(f,device="cuda",dtype=torch.long))
            except (ValueError,RuntimeError) as exc:
                if isinstance(exc,torch.cuda.OutOfMemoryError):raise
                metrics[name]={"error":str(exc)}
        # Oracle comparison is diagnostic only; never select a candidate by reference error.
        polarity_metrics={}
        for polarity,(_,pv,pr) in by_polarity.items():
            try:
                pm=conv.get_roundtrip_geometry(refv,reff,margin,torch.as_tensor(pv,device="cuda",dtype=torch.float32),torch.as_tensor(f,device="cuda",dtype=torch.long))
                polarity_metrics[str(polarity)]={"surface_p95_mm":pm["surface_p95_mm"],"selected":polarity==chosen["polarity"],"topology_pass":pm["topology_pass"]}
            except (ValueError,RuntimeError) as exc:
                if isinstance(exc,torch.cuda.OutOfMemoryError):raise
                polarity_metrics[str(polarity)]={"error":str(exc)}
        # Unsigned proximity is not collision proof.
        if bool(data["jaw_present"]):
            distances=cKDTree(scan[:,:3]).query(pred,k=1)[0]
            scan_proximity=float(np.mean(distances<.15))
        else:scan_proximity=None
        row={"fdi":fdi,"group_index":entry["group_index"],"chosen":chosen,"trials":trials,"body":body,"body_trials":body_trials,
             "metrics":metrics,"polarity_metrics":polarity_metrics,"prep_points":len(geometry["prep"]),"neighbor_points":{str(t):len(p) for t,p in geometry["neighbors"].items()},"scan_vertex_fraction_within_0_15mm":scan_proximity,
             "review_gate":bool(chosen["topology_pass"] and max(chosen["boundary_to_margin_max_mm"],chosen["margin_to_boundary_max_mm"])<=.15 and chosen["stretch_p95"]<=2),
             "seconds":perf_counter()-started}
        report["cases"].append(row);save()
        print(json.dumps({"event":"template_geometric_case",**{k:x for k,x in row.items() if k not in ("trials","body_trials")}},ensure_ascii=False,allow_nan=False),flush=True)
    rows=report["cases"]
    summary={"cases":len(rows),"topology_pass":sum(r["chosen"]["topology_pass"] for r in rows),
             "review_gate_pass":sum(r["review_gate"] for r in rows),
             "mean_margin_max_mm":float(np.mean([r["chosen"]["margin_to_boundary_max_mm"] for r in rows])),
             "mean_stretch_p95":float(np.mean([r["chosen"]["stretch_p95"] for r in rows]))}
    for name in ("aligned","v3","deformed"):
        vals=[r["metrics"][name]["surface_p95_mm"] for r in rows if "surface_p95_mm" in r["metrics"][name]]
        summary[name+"_surface_p95_mm"]=float(np.mean(vals)) if vals else None
        summary[name+"_evaluated"]=len(vals)
    oracle=[min(v["surface_p95_mm"] for v in r["polarity_metrics"].values() if "surface_p95_mm" in v) for r in rows if any("surface_p95_mm" in v for v in r["polarity_metrics"].values())]
    summary["direction_oracle_p95_mm"]=float(np.mean(oracle)) if oracle else None
    summary["preparation_available"]=sum(r["prep_points"]>=20 for r in rows)
    summary["body_topology_pass"]=sum(r["body"]["topology_pass"] for r in rows)
    summary["body_height_mean_mm"]=float(np.mean([r["body"]["height_mm"] for r in rows]))
    summary["body_target_height_mean_mm"]=float(np.mean([r["body"]["target_height_mm"] for r in rows]))
    summary["body_improved_cases"]=sum(r["metrics"]["deformed"].get("surface_p95_mm",1e9)<r["metrics"]["v3"].get("surface_p95_mm",-1) for r in rows)
    report.update(complete=True,summary=summary);save()
    print(json.dumps({"event":"template_geometric_complete","directory":str(out),**summary}),flush=True)

if __name__=="__main__":main()
