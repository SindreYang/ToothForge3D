"""Read-only canonical FDG connectivity diagnosis, no training or production edits."""
import hashlib
import json
import os
from collections import Counter, defaultdict, deque
from pathlib import Path
import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from tests.run_wide_fdg_500 import MultiCaseExperiment, WideFDGModel, create_light_fdg_model
from tests.train_canonical_full_originals import DiskCases
from tests.prepare_canonical_full import POLICY
from tests.molar6_fdg_data import AUG_RUN
from tests.compare_wide_fdg_checkpoints import write_mesh

def edge(a,b):
    return (min(int(a),int(b)),max(int(a),int(b)))

def incidence(f):
    return Counter(edge(a,b) for t in f for a,b in zip(t,np.roll(t,-1)))

def orient(f):
    """Consistent winding on manifold adjacency; do not infer global outward sign."""
    f=f.copy()
    adj=defaultdict(list)
    for i,t in enumerate(f):
        for a,b in zip(t,np.roll(t,-1)):
            adj[edge(a,b)].append((i,int(a)<int(b)))
    graph=defaultdict(list)
    for v in adj.values():
        if len(v)==2:
            (i,a),(j,b)=v
            graph[i].append((j,int(a==b)));graph[j].append((i,int(a==b)))
    signs=np.full(len(f),-1,dtype=np.int8)
    for i in range(len(f)):
        if signs[i]>=0:continue
        signs[i]=0;queue=deque([i])
        while queue:
            j=queue.popleft()
            for k,flip in graph[j]:
                wanted=signs[j]^flip
                if signs[k]<0:signs[k]=wanted;queue.append(k)
    mask=signs==1
    f[mask]=f[mask][:,[0,2,1]]
    conflicts=0
    directions=defaultdict(list)
    for t in f:
        for u,w in zip(t,np.roll(t,-1)):directions[edge(u,w)].append(int(u)<int(w))
    conflicts=sum(len(d)==2 and d[0]==d[1] for d in directions.values())
    return f,int(mask.sum()),int(conflicts)

def decode(exp,coords,offsets,flags,frame):
    v,f=exp.converter.get_mesh({**frame,"coords":coords,"dual_offsets":offsets,"intersected":flags})
    return v,f

def stencil(exp):
    r=exp.mc.resolution
    anchor=np.array([r//2]*3)
    coords=np.array([anchor+[a,b,c] for a in range(-1,2) for b in range(-1,2) for c in range(-1,2)])
    off=np.full(coords.shape,.5,np.float32)
    center_id=np.where((coords==anchor).all(1))[0][0]
    frame={"center_mm":np.zeros(3,np.float32),"scale_mm":1.,"resolution":r}
    cycles=[]
    for axis in range(3):
        flags=np.zeros(coords.shape,bool);flags[center_id,axis]=True
        v,f=decode(exp,coords,off,flags,frame)
        vn,fn=v.cpu().numpy(),f.cpu().numpy()
        mapped=np.rint((vn+.5)*r-.5).astype(int)
        assert len(vn)==4 and len(fn)==2 and np.max(np.abs((vn+.5)*r-.5-mapped))<1e-4,("unexpected native stencil",axis,vn,fn)
        adj=defaultdict(list)
        for (a,b),n in incidence(fn).items():
            if n==1:adj[a].append(b);adj[b].append(a)
        assert len(adj)==4 and all(len(x)==2 for x in adj.values())
        cycle=[0,adj[0][0]]
        while len(cycle)<4:cycle.append(next(j for j in adj[cycle[-1]] if j!=cycle[-2]))
        assert len(set(cycle))==4 and cycle[0] in adj[cycle[-1]]
        cycles.append((mapped[cycle]-anchor).tolist())
    return np.asarray(cycles,dtype=np.int64)

def candidates(coords,flags,cycles):
    lookup={tuple(c):i for i,c in enumerate(coords)}
    assert len(lookup)==len(coords)
    result=[];orphan=0
    for i,axis in np.argwhere(flags):
        q=[lookup.get(tuple(coords[i]+delta),-1) for delta in cycles[axis]]
        if min(q)<0:orphan+=1;continue
        assert len(set(q))==4
        perimeter=[edge(a,b) for a,b in zip(q,np.roll(q,-1))]
        result.append((int(i),int(axis),q,perimeter))
    return result,orphan

def greedy(flags,quads,confidence):
    selected=np.zeros_like(flags)
    counts=Counter();seen=set();reject=0
    for i,axis,q,edges in sorted(quads,key=lambda x:(-float(confidence[x[0],x[1]]),x[0],x[1])):
        key=tuple(sorted(q))
        if key in seen or any(counts[e]>=2 for e in edges):reject+=1;continue
        seen.add(key);counts.update(edges);selected[i,axis]=True
    return selected,reject

def metrics(exp,v,f):
    vn,fn=v.cpu().numpy(),f.cpu().numpy()
    if not len(fn):return {"decoded":False}
    inc=incidence(fn)
    es=np.asarray(list(inc))
    graph=coo_matrix((np.ones(len(es)),(es[:,0],es[:,1])),shape=(len(vn),len(vn))).tocsr()
    comp,labels=connected_components(graph,directed=False)
    b=np.asarray([e for e,n in inc.items() if n==1],dtype=np.int64).reshape(-1,2)
    off=0
    if len(b):
        line=exp.sample["margin_line"].numpy()
        p=np.concatenate((vn[b[:,0]],vn[b[:,1]],vn[b].mean(1)))
        delta=np.roll(line,-1,axis=0)-line
        d2=np.maximum((delta**2).sum(1),1e-12)
        dist=[]
        for part in np.array_split(p,max(1,(len(p)+511)//512)):
            diff=part[:,None]-line[None]
            t=np.clip((diff*delta[None]).sum(2)/d2[None],0,1)
            dist.extend(np.sqrt(((diff-t[:,:,None]*delta[None])**2).sum(2).min(1)))
        off=int((np.asarray(dist).reshape(3,-1).max(0)>.3).sum())
    _,_,conflicts=orient(fn)
    # report original winding conflicts separately from unresolved after orientation
    directions=defaultdict(list)
    for t in fn:
        for u,w in zip(t,np.roll(t,-1)):directions[edge(u,w)].append(int(u)<int(w))
    result={"decoded":True,"vertices":len(vn),"faces":len(fn),"components":int(comp),
            "largest_component":float(np.bincount(labels).max()/len(vn)),
            "nonmanifold":int(sum(n>2 for n in inc.values())),"boundary":len(b),
            "off_margin_boundary":off,
            "winding_conflicts":int(sum(len(d)==2 and d[0]==d[1] for d in directions.values())),
            "orientation_unresolved":conflicts}
    try:result.update(exp.converter.get_roundtrip_geometry(exp.ref_v,exp.ref_f,exp.sample["margin_line"].numpy(),v,f))
    except (ValueError,RuntimeError) as e:
        if isinstance(e,torch.cuda.OutOfMemoryError):raise
        result["geometry_error"]=str(e)
    return result

def analyze(exp,d,name,coords,offsets,flags,confidence,cycles,frame):
    coords=np.asarray(coords,dtype=np.int64);offsets=np.asarray(offsets,dtype=np.float32)
    flags=np.asarray(flags,dtype=bool);confidence=np.asarray(confidence,dtype=np.float32)
    quads,orphan=candidates(coords,flags,cycles)
    raw_v,raw_f=decode(exp,coords,offsets,flags,frame)
    raw=metrics(exp,raw_v,raw_f)
    # Verify the derived incidence rule against native triangles before using it.
    expected=2*len(quads)
    perimeter=Counter(e for _,_,_,es in quads for e in es)
    predicted_nm=sum(n>2 for n in perimeter.values())
    if not raw.get("decoded") or raw["faces"]!=expected or raw["nonmanifold"]!=predicted_nm:
        raise ValueError(f"Native stencil parity failed: {name}, faces {raw.get('faces')} vs {expected}, nonmanifold {raw.get('nonmanifold')} vs {predicted_nm}")
    write_mesh(d,name+"_raw",raw_v.cpu().numpy(),raw_f.cpu().numpy())
    sel,rejected=greedy(flags,quads,confidence)
    pv,pf=decode(exp,coords,offsets,sel,frame)
    pruned=metrics(exp,pv,pf)
    if pruned.get("decoded"):
        assert pruned["nonmanifold"]==0 and pruned["faces"]==2*int(sel.sum()),"pruned decoder incidence mismatch"
        write_mesh(d,name+"_pruned",pv.cpu().numpy(),pf.cpu().numpy())
        ff,flipped,unresolved=orient(pf.cpu().numpy())
        ov=pv;of=torch.as_tensor(ff,device=pv.device)
        oriented=metrics(exp,ov,of)
        oriented.update(flipped_faces=flipped,unresolved_winding=unresolved)
        write_mesh(d,name+"_oriented",ov.cpu().numpy(),ff)
    else:oriented={"decoded":False}
    return {"active_cells":len(coords),"positive_flags":int(flags.sum()),"orphan_flags":orphan,
            "valid_quads":len(quads),"rejected_quads":rejected,"kept_quads":int(sel.sum()),
            "raw":raw,"pruned":pruned,"oriented":oriented}

def main():
    project=Path(os.environ["TF_PROJECT"]);out=Path(os.environ["TF_RESULTS"])/"canonical_connection_diagnosis"
    out.mkdir(parents=True,exist_ok=False)
    exp=MultiCaseExperiment(project,Path(os.environ["TF_DB"]),out)
    manifest=project/"outputs/regression/runs"/AUG_RUN/"molar6/augmented_manifest.json"
    digest=hashlib.sha256(manifest.read_bytes()).hexdigest()
    inv=json.loads((project/"outputs/training/molar6_canonical_original_cache_v1"/digest[:16]/"inventory.json").read_text())
    assert inv["complete"] and inv["policy"]==POLICY and inv["manifest_sha256"]==digest
    entries=[e for e in inv["entries"] if e["split"]=="holdout"]
    assert len(entries)==20
    cases=DiskCases(inv["entries"],POLICY,digest)
    sample=cases[entries[0]["group_index"]]["sample"]
    base=create_light_fdg_model(image_dim=sample["view_features"].shape[-1],margin_points=sample["margin_line"].shape[0],config=exp.mc)
    model=WideFDGModel(base.condition_encoder,exp.mc).cuda().eval();del base
    cycles=stencil(exp)
    report={"complete":False,"native_stencil":cycles.tolist(),"cases":{}}
    def emit(x):print(json.dumps(x,ensure_ascii=False,allow_nan=False),flush=True)
    def save():
        p=out/"diagnosis.json";tmp=p.with_suffix(".tmp")
        tmp.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False));tmp.replace(p)
    emit({"event":"connection_stencil","cycles":cycles.tolist()})
    sources={"best":("molar6_canonical_augmented_v1/best.pt",3,0),
             "stage3_last":("molar6_canonical_augmented_v1/last.pt",3,20),
             "stage4_last":("molar6_canonical_recall_margin_v1/last.pt",4,10)}
    try:
        with torch.no_grad():
            for e in entries:
                case=cases[e["group_index"]];exp.activate(case)
                name=f"{e['fdi']}_{e['group_index']:03d}"
                d=out/name;d.mkdir()
                write_mesh(d,"reference",case["vertices"],case["faces"])
                center,scale=exp.converter.get_condition_frame(exp.sample["margin_line"].numpy())
                frame={"center_mm":center,"scale_mm":scale,"resolution":exp.mc.resolution}
                result=analyze(exp,d,"GT",exp.gt.cpu().numpy(),exp.offsets.cpu().numpy(),exp.flags.cpu().numpy(),exp.flags.cpu().numpy(),cycles,frame)
                report["cases"][name]={"GT":result};save()
                emit({"event":"connection_case","case":name,"model":"GT",**result})
            for name,(rel,stage,epoch) in sources.items():
                p=project/"outputs/training"/rel
                state=torch.load(p,map_location="cpu",weights_only=True)
                assert state["stage"]==stage and state["epoch"]==epoch and state["frame_mode"]=="canonical_frame"
                model.load_state_dict(state["model"],strict=True);del state
                for e in entries:
                    case=cases[e["group_index"]];exp.activate(case)
                    case_name=f"{e['fdi']}_{e['group_index']:03d}"
                    center,scale=exp.converter.get_condition_frame(exp.sample["margin_line"].numpy())
                    frame={"center_mm":center,"scale_mm":scale,"resolution":exp.mc.resolution}
                    torch.manual_seed(2048);torch.cuda.manual_seed_all(2048)
                    pred=model.predict(exp.condition)[0]
                    if not pred["valid"]:
                        result={"error":"no predicted cells"}
                    else:
                        conf=pred["intersected_logits"].cpu().numpy()
                        result=analyze(exp,out/case_name,name,pred["coords"].cpu().numpy(),pred["dual_offsets"].cpu().numpy(),conf>0,conf,cycles,frame)
                    report["cases"][case_name][name]=result;save()
                    emit({"event":"connection_case","case":case_name,"model":name,**result})
        summary={}
        for name in ("GT",*sources):
            rows=[r[name] for r in report["cases"].values()]
            item={k:float(np.mean([r[k] for r in rows if k in r])) for k in ("active_cells","positive_flags","orphan_flags","valid_quads","rejected_quads","kept_quads") if any(k in r for r in rows)}
            for variant in ("raw","pruned","oriented"):
                rr=[r[variant] for r in rows if r.get(variant,{}).get("decoded")]
                item[variant]={"decoded":len(rr),"topology_pass":sum(bool(r.get("topology_pass")) for r in rr)}
                for k in ("faces","components","largest_component","nonmanifold","boundary","off_margin_boundary","winding_conflicts","surface_p95_mm","margin_to_surface_max_mm"):
                    vals=[r[k] for r in rr if k in r]
                    if vals:item[variant][k]=float(np.mean(vals))
            summary[name]=item
        report.update(complete=True,summary=summary)
        emit({"event":"connection_diagnosis_complete","directory":str(out),"summary":summary})
    finally:save()

if __name__=="__main__":main()
