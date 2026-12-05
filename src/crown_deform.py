"""Standalone open-crown template deformation; research only, not AI.

All target inputs are millimetre arrays in the same coordinate frame.
No checkpoint, data loader, project paths, CUDA or reference crown required.
"""
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree


def _get_mesh_quality(vertices: np.ndarray, faces: np.ndarray) -> dict:
    """严格验证开放单冠的三角拓扑、自交和单一闭合颈缘边界。

    Args:
        vertices: 局部毫米坐标顶点 [V,3]。
        faces: 三角面 [F,3]。

    Returns:
        连通面数量、开放边界环数量及自交计数；异常直接报错。
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from sindre.utils3d.sindremesh import SindreMesh

    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    if (v.ndim != 2 or v.shape[1] != 3 or len(v) < 3
            or f.ndim != 2 or f.shape[1] != 3 or not len(f)
            or not np.isfinite(v).all() or (f < 0).any()
            or (f >= len(v)).any()):
        raise ValueError("单冠网格缺少有效有限坐标或三角面")
    span = float(np.ptp(v, axis=0).max())
    if span < 1e-6:
        raise ValueError("单冠网格尺度过小")
    normalized = (v - v.mean(0)) / span
    triangles = normalized[f]
    areas = np.linalg.norm(
        np.cross(triangles[:, 1] - triangles[:, 0],
                 triangles[:, 2] - triangles[:, 0]), axis=1,
    )
    if (areas <= 1e-12).any():
        raise ValueError("单冠包含退化三角面")
    if len(np.unique(np.sort(f, axis=1), axis=0)) != len(f):
        raise ValueError("单冠包含重复三角面")

    edges = np.concatenate((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]))
    unique, inverse, counts = np.unique(
        np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True,
    )
    signs = np.where(edges[:, 0] < edges[:, 1], 1., -1.)
    balance = np.bincount(inverse, weights=signs, minlength=len(unique))
    if (counts > 2).any() or (balance[counts == 2] != 0).any():
        raise ValueError("单冠存在非流形边或三角面绕向不一致")
    boundary = unique[counts == 1]
    if not len(boundary):
        raise ValueError("生成冠必须具有开放颈缘边界")
    boundary_ids, inverse_boundary = np.unique(
        boundary.reshape(-1), return_inverse=True,
    )
    if (np.bincount(inverse_boundary, minlength=len(boundary_ids)) != 2).any():
        raise ValueError("单冠开放边界含分叉或断边")
    boundary_local = inverse_boundary.reshape(-1, 2)
    boundary_graph = coo_matrix((
        np.ones(len(boundary) * 2),
        (np.concatenate((boundary_local[:, 0], boundary_local[:, 1])),
         np.concatenate((boundary_local[:, 1], boundary_local[:, 0]))),
    ), shape=(len(boundary_ids), len(boundary_ids)))
    loops = connected_components(boundary_graph, directed=False, return_labels=False)
    if loops != 1:
        raise ValueError(f"单冠需要唯一颈缘环，实际有 {loops} 个")

    ordered = np.argsort(inverse, kind="stable")
    starts = (np.cumsum(counts) - counts)[counts == 2]
    face_ids = np.tile(np.arange(len(f)), 3)
    left, right = face_ids[ordered[starts]], face_ids[ordered[starts + 1]]
    face_graph = coo_matrix(
        (np.ones(len(left)), (left, right)), shape=(len(f), len(f)),
    )
    components = connected_components(face_graph, directed=False, return_labels=False)
    if components != 1:
        raise ValueError(f"单冠出现 {components} 个不连通的表面")

    intersecting = SindreMesh([normalized.astype(np.float32), f.astype(np.int32)]).get_self_intersections(method="meshlib")
    if len(intersecting):
        raise ValueError(f"单冠存在 {len(intersecting)} 组自相交面片")
    return {
        "connected_components": int(components),
        "boundary_loops": int(loops),
        "boundary_vertices": int(len(boundary_ids)),
        "self_intersections": 0,
    }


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
    try:return True,_get_mesh_quality(v,f)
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


class CrownDeformer:
    """Fit a reusable open-crown template without using a reference design crown."""

    def __init__(self, vertices, faces):
        v=np.asarray(vertices,dtype=np.float64).copy()
        raw_faces=np.asarray(faces)
        if not np.issubdtype(raw_faces.dtype,np.integer):
            raise ValueError("faces must contain integer vertex indices")
        f=raw_faces.astype(np.int64,copy=True)
        _get_mesh_quality(v,f)
        b,edges=boundary_loop(v,f)
        for x in (v,f,b,edges):x.setflags(write=False)
        self._vertices,self._faces,self._boundary,self._edges=v,f,b,edges

    @staticmethod
    def _points(value,name,allow_empty=False):
        if value is None and allow_empty:return np.empty((0,3),np.float64)
        p=np.asarray(value,dtype=np.float64)
        if p.ndim!=2 or p.shape[1]!=3 or not np.isfinite(p).all() or (not allow_empty and len(p)<3):
            raise ValueError(f"{name} must be finite [N,3] points")
        return p

    def generate(self, margin_line, *, preparation_points=None, neighbor_points=None, adapt=True):
        """Return vertices/faces and diagnostic geometry.

        neighbor_points maps FDI to [N,3] arrays. adapt=False returns the V3
        fit, without V4 height/tilt refinement. Reject invalid geometric results.
        Outputs are not clinically validated restorations.
        """
        margin=self._points(margin_line,"margin_line")
        if np.linalg.norm(margin[0]-margin[-1])<=1e-7:margin=margin[:-1]
        if len(margin)<3:raise ValueError("margin must have at least three distinct points")
        parameter(margin)
        prep=self._points(preparation_points,"preparation_points",True)
        neighbors={int(t):self._points(p,f"neighbor {t}",True) for t,p in (neighbor_points or {}).items()}
        direction=np.median(prep-margin.mean(0),axis=0) if len(prep)>=20 else np.zeros(3)
        n=np.linalg.norm(direction)
        geometry={"prep":prep,"neighbors":neighbors,"axis":direction/n if n>.35 else None}
        v,f,b,edges=self._vertices,self._faces,self._boundary,self._edges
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
        if not chosen["topology_pass"] or max(chosen["boundary_to_margin_max_mm"],chosen["margin_to_boundary_max_mm"])>.15 or chosen["stretch_p95"]>2:
            raise ValueError("no candidate passed the geometric review gate")
        pred_v3=pred.copy()
        body=None;body_trials=[]
        if adapt:pred,body,body_trials=adapt_body(pred,f,b,edges,margin,geometry,chosen)
        _get_mesh_quality(pred,f)
        return {"vertices":pred,"faces":f.copy(),"aligned_vertices":rigid,"v3_vertices":pred_v3,
                "boundary_indices":b.copy(),"chosen":chosen,"trials":trials,"body":body,"body_trials":body_trials,
                "directions":{polarity:{"vertices":pv,"diagnostics":pr} for polarity,(_,pv,pr) in by_polarity.items()},
                "direction_requires_review":chosen["axis_confidence"]=="unresolved"}
