"""Local-only A-group repair comparison, no model changes or remeshing."""
import json
import os
import shutil
from pathlib import Path
from collections import deque
import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from tests.compare_wide_fdg_checkpoints import write_mesh, write_ply

class OracleRepair:
    def __init__(self, root):
        self.root = root
        self.source = root / "outputs/regression/runs/47044108657-1/fdg_component_diagnosis"
        self.output = Path(os.environ["TF_RESULTS"]) / "A_repair_compare"
        self.output.mkdir(exist_ok=False)
        self.report = {"complete": False, "cases": []}

    @staticmethod
    def read(path):
        with path.open() as f:
            nv = nf = None
            for line in f:
                if line.startswith("element vertex "):
                    nv = int(line.split()[-1])
                elif line.startswith("element face "):
                    nf = int(line.split()[-1])
                elif line.strip() == "end_header":
                    break
            if nv is None or nf is None:
                raise ValueError("expected indexed ASCII mesh PLY")
            v = np.array([f.readline().split()[:3] for _ in range(nv)], dtype=np.float32)
            raw = np.array([f.readline().split() for _ in range(nf)], dtype=np.int64)
            if raw.shape != (nf,4) or not (raw[:,0] == 3).all():
                raise ValueError("expected triangular mesh")
            return v, raw[:,1:].copy()

    @staticmethod
    def edges(f):
        e = np.concatenate((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]))
        unique, idx, count = np.unique(np.sort(e,axis=1),axis=0,return_inverse=True,return_counts=True)
        signs = np.where(e[:,0]<e[:,1],1,-1)
        return unique,idx,count,signs

    @staticmethod
    def normals(v,f):
        t = v[f].astype(np.float64)
        n = np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
        return n

    def metrics(self,v,f,original,margin):
        e,idx,count,signs=self.edges(f)
        balance=np.bincount(idx,weights=signs,minlength=len(e))
        graph=coo_matrix((np.ones(len(e)),(e[:,0],e[:,1])),shape=(len(v),len(v))).tocsr()
        used=np.unique(f)
        nc=connected_components(graph[used][:,used],directed=False,return_labels=False)
        b=e[count==1]
        off=0
        if len(b):
            pts=np.concatenate((v[b[:,0]],v[b[:,1]],v[b].mean(1)))
            delta=np.roll(margin,-1,axis=0)-margin
            den=np.maximum((delta**2).sum(1),1e-12)
            distances=[]
            for p in np.array_split(pts,max(1,(len(pts)+511)//512)):
                diff=p[:,None]-margin[None]
                t=np.clip((diff*delta).sum(-1)/den,0,1)
                distances.extend(np.sqrt(((diff-t[:,:,None]*delta)**2).sum(-1).min(1)))
            off=int((np.asarray(distances).reshape(3,-1).max(0)>.3).sum())
        area=np.linalg.norm(self.normals(v,f),axis=1)
        duplicate=len(f)-len(np.unique(np.sort(f,axis=1),axis=0))
        from sindre.utils3d.sindremesh import SindreMesh
        result={"vertices":len(v),"faces":len(f),"components":int(nc),"boundary_edges":int(len(b)),
                "off_margin_boundary_edges":off,"nonmanifold_edges":int((count>2).sum()),
                "winding_conflicts":int(((count==2)&(balance!=0)).sum()),
                "duplicate_faces":int(duplicate),"degenerate_faces":int((area<=1e-12).sum()),
                "max_vertex_distance_to_original_mm":float(cKDTree(original).query(v)[0].max())}
        try:
            # Self-intersection check on the actual mesh, not on a repaired proxy.
            result["self_intersections"]=int(len(SindreMesh([v,f.astype(np.int32)]).get_self_intersections(method="meshlib")))
        except (ValueError,RuntimeError) as exc:
            result["self_intersection_error"]=str(exc)
        return result

    def orient(self,v,f,rv,rf):
        e,idx,count,signs=self.edges(f)
        ordered=np.argsort(idx,kind="stable")
        starts=(np.cumsum(count)-count)[count==2]
        face_ids=np.tile(np.arange(len(f)),3)
        left,right=ordered[starts],ordered[starts+1]
        adj=[[] for _ in f]
        for a,b in zip(left,right):
            i,j=int(face_ids[a]),int(face_ids[b])
            parity=int(signs[a]==signs[b])
            adj[i].append((j,parity));adj[j].append((i,parity))
        flip=np.full(len(f),-1,np.int8)
        reference_centers=rv[rf].mean(1)
        ref_n=self.normals(rv,rf)
        tree=cKDTree(reference_centers)
        out=f.copy()
        contradictions=0
        for seed in range(len(f)):
            if flip[seed]>=0: continue
            flip[seed]=0
            q=deque([seed]); ids=[]
            while q:
                i=q.popleft();ids.append(i)
                for j,p in adj[i]:
                    x=int(flip[i])^p
                    if flip[j]<0: flip[j]=x;q.append(j)
                    elif flip[j]!=x: contradictions+=1
            ids=np.asarray(ids)
            ff=out[ids].copy()
            mask=flip[ids].astype(bool)
            ff[mask]=ff[mask][:,[0,2,1]]
            n=self.normals(v,ff)
            nn=tree.query(v[ff].mean(1))[1]
            if float((n*ref_n[nn]).sum())<0:
                ff=ff[:,[0,2,1]]
            out[ids]=ff
        return out,int(contradictions//2)

    def export(self,d,name,v,f):
        write_mesh(d,name,v,f)
        n=self.normals(v,f)
        vn=np.zeros_like(v,dtype=np.float64)
        for i in range(3):np.add.at(vn,f[:,i],n)
        vn/=np.maximum(np.linalg.norm(vn,axis=1,keepdims=True),1e-20)
        write_ply(d/(name+".ply"),np.column_stack((v,vn)),f)

    def run(self):
        from cumesh import CuMesh
        prior=json.loads((self.source/"diagnosis.json").read_text())
        assert prior["complete"] and len(prior["cases"])==20
        for case in prior["cases"]:
            name=case["directory"]
            src=self.source/name
            d=self.output/name;d.mkdir()
            for p in src.iterdir():
                if p.name.startswith(("reference.","input_","coordinate_frame","A_cached_GT.")):
                    shutil.copy2(p,d/p.name)
            v,f=self.read(src/"A_cached_GT.ply")
            rv,rf=self.read(src/"reference.ply")
            margin=np.loadtxt(src/"input_margin.csv",delimiter=",",skiprows=1)
            result={"directory":name,"original":self.metrics(v,f,v,margin)}
            # Stage 1: add computed vertex normals; unchanged positions and triangle indices.
            self.export(d,"A1_normals",v,f)
            result["normals_only"]=self.metrics(v,f,v,margin)
            # Stage 2: consistent triangle winding on manifold edge adjacency.
            oriented,conflicts=self.orient(v,f,rv,rf)
            self.export(d,"A2_winding",v,oriented)
            result["winding"]={**self.metrics(v,oriented,v,margin),"orientation_contradictions":conflicts}
            # Stage 3: discard exact duplicate and zero-area faces only.
            _,keep=np.unique(np.sort(oriented,axis=1),axis=0,return_index=True)
            cleaned=oriented[np.sort(keep)]
            cleaned=cleaned[np.linalg.norm(self.normals(v,cleaned),axis=1)>1e-12]
            self.export(d,"A3_clean_faces",v,cleaned)
            result["clean_faces"]=self.metrics(v,cleaned,v,margin)
            # Stage 4: native local nonmanifold splitting, no global remeshing.
            try:
                mesh=CuMesh()
                mesh.init(torch.as_tensor(v,device="cuda").float().contiguous(),torch.as_tensor(cleaned,device="cuda").int().contiguous())
                mesh.repair_non_manifold_edges()
                vv,ff=mesh.read()
                vv,ff=vv.cpu().numpy(),ff.cpu().numpy().astype(np.int64)
                ff,conflicts=self.orient(vv,ff,rv,rf)
                self.export(d,"A4_local_topology",vv,ff)
                result["local_topology"]={**self.metrics(vv,ff,v,margin),"orientation_contradictions":conflicts}
                result["local_topology"]["face_count_delta"]=len(ff)-len(cleaned)
            except (ValueError,RuntimeError) as exc:
                if isinstance(exc,torch.cuda.OutOfMemoryError):raise
                result["local_topology"]={"error":str(exc)}
            self.report["cases"].append(result)
            self.save()
            print(json.dumps({"event":"A_repair_case",**result},ensure_ascii=False),flush=True)
        summary={}
        for k in ("original","normals_only","winding","clean_faces","local_topology"):
            rows=[r[k] for r in self.report["cases"] if "error" not in r[k]]
            summary[k]={"completed":len(rows)}
            for metric in ("nonmanifold_edges","winding_conflicts","boundary_edges","off_margin_boundary_edges","components","duplicate_faces","degenerate_faces","max_vertex_distance_to_original_mm","self_intersections"):
                vals=[r[metric] for r in rows if metric in r]
                if vals:
                    summary[k][metric+"_mean"]=float(np.mean(vals))
                    summary[k][metric+"_max"]=float(np.max(vals))
        self.report.update(complete=True,summary=summary)
        self.save()
        print(json.dumps({"event":"A_repair_complete","directory":str(self.output),"summary":summary},ensure_ascii=False),flush=True)

    def save(self):
        p=self.output/"repair_report.json"
        t=p.with_suffix(".tmp");t.write_text(json.dumps(self.report,indent=2,ensure_ascii=False,allow_nan=False));t.replace(p)

def main():
    experiment=OracleRepair(Path(os.environ["TF_PROJECT"]))
    try:experiment.run()
    finally:experiment.save()

if __name__=="__main__":
    main()
