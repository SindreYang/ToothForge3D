"""FDG 开放牙冠的独立保形网格修复，不修改输入或封闭真实颈缘。"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from sindre.utils3d.sindremesh import SindreMesh
from sindre.utils3d.core.algorithm import fix_hole
from src.utils import CrownFDG


@dataclass(frozen=True)
class RepairConfig:
    """毫米单位的几何验收及局部补洞限制。"""
    max_surface_change_mm: float = .05
    max_margin_distance_mm: float = .25
    max_hole_diameter_mm: float = 1.0
    max_hole_vertices: int = 64
    reconstruction_review_mm: float = .15
    reconstruction_points: int = 30000


class CrownMeshRepair:
    """优先复用 SindrePy，失败时拒绝交付而非返回损坏网格。"""

    def __init__(self, config: RepairConfig | None = None):
        self.config = config or RepairConfig()
        self.attempts = []

    @staticmethod
    def _dense(line):
        line = np.asarray(line, dtype=np.float64)
        if len(line) < 3 or line.ndim != 2 or line.shape[1] != 3 or not np.isfinite(line).all():
            raise ValueError("颈缘线必须为有限的闭合曲线 [N,3]")
        segments = np.roll(line, -1, axis=0)-line
        return np.concatenate([p+np.arange(n)[:, None]*d/n
                               for p,d in zip(line, segments)
                               for n in [max(1, int(np.ceil(np.linalg.norm(d)/.01)))]])

    @staticmethod
    def _orient(v, f):
        import trimesh
        mesh = trimesh.Trimesh(vertices=v.copy(), faces=f.copy(), process=False)
        trimesh.repair.fix_normals(mesh, multibody=True)
        return np.asarray(mesh.vertices), np.asarray(mesh.faces)

    @staticmethod
    def _split(v, f):
        import torch
        from cumesh import CuMesh
        mesh = CuMesh()
        mesh.init(torch.as_tensor(v, dtype=torch.float32, device="cuda").contiguous(),
                  torch.as_tensor(f, dtype=torch.int32, device="cuda").contiguous())
        mesh.repair_non_manifold_edges()
        vv, ff = mesh.read()
        return vv.cpu().numpy(), ff.cpu().numpy()

    @staticmethod
    def _nonmanifold(f):
        edges = np.sort(np.concatenate((f[:, [0,1]], f[:, [1,2]], f[:, [2,0]])), axis=1)
        _, counts = np.unique(edges, axis=0, return_counts=True)
        return int((counts > 2).sum())

    def _fill(self, v, f, margin):
        """只补明确远离真实颈缘的小孔，拒绝不明确的开口。"""
        tree = cKDTree(self._dense(margin))
        for _ in range(2):
            loops = SindreMesh([v,f]).get_boundary(return_points=False, max_boundary=False)
            if len(loops) <= 1:
                break
            changed = False
            # 现有补洞接口支持指定环，不使用无条件全局封孔。
            for loop in loops:
                loop = np.asarray(loop, dtype=np.int64)
                if loop[0] == loop[-1]:
                    loop = loop[:-1]
                pts = v[loop]
                distance = tree.query(self._dense(pts))[0]
                if distance.min() <= self.config.max_margin_distance_mm:
                    continue
                if len(loop)>self.config.max_hole_vertices or np.linalg.norm(np.ptp(pts,axis=0))>self.config.max_hole_diameter_mm:
                    continue
                for method in ("minimum", "radial"):
                    try:
                        nv,nf=fix_hole(v,f,method=method,boundary_loop=loop,
                                       max_vertices=self.config.max_hole_vertices,
                                       max_hole_diameter=self.config.max_hole_diameter_mm,refine=False)
                        if len(nf)>len(f):
                            v,f=nv,nf
                            changed=True
                            break
                    except (ValueError, RuntimeError, ImportError):
                        continue
            if not changed:
                break
        return self._orient(v,f)

    def _meshlib_fill(self, v, f, margin):
        """仅当颈缘周长与缺陷孔周长明确分离时，调用原生三维补洞。"""
        tree=cKDTree(self._dense(margin))
        loops=SindreMesh([v,f]).get_boundary(return_points=True,max_boundary=False)
        protected, holes=[],[]
        for loop in loops:
            length=float(np.linalg.norm(np.roll(loop,-1,axis=0)-loop,axis=1).sum())
            if tree.query(self._dense(loop))[0].min()<=self.config.max_margin_distance_mm:
                protected.append(length)
            else:
                holes.append(length)
        if len(protected)!=1 or not holes or max(holes)>=protected[0]*.8:
            raise ValueError("无法按周长安全区分颈缘与缺陷孔")
        vv,ff=fix_hole(v,f,method="meshlib",max_hole_perimeter=max(holes)*1.001)
        mesh=SindreMesh([vv,ff]).clean()
        vv,ff=mesh.vertices,mesh.faces
        vv,ff=CrownFDG.get_clean_source_crown(vv,ff)
        return self._orient(vv,ff)

    def _reconstruction_candidates(self, v, f, margin):
        """直接复用 SindrePy 点云/水密重建，输出待验证候选。"""
        from sindre.utils3d.sindrepcd import SindrePCD
        from sindre.utils3d.core.sample import sample_mesh_surface
        import torch

        # 以真实开口边界及冠体方向构造临时刚体坐标，方便重建后裁回外冠。
        origin=margin.mean(0)
        _,_,vh=np.linalg.svd(margin-origin,full_matrices=False)
        z=vh[-1]
        if (v.mean(0)-origin)@z<0:
            z=-z
        x=vh[0]
        y=np.cross(z,x)
        frame=np.column_stack((x,y,z))
        vv=(v-origin)@frame
        line=(margin-origin)@frame
        vv,ff=self._orient(vv,f)
        mesh=SindreMesh([vv,ff])
        state=np.random.get_state()
        try:
            np.random.seed(1024)
            pts,normals=sample_mesh_surface(vv,ff,normals=mesh.face_normals,
                                            num_samples=self.config.reconstruction_points)
        finally:
            np.random.set_state(state)
        valid=np.isfinite(normals).all(1)&(np.linalg.norm(normals,axis=1)>1e-8)
        pts,normals=pts[valid],normals[valid]
        # 加入原顶点，降低锐细节和原开口采样损失。
        vn=mesh.vertex_normals
        valid=np.isfinite(vn).all(1)&(np.linalg.norm(vn,axis=1)>1e-8)
        cloud=SindrePCD({"points":np.vstack((pts,vv[valid])),
                         "point_normals":np.vstack((normals,vn[valid]))})
        cloud=cloud.voxel_downsample(.065)
        def open_result(rv,rf):
            rv,rf=self._orient(np.asarray(rv),np.asarray(rf))
            # 仅保留最大连通表面作为候选；后续双向保形检查防止误删牙面。
            import trimesh
            parts=trimesh.Trimesh(vertices=rv,faces=rf,process=False).split(only_watertight=False)
            if not len(parts):
                raise ValueError("重建无有效曲面")
            m=max(parts,key=lambda p:p.area)
            rv,rf=np.asarray(m.vertices),np.asarray(m.faces)
            # 已开放的重建不强制封闭；水密结果沿真实颈缘裁回外冠。
            rv,rf=CrownFDG().get_open_crown(rv,rf,line,cut_closed=True)
            return self._orient(rv@frame.T+origin,rf)

        for name,kw in (("bpa",{"method":"ball_pivoting","radii":[.09,.16,.26,.40]}),
                        ("poisson8",{"method":"poisson","depth":8,"n_threads":4}),
                        ("poisson9",{"method":"poisson","depth":9,"n_threads":4})):
            try:
                m=cloud.reconstruct_mesh(**kw,estimate_normals=False,
                                         normal_orientation="consistent",transfer_attributes=False)
                yield name,*open_result(m.vertices,m.faces)
            except Exception as exc:
                if isinstance(exc,torch.cuda.OutOfMemoryError): raise
                self.attempts.append({"method":name,"passed":False,"error":str(exc)})
        # 水密 UDF 可能形成双层壳；只作为最后候选，不绕过开放冠验收。
        try:
            from sindre.utils3d.core.remesh import remesh_by_sdf
            rv,rf=remesh_by_sdf(vv.astype(np.float32),ff.astype(np.int32),resolution=256)
            yield "sdf256",*open_result(rv,rf)
        except Exception as exc:
            if isinstance(exc,torch.cuda.OutOfMemoryError): raise
            self.attempts.append({"method":"sdf256","passed":False,"error":str(exc)})

    @staticmethod
    def _surface_distance(v,f,rv,rf):
        """双向顶点和面重心采样到真实三角面，不使用顶点最近邻代替。"""
        distances=[]
        for tv,tf,sv,sf in ((v,f,rv,rf),(rv,rf,v,f)):
            target=SindreMesh([tv,tf])
            ids=np.linspace(0,len(sv)-1,min(4096,len(sv)),dtype=int)
            fs=np.linspace(0,len(sf)-1,min(4096,len(sf)),dtype=int)
            samples=np.concatenate((sv[ids],sv[sf[fs]].mean(1)))
            _,dist=target.get_closest_point(samples,method="meshlib",return_distance=True)
            if not np.isfinite(dist).all():
                raise ValueError("曲面保形距离非有限")
            distances.append(float(np.max(dist)))
        return max(distances)

    def _validate(self, v,f, refv,reff,margin, *, max_change=None):
        quality=CrownFDG.get_mesh_quality(v,f)
        loops=SindreMesh([v,f]).get_boundary(return_points=True,max_boundary=False)
        if len(loops)!=1:
            raise ValueError("修复后没有唯一颈缘")
        a,b=self._dense(loops[0]),self._dense(margin)
        distance=max(float(cKDTree(a).query(b)[0].max()),float(cKDTree(b).query(a)[0].max()))
        if distance>self.config.max_margin_distance_mm:
            raise ValueError(f"修复后双向颈缘误差 {distance:.4f} mm")
        change=self._surface_distance(refv,reff,v,f)
        if change>(self.config.max_surface_change_mm if max_change is None else max_change):
            raise ValueError(f"修复改变原曲面 {change:.4f} mm")
        return {**quality,"margin_max_mm":distance,"surface_change_max_mm":change}

    def fix(self, vertices, faces, margin_line):
        """修复开放牙冠。

        Args:
            vertices: 原始毫米顶点 [N,3]。
            faces: 三角面索引 [M,3]。
            margin_line: 真实颈缘闭合曲线 [L,3]。

        Returns:
            tuple: 通过严格门禁的顶点、面片和报告。

        Raises:
            ValueError: 所有保形候选均未通过验收。
        """
        import torch
        v=np.asarray(vertices,dtype=np.float64).copy()
        f=np.asarray(faces,dtype=np.int64).copy()
        margin=np.asarray(margin_line,dtype=np.float64)
        self._dense(margin)
        if v.ndim!=2 or v.shape[1]!=3 or not len(v) or not np.isfinite(v).all() or f.ndim!=2 or f.shape[1]!=3 or not len(f) or f.min()<0 or f.max()>=len(v):
            raise ValueError("输入网格非法")
        self.attempts=[]
        # 仅用于距离查询的代理：非流形边拆分不应删除原始面片。
        refv,reff=v,f
        if self._nonmanifold(f):
            refv,reff=self._split(v,f)
            if len(reff)!=len(f):
                raise ValueError("距离查询代理丢失原始面片")
        def candidates():
            yield "winding",v,f
            for method in ("basic","auto","meshlab","aggressive"):
                try:
                    m=SindreMesh([v.copy(),f.copy()]).fix_mesh(method=method)
                    yield "sindre_"+method,np.asarray(m.vertices),np.asarray(m.faces)
                except (ValueError,RuntimeError,ImportError) as exc:
                    self.attempts.append({"method":"sindre_"+method,"error":str(exc)})
            yield "cumesh_split",refv,reff

        for name,cv,cf in candidates():
            try:
                cv,cf=self._orient(cv,cf)
                # 先尝试只修绕向，再尝试小孔，避免不必要的补洞。
                for fill in (False,True):
                    method=name+("_selective_hole" if fill else "")
                    try:
                        rv,rf=self._fill(cv,cf,margin) if fill else (cv,cf)
                        result=self._validate(rv,rf,refv,reff,margin)
                        self.attempts.append({"method":method,"passed":True})
                        return rv,rf,{"method":method,**result,"attempts":self.attempts.copy()}
                    except (ValueError,RuntimeError,ImportError,IndexError) as exc:
                        if isinstance(exc,torch.cuda.OutOfMemoryError): raise
                        self.attempts.append({"method":method,"passed":False,"error":str(exc)})
            except (ValueError,RuntimeError,ImportError,IndexError) as exc:
                if isinstance(exc,torch.cuda.OutOfMemoryError): raise
                self.attempts.append({"method":name,"passed":False,"error":str(exc)})
        # 原生 MeshLib 补洞作为补充，不将颈缘当普通孔洞。
        try:
            rv,rf=self._meshlib_fill(*self._orient(refv,reff),margin)
            result=self._validate(rv,rf,refv,reff,margin)
            self.attempts.append({"method":"meshlib_fill","passed":True})
            return rv,rf,{"method":"meshlib_fill","review_only":False,**result,"attempts":self.attempts.copy()}
        except Exception as exc:
            if isinstance(exc,torch.cuda.OutOfMemoryError): raise
            self.attempts.append({"method":"meshlib_fill","passed":False,"error":str(exc)})

        best=None
        try:
            for name,rv,rf in self._reconstruction_candidates(refv,reff,margin):
                try:
                    result=self._validate(rv,rf,refv,reff,margin,
                                          max_change=self.config.reconstruction_review_mm)
                    strict=result["surface_change_max_mm"]<=self.config.max_surface_change_mm
                    self.attempts.append({"method":name,"passed":strict,"review_only":not strict,
                                          "surface_change_max_mm":result["surface_change_max_mm"]})
                    if strict:
                        return rv,rf,{"method":name,"review_only":False,**result,"attempts":self.attempts.copy()}
                    if best is None or result["surface_change_max_mm"]<best[2]["surface_change_max_mm"]:
                        best=(rv,rf,{"method":name,"review_only":True,**result})
                except Exception as exc:
                    if isinstance(exc,torch.cuda.OutOfMemoryError): raise
                    self.attempts.append({"method":name,"passed":False,"error":str(exc)})
        except Exception as exc:
            if isinstance(exc,torch.cuda.OutOfMemoryError): raise
            self.attempts.append({"method":"reconstruction_setup","passed":False,"error":str(exc)})
        if best is not None:
            rv,rf,result=best
            return rv,rf,{**result,"attempts":self.attempts.copy()}
        raise ValueError("所有修复及重建候选均未通过开放冠拓扑及保形门禁")


def main(mesh_path: str, margin_path: str, output_path: str):
    """本地入口，输入真实颈缘，不覆盖原始网格。"""
    if Path(mesh_path).resolve()==Path(output_path).resolve() or Path(output_path).exists():
        raise FileExistsError("拒绝覆盖已有网格")
    mesh=SindreMesh(mesh_path)
    margin=np.load(margin_path,allow_pickle=False)
    if isinstance(margin,np.lib.npyio.NpzFile):
        with margin as data:
            margin=data["margin_line_mm"]
    v,f,report=CrownMeshRepair().fix(mesh.vertices,mesh.faces,margin)
    if report.get('review_only',False):
        raise ValueError('重建超过严格保形阈值，仅供人工评估')
    SindreMesh([v,f]).save(output_path)
    return report
