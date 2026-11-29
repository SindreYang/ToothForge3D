"""单病例 FDG 诊断：阈值扫描、真实候选采样和无 GT 生成。

仅用于研究拟合；同一病例评价不是独立验证。原始模型及权重不变。
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, replace
from pathlib import Path
from types import MethodType

import numpy as np
import torch
from torch.nn import functional as F

from sindre.ai.utils import set_global_seeds, load_checkpoint, save_checkpoint
from sindre.utils3d.sindremesh import SindreMesh
from src.datasets import FDGDataset
from src.losses import CrownFDGLoss, FDGLossConfig
from src.model import LightFDGConfig, create_light_fdg_model
from src.train import get_margin_meshes
from src.utils import CrownFDG, FDGConfig
from tests.run_model_regression import ModelRegression


class SingleCaseExperiment:
    """固定真实36号牙条件，独立比较分类采样和生成结果。"""

    def __init__(self, project: Path, source: Path, output: Path):
        self.project, self.source, self.output = project, source, output
        self.report = {"stage": "single_case_fit", "complete": False,
                       "research_only": True, "independent_validation": False,
                       "record_index": 147, "fdi": 36, "batch_size": 1,
                       "query_count": 32768, "jaw_points": 4096, "seed": 1024,
                       "input_augmentation": False, "experiment": "autonomous_local_mesh_repair", "prior_run": "46264794041-1", "initial_checkpoint": "outputs/regression/runs/46264794041-1/class_control_154000.pt", "steps": 0, "arms": ["repair"], "initial_step": 154000, "hole_perimeters_mm": [0.6, 1.2, 2.0], "margin_protection_mm": 0.3, "topology_weight": 0.5, "wide_hidden": 256, "wide_layers": 4, "edge_weight": 0.5, "normal_weight": 0.1, "sampling": "all_gt_plus_candidate_background", "fresh_optimizer": True, "frozen_backbone": True, "results": []}
        self.output.mkdir(parents=True, exist_ok=True)

    def save(self):
        target = self.output / "single_case.json"
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.report, ensure_ascii=False, indent=2,
                                  allow_nan=False), encoding="utf-8")
        tmp.replace(target)

    def emit(self, item):
        self.report["results"].append(item)
        self.save()
        print(json.dumps(item, ensure_ascii=False, allow_nan=False), flush=True)

    def ids(self, coords):
        r = self.mc.resolution
        return coords[:, 0]*r*r + coords[:, 1]*r + coords[:, 2]

    def coords(self, ids, r):
        return torch.stack((ids//(r*r), ids//r % r, ids % r), dim=-1)

    def new_model(self):
        return create_light_fdg_model(image_dim=self.sample["view_features"].shape[-1],
            margin_points=self.sample["margin_line"].shape[0], config=self.mc).cuda()

    @staticmethod
    def predict_trilinear(model, cache, coords, *, return_features=False):
        """实验专用：仅替换父格特征读取；模型结构、局部编码和输出均不变。"""
        c = model.config
        if coords.ndim != 3 or coords.shape[-1] != 3 or coords.shape[0] != cache["volume"].shape[0]:
            raise ValueError("coords shape mismatch")
        coords = coords.long()
        if not model.training and bool(((coords < 0) | (coords >= c.resolution)).any()):
            raise ValueError("coords out of bounds")
        stride = c.resolution // c.coarse_resolution
        xyz = (coords.float() + .5) / c.resolution * 2 - 1
        local = ((coords % stride).float() + .5) / stride * 2 - 1
        # volume 布局 [B,C,X,Y,Z]，grid_sample 的坐标顺序必须为 Z,Y,X。
        # FP32 插值避免低精度坐标误差，输出还原原体素特征 dtype。
        volume = cache["volume"]
        with torch.autocast("cuda", enabled=False):
            grid = xyz.flip(-1)[:, :, None, None, :].contiguous()
            feat = F.grid_sample(volume.float(), grid, mode="bilinear",
                                 padding_mode="border", align_corners=False)
            feat = feat[:, :, :, 0, 0].transpose(1, 2).to(volume.dtype)
        global_feature = cache["global"][:, None].expand(-1, coords.shape[1], -1)
        position_mm = xyz * cache["scale_mm"][:, None, None] * .5
        scaled_position = position_mm / cache["size"][:, None, :].clamp_min(1e-3)
        features = torch.cat((feat, global_feature, xyz, local, scaled_position), dim=-1)
        raw = model.local_head(features)
        if hasattr(model, "offset_fourier"):
            # 固定频率覆盖全局及细体素尺度；只改变偏移分支。
            freq = xyz.new_tensor([1., 2., 4., 8., 16., 32., 64.])
            phase = xyz[..., None] * freq * torch.pi
            encoding = torch.cat((phase.sin(), phase.cos()), dim=-1).flatten(-2)
            offset_features = torch.cat((features, encoding), dim=-1)
            if return_features:
                return offset_features, raw[...,0], raw[...,4:7]
            delta = model.offset_fourier(offset_features)
            if hasattr(model, "offset_capacity"):
                delta = delta + model.offset_capacity(offset_features)
            raw = torch.cat((raw[..., :1], raw[..., 1:4] + delta, raw[..., 4:]), dim=-1)
        fine, flags = raw[...,0],raw[...,4:7]
        if hasattr(model,"class_capacity"):
            residual = model.class_capacity(offset_features)
            fine = fine + residual[...,0]
            flags = flags + residual[...,1:4]
        return {"fine_logits":fine,
                "dual_offsets":torch.sigmoid(raw[...,1:4])*2.0-.5,
                "intersected_logits":flags}

    def mesh_metrics(self, pred, label, *, decoded=None):
        try:
            if decoded is None:
                if not pred["valid"]:
                    return {"error":"no predicted cells"}
                center,scale = self.converter.get_condition_frame(self.sample["margin_line"].numpy())
                v,f = self.converter.get_mesh({"coords":pred["coords"],"center_mm":center,
                    "scale_mm":scale,"resolution":self.mc.resolution},
                    dual_offsets=pred["dual_offsets"],intersected_logits=pred["intersected_logits"])
            else:
                v,f = decoded
                v = torch.as_tensor(v,device="cuda",dtype=torch.float32)
                f = torch.as_tensor(f,device="cuda",dtype=torch.long)
            if len(v) and len(f):
                SindreMesh([v.cpu().numpy(), f.cpu().numpy()]).save(
                    str(self.output / (label + "_diagnostic.ply")))
            result = {"vertices": len(v), "faces": len(f)}
            if len(f):
                edges = torch.cat((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]))
                edges,count = torch.unique(edges.sort(dim=1).values,dim=0,return_counts=True)
                boundary = edges[count==1]
                if len(boundary):
                    endpoints = v[boundary]
                    points = torch.cat((endpoints[:,0],endpoints[:,1],endpoints.mean(1)))
                    margin = self.batch["margin_line"][0].float()
                    direction = margin.roll(-1,0)-margin
                    norm = direction.square().sum(-1).clamp_min(1e-12)
                    dist = []
                    for part in points.split(512):
                        d = part[:,None]-margin[None]
                        t = ((d*direction[None]).sum(-1)/norm[None]).clamp(0,1)
                        dist.append((d-t[...,None]*direction[None]).square().sum(-1).amin(1).sqrt())
                    distance = torch.cat(dist).reshape(3,-1).amax(0)
                    result["off_margin_boundary_edges"] = int((distance>.3).sum())
                else:
                    result["off_margin_boundary_edges"] = 0
            try:
                result.update(self.converter.get_roundtrip_geometry(
                    self.ref_v, self.ref_f, self.sample["margin_line"].numpy(), v, f))
            except (ValueError, RuntimeError) as exc:
                result["geometry_error"] = str(exc)
            return result
        except (ValueError, RuntimeError) as exc:
            if isinstance(exc, torch.cuda.OutOfMemoryError):
                raise
            return {"error": str(exc)}

    def neighbor_pairs(self):
        """真实活跃体素的轴向一邻域，仅用于几何监督诊断。"""
        left, right, axis_ids = [], [], []
        for axis in range(3):
            src = torch.where(self.gt[:,axis] < self.mc.resolution-1)[0]
            dest = self.gt[src].clone()
            dest[:,axis] += 1
            index = self.lookup[self.ids(dest)]
            hit = index >= 0
            left.append(src[hit])
            right.append(index[hit])
            axis_ids.append(torch.full_like(index[hit],axis))
        return torch.cat(left),torch.cat(right),torch.cat(axis_ids)

    def offset_stats(self, offsets):
        """按轴统计真实/预测偏移、中心收缩、边界饱和与局部差分。"""
        value = offsets.float()
        truth = self.offsets.float()
        left,right,axes = self.pairs
        delta = value[right]-value[left]
        target_delta = truth[right]-truth[left]
        stride = self.mc.resolution // self.mc.coarse_resolution
        boundary = self.gt[right,axes] % stride == 0
        def describe(x):
            return {"mean_xyz":x.mean(0).tolist(),
                    "std_xyz":x.std(0,unbiased=False).tolist(),
                    "quantiles_xyz":torch.quantile(x,x.new_tensor([0,.01,.05,.5,.95,.99,1]),dim=0).tolist(),
                    "center_mae_xyz":(x-.5).abs().mean(0).tolist(),
                    "out_of_range_fraction_xyz":((x<-.5)|(x>1.5)).float().mean(0).tolist(),
                    "near_limit_fraction_xyz":((x<=-.48)|(x>=1.48)).float().mean(0).tolist()}
        def pair_mae(mask):
            return float((delta[mask]-target_delta[mask]).abs().mean()) if bool(mask.any()) else None
        return {"truth":describe(truth),"prediction":describe(value),
                "error_mae_xyz":(value-truth).abs().mean(0).tolist(),
                "adjacent_offset_delta_mae":float((delta-target_delta).abs().mean()),
                "adjacent_pred_delta_abs_mean":float(delta.abs().mean()),
                "adjacent_gt_delta_abs_mean":float(target_delta.abs().mean()),
                "cross_parent_delta_mae":pair_mae(boundary),
                "within_parent_delta_mae":pair_mae(~boundary),
                "neighbor_pairs":len(left),"cross_parent_pairs":int(boundary.sum())}

    @torch.no_grad()
    def prepare_geometry(self):
        """真实 FDG 固定三角拓扑；验证顶点索引与体素坐标的对应，不假定排序。"""
        center,scale = self.converter.get_condition_frame(self.sample["margin_line"].numpy())
        frame = {"coords":self.gt,"dual_offsets":self.offsets,"intersected":self.flags,
                 "center_mm":center,"scale_mm":scale,"resolution":self.mc.resolution}
        vertices,faces = self.converter.get_mesh(frame)
        expected = ((self.gt.float()+self.offsets.float())/self.mc.resolution-.5)*scale
        expected += torch.as_tensor(center,device=expected.device,dtype=expected.dtype)
        # 原生解码仅保留有面片引用的顶点；用实际坐标映射并验证，而非盲目索引。
        if len(vertices)==len(expected) and torch.allclose(vertices,expected,atol=1e-4,rtol=0):
            mapping = torch.arange(len(expected),device=expected.device)
        else:
            from scipy.spatial import cKDTree
            distance,index = cKDTree(expected.cpu().numpy()).query(vertices.cpu().numpy(),k=1)
            if float(distance.max())>1e-4 or len(np.unique(index))!=len(index):
                raise ValueError("FDG vertex mapping ambiguous; refusing geometric supervision")
            mapping = torch.as_tensor(index,device=expected.device,dtype=torch.long)
        faces = mapping[faces.long()]
        pos = self.gt.float()+self.offsets.float()
        tri = pos[faces]
        cross = torch.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0],dim=-1)
        valid = cross.norm(dim=-1)>1e-6
        self.geom_faces = faces[valid]
        self.geom_normals = F.normalize(cross[valid],dim=-1,eps=1e-8)
        if not len(self.geom_faces):
            raise ValueError("no nondegenerate reference FDG triangles")
        edges = torch.cat((self.geom_faces[:,[0,1]],self.geom_faces[:,[1,2]],self.geom_faces[:,[2,0]]))
        self.geom_edges = torch.unique(edges.sort(dim=1).values,dim=0)
        a,b = self.geom_edges.T
        self.geom_edge_vectors = pos[b]-pos[a]
        self.report.update(geometry_faces=len(self.geom_faces),geometry_edges=len(self.geom_edges),
                           excluded_degenerate_faces=int((~valid).sum()),
                           geometry_reference="true_fdg_fixed_faces")
        self.save()

    def geometry_terms(self, offsets):
        """差分监督保留真实边向量，法线监督保持真实局部方向；不做无条件平滑。"""
        pos = self.gt.float()+offsets.float()
        a,b = self.geom_edges.T
        edge = F.smooth_l1_loss(pos[b]-pos[a],self.geom_edge_vectors,beta=.1)
        tri = pos[self.geom_faces]
        cross = torch.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0],dim=-1)
        normals = F.normalize(cross,dim=-1,eps=1e-6)
        dot = (normals*self.geom_normals).sum(-1).clamp(-1,1)
        normal = (1-dot).mean()
        return edge,normal,dot,cross.norm(dim=-1)

    @torch.inference_mode()
    def evaluate(self, model, label, *, export=False):
        """候选完全由输入条件及网络产生；GT 仅用于评估，不用于选择坐标。"""
        model.eval()
        cache = model.encode(self.condition)
        probs = cache["coarse_logits"][0].sigmoid().flatten()
        r, c = self.mc.resolution, self.mc.coarse_resolution
        stride = r//c
        parent_ids = torch.where(probs >= .1)[0]
        parents = self.coords(parent_ids, c)
        children = torch.cartesian_prod(*(torch.arange(stride, device="cuda"),)*3)
        # 分块覆盖全部预测候选，不因生产上限而截断；仅统计，不解码超限网格。
        fine_thresholds = (.1, .2, .3, .4, .5, .7, .85, .95, .98, .99)
        coarse_thresholds = (.1, .2, .3, .4, .5, .7, .85, .95)
        rows = {(a,b): [0,0] for a in coarse_thresholds for b in fine_thresholds}
        for start in range(0, len(parents), 128):
            p = parents[start:start+128]
            coord = (p[:,None]*stride + children[None]).reshape(-1,3)
            scores = model.predict_at_coords(cache, coord[None])["fine_logits"][0].sigmoid()
            hit = self.lookup[self.ids(coord)] >= 0
            coarse_scores = probs[parent_ids[start:start+len(p)]].repeat_interleave(len(children))
            for (a,b), counts in rows.items():
                mask = (coarse_scores >= a) & (scores >= b)
                counts[0] += int(mask.sum())
                counts[1] += int((mask & hit).sum())
        gt_count = len(self.gt)
        coarse_gt = self.batch["coarse_target"][0].bool().flatten()
        sweep = []
        for (a,b),(n,hit) in rows.items():
            cp = probs >= a
            cn = int(cp.sum())
            ci = int((cp & coarse_gt).sum())
            sweep.append({"coarse_threshold":a,"fine_threshold":b,"coarse_cells":cn,
                          "coarse_recall":ci/max(int(coarse_gt.sum()),1),
                          "coarse_precision":ci/max(cn,1),"pred_cells":n,
                          "recall":hit/gt_count,"precision":hit/max(n,1),
                          "iou":hit/max(gt_count+n-hit,1),
                          "within_capacity":0 < n <= self.mc.max_output_cells and
                                             0 < cn <= self.mc.max_coarse_cells})
        # 全真实坐标上的几何回归仅作独立诊断。
        g = [model.predict_at_coords(cache, p[None]) for p in self.gt.split(8192)]
        offsets = torch.cat([x["dual_offsets"][0] for x in g])
        flags = torch.cat([x["intersected_logits"][0] for x in g]).sigmoid() >= .5
        true_flags = self.flags.bool()
        tp = int((flags & true_flags).sum())
        result = {"label":label,"gt_cells":gt_count,"default":next(x for x in sweep if x["coarse_threshold"]==.5 and x["fine_threshold"]==.5),
                  "best_train_threshold":max(sweep,key=lambda x:x["iou"]),
                  "offset_mae_voxel":float((offsets-self.offsets).abs().mean()),
                  "intersection_precision":tp/max(int(flags.sum()),1),
                  "intersection_recall":tp/max(int(true_flags.sum()),1),
                  "threshold_sweep":sweep}
        result["offset_statistics"] = self.offset_stats(offsets)
        edge,normal,dot,area = self.geometry_terms(offsets)
        angle = torch.rad2deg(torch.acos(dot))
        result["geometry_diagnostics"] = {
            "edge_smooth_l1":float(edge),"normal_loss":float(normal),
            "normal_angle_mean_deg":float(angle.mean()),
            "normal_angle_p95_deg":float(torch.quantile(angle,.95)),
            "flipped_face_fraction":float((dot<0).float().mean()),
            "near_degenerate_faces":int((area<=1e-6).sum()),
            "gt_assisted":True}

        if export:
            # 真实连接+预测偏移，独立观察阶梯条纹，不计作自主生成。
            result["gt_assisted_offset_mesh"] = self.mesh_metrics(
                {"valid":True,"coords":self.gt,"dual_offsets":offsets,
                 "intersected_logits":self.flags.float()*40-20},
                label+"_gt_topology_pred_offset")
            error = offsets.float()-self.offsets.float()
            phase = self.gt % stride
            phase_id = phase[:,0]*stride*stride+phase[:,1]*stride+phase[:,2]
            result["offset_phase_mae"] = [
                {"phase":i,"count":int((phase_id==i).sum()),
                 "mae":float(error[phase_id==i].abs().mean())}
                for i in range(stride**3) if bool((phase_id==i).any())]
            # 默认阈值始终报告。训练病例上选择的最佳合法阈值是诊断，
            # 不将其当作已验证的生产阈值，也不改变生产模型配置。
            choices = [("default",result["default"])]
            legal = [x for x in sweep if x["within_capacity"]]
            if legal:
                choices.append(("calibrated",max(legal,key=lambda x:x["iou"])))
            for mode, entry in choices:
                if not entry["within_capacity"]:
                    result[mode+"_mesh"] = {"error":"capacity exceeded or empty"}
                    continue
                old = model.config
                try:
                    model.config = replace(old, structure_threshold=entry["coarse_threshold"],
                                            fine_threshold=entry["fine_threshold"])
                    result[mode+"_mesh"] = self.mesh_metrics(model.predict(self.condition)[0],
                                                              label+"_"+mode)
                    result[mode+"_mesh"]["thresholds"] = entry
                finally:
                    model.config = old
        self.emit(result)
        return result

    def make_query(self, mode, generator):
        """两组使用相同条件、查询数、随机种子；仅改变采样及类别权重。"""
        n = self.report["query_count"]
        if mode.startswith("balanced"):
            # 复现50%正例+局部/全局负例的旧策略；不读取新条件。
            pos = self.gt[torch.randperm(len(self.gt), device="cuda", generator=generator)[:n//2]]
            if len(pos)<n//2:
                pos = self.gt[torch.randint(len(self.gt),(n//2,),device="cuda",generator=generator)]
            negatives = []
            need = n-len(pos)
            r = self.mc.resolution
            while need:
                near = self.gt[torch.randint(len(self.gt),(need,),device="cuda",generator=generator)]
                near = near+torch.randint(-4,5,near.shape,device="cuda",generator=generator)
                uniform = torch.randint(r,(need,3),device="cuda",generator=generator)
                cand = torch.cat((near,uniform))
                cand = cand[((cand>=0)&(cand<r)).all(dim=1)]
                cand = cand[self.lookup[self.ids(cand)]<0][:need]
                negatives.append(cand)
                need -= len(cand)
            query = torch.cat((pos,*negatives))
        else:
            # 真正粗体素子网格及其一环背景。自然正负比例，不强行平衡50%。
            # 半数从真实父格抽取，半数从邻接背景父格抽取，覆盖容易误报的区域。
            p1 = self.active_parents[torch.randint(len(self.active_parents),(n//2,),
                                    device="cuda",generator=generator)]
            p2 = self.shell_parents[torch.randint(len(self.shell_parents),(n-n//2,),
                                    device="cuda",generator=generator)]
            parents = torch.cat((p1,p2))
            stride = self.mc.resolution//self.mc.coarse_resolution
            query = parents*stride + torch.randint(stride,parents.shape,device="cuda",
                                                   generator=generator)
        query = query[torch.randperm(len(query),device="cuda",generator=generator)]
        index = self.lookup[self.ids(query)]
        mask = index>=0
        if not bool(mask.any()):
            raise ValueError("查询中没有真实体素")
        offsets = torch.zeros((len(query),3),device="cuda")
        flags = torch.zeros_like(offsets)
        offsets[mask] = self.offsets[index[mask]]
        flags[mask] = self.flags[index[mask]]
        return {**self.batch,"fine_coords":query[None],"fine_active":mask.float()[None],
                "fdg_target_offsets":offsets[None],"fdg_target_intersected":flags[None]}

    @staticmethod
    def capacity_head(width, hidden, depth, output):
        layers = []
        for _ in range(depth):
            layers.extend((torch.nn.Linear(width,hidden),torch.nn.SiLU()))
            width = hidden
        layers.append(torch.nn.Linear(width,output))
        return torch.nn.Sequential(*layers).cuda()

    def margin_distance(self, points):
        """仅用输入颈缘线，计算到闭合折线的最近距离。"""
        line = self.batch["margin_line"][0].float()
        points = torch.as_tensor(points,device=line.device,dtype=line.dtype)
        direction = line.roll(-1,0)-line
        norm = direction.square().sum(-1).clamp_min(1e-12)
        values = []
        for part in points.split(512):
            delta = part[:,None]-line[None]
            t = ((delta*direction[None]).sum(-1)/norm[None]).clamp(0,1)
            values.append((delta-t[...,None]*direction[None]).square().sum(-1).amin(1).sqrt())
        return torch.cat(values).cpu().numpy() if values else np.empty(0)

    def boundary_points(self,v,f):
        e = np.concatenate((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]))
        e,n = np.unique(np.sort(e,axis=1),axis=0,return_counts=True)
        ids = np.unique(e[n==1])
        p = v[ids]
        return p[self.margin_distance(p)<=self.report["margin_protection_mm"]]

    def split_nonmanifold(self,v,f):
        from cumesh import CuMesh
        mesh = CuMesh()
        mesh.init(torch.as_tensor(v,device="cuda",dtype=torch.float32).contiguous(),
                  torch.as_tensor(f,device="cuda",dtype=torch.int32).contiguous())
        mesh.repair_non_manifold_edges()
        rv,rf = mesh.read()
        return rv.cpu().numpy(),rf.cpu().numpy()

    def fill_local(self,v,f,limit):
        """MeshLib 只填远离输入颈缘且周长受限的完整小环；不平滑原顶点。"""
        from meshlib import mrmeshpy as mr
        from meshlib import mrmeshnumpy as mn
        mesh = SindreMesh([v,f]).to_meshlib
        pts = mn.getNumpyVerts(mesh)
        selected = []
        inventory = []
        for edge in mesh.topology.findHoleRepresentiveEdges():
            ring = mesh.topology.getLeftRing(edge)
            ids = [int(mesh.topology.org(e)) for e in ring]
            if not ids:
                continue
            poly = pts[ids]
            perimeter = float(mesh.holePerimeter(edge))
            margin_min = float(self.margin_distance(poly).min())
            inventory.append({"vertices":len(ids),"perimeter_mm":perimeter,
                              "margin_min_mm":margin_min})
            if margin_min>self.report["margin_protection_mm"] and perimeter<=limit:
                selected.append(edge)
        params = mr.FillHoleParams()
        params.metric = mr.getUniversalMetric(mesh)
        for edge in selected:
            mr.fillHole(mesh,edge,params)
        repaired = SindreMesh(mesh)
        return repaired.vertices,repaired.faces,{"holes":inventory,"selected_holes":len(selected)}

    @torch.inference_mode()
    def fit(self,mode,steps=0,*,arm):
        """不训练：冻结154000步网络，比较自主输出局部修复；GT仅用于最终评估。"""
        set_global_seeds(self.report["seed"])
        model = self.new_model()
        width = model.local_head[0].in_features+42
        model.offset_fourier = self.capacity_head(width,128,1,3)
        model.offset_capacity = self.capacity_head(width,256,4,3)
        model.class_capacity = self.capacity_head(width,256,4,4)
        epoch,initial_loss,_ = load_checkpoint(str(self.project/self.report["initial_checkpoint"]),
                                              model,strict=True,map_location="cpu")
        if epoch!=154000 or not np.isfinite(initial_loss):
            raise ValueError("wrong checkpoint")
        model.predict_at_coords = MethodType(self.predict_trilinear,model)
        model.eval()
        self.pairs = self.neighbor_pairs()
        self.prepare_geometry()
        evaluation = self.evaluate(model,"raw_154000",export=True)
        center,scale = self.converter.get_condition_frame(self.sample["margin_line"].numpy())
        from scipy.spatial import cKDTree
        from time import perf_counter
        for name in ("default","calibrated"):
            choice = evaluation[name+"_mesh"].get("thresholds")
            if not choice:
                self.emit({"label":name,"error":"no valid autonomous prediction"})
                continue
            model.config = replace(self.mc,structure_threshold=choice["coarse_threshold"],
                                   fine_threshold=choice["fine_threshold"])
            pred = model.predict(self.condition)[0]
            v,f = self.converter.get_mesh({"coords":pred["coords"],"center_mm":center,
                    "scale_mm":scale,"resolution":self.mc.resolution},
                    dual_offsets=pred["dual_offsets"],intersected_logits=pred["intersected_logits"])
            v,f = v.cpu().numpy(),f.cpu().numpy()
            raw_protected = self.boundary_points(v,f)
            # 只为距离查询构造拆分代理，不把代理当作原始网格验收结果。
            qv,qf = self.split_nonmanifold(v,f)
            raw_proxy = SindreMesh([qv,qf])
            candidates = [("raw",v,f),("cumesh_split",qv,qf)]
            for method in ("basic","auto"):
                try:
                    repaired = SindreMesh([v,f]).fix_mesh(method=method)
                    candidates.append((method,repaired.vertices,repaired.faces))
                except (RuntimeError,ValueError,TypeError,AttributeError) as exc:
                    self.emit({"label":name+"_"+method,"error":str(exc)})
            def assess(label,rv,rf,extra):
                rv,rf = np.asarray(rv),np.asarray(rf)
                result = self.mesh_metrics(None,name+"_"+label,decoded=(rv,rf))
                item = {"label":name+"_"+label,"thresholds":choice,
                        "gt_assisted":False,"mesh":result,**extra}
                try:
                    protected = self.boundary_points(rv,rf)
                    item["protected_margin_max_shift_mm"] = float(cKDTree(protected).query(raw_protected)[0].max()) if len(protected) and len(raw_protected) else None
                    pv,pf = self.split_nonmanifold(rv,rf)
                    candidate = SindreMesh([pv,pf])
                    _,d1 = candidate.get_closest_point(v,method="meshlib",return_distance=True)
                    _,d2 = raw_proxy.get_closest_point(rv,method="meshlib",return_distance=True)
                    item["raw_shape_p95_mm"] = max(float(np.quantile(d1,.95)),float(np.quantile(d2,.95)))
                    item["raw_shape_max_mm"] = max(float(d1.max()),float(d2.max()))
                    # 保守门禁：只接受拓扑完整且保护颈缘与原自主曲面的候选。
                    shift = item["protected_margin_max_shift_mm"]
                    item["research_pass"] = bool(result.get("topology_pass",False)
                        and result.get("off_margin_boundary_edges",1)==0
                        and shift is not None and shift<=.03
                        and item["raw_shape_p95_mm"]<=.03 and item["raw_shape_max_mm"]<=.20
                        and result.get("surface_p95_mm",1)<=.10
                        and result.get("margin_to_surface_max_mm",1)<=.25)
                except (RuntimeError,ValueError,TypeError,AttributeError) as exc:
                    item["preservation_error"]=str(exc)
                    item["research_pass"]=False
                self.emit(item)
            for label,rv,rf in candidates:
                assess(label,rv,rf,{})
                if label=="raw":
                    continue
                for limit in self.report["hole_perimeters_mm"]:
                    started = perf_counter()
                    trial = label+"_fill_"+str(int(limit*10))
                    try:
                        fv,ff,info = self.fill_local(rv,rf,limit)
                        assess(trial,fv,ff,{**info,"repair_seconds":perf_counter()-started})
                    except (RuntimeError,ValueError,TypeError,AttributeError) as exc:
                        self.emit({"label":name+"_"+trial,"error":str(exc)})
        self.report.update(research_pass_labels=[x["label"] for x in self.report["results"] if x.get("research_pass")])
        self.save()

    def run(self):
        self.save()
        gate = ModelRegression(self.project,self.source,self.output)
        originals = gate.check_data()
        index = self.report["record_index"]
        if index not in originals:
            raise ValueError("original record missing")
        free,total = torch.cuda.mem_get_info()
        budget = max(0, free - max(512*2**20, int(.05*total)))
        if budget<2**30:
            raise RuntimeError("GPU budget too low")
        torch.cuda.set_per_process_memory_fraction(budget/total,device=0)
        self.report["allocator_budget_mib"]=budget/2**20
        self.report.update(gpu_free_mib=free/2**20,gpu_total_mib=total/2**20)
        self.report["gpu"]=torch.cuda.get_device_name(0)
        torch.backends.cudnn.benchmark=False
        self.mc=LightFDGConfig()
        self.converter=CrownFDG(FDGConfig(resolution=self.mc.resolution,padding_ratio=self.mc.padding_ratio))
        ds=FDGDataset(gate.database,resolution=self.mc.resolution,coarse_resolution=self.mc.coarse_resolution,
                      padding_ratio=self.mc.padding_ratio,query_count=self.report["query_count"],jaw_points=4096,
                      augment=False,seed=self.report["seed"])
        try:
            row=ds.reader[index]
            if int(row["source_fdi"])!=36 or int(row["variant_index"])!=0:
                raise ValueError("wrong FDI or variant")
            groups=ds.get_source_groups()
            unique=sorted(set(groups))
            order=torch.randperm(len(unique),generator=torch.Generator().manual_seed(1024)).tolist()
            val={unique[i] for i in order[:max(1,min(len(unique)-1,round(len(unique)*.1)))]}
            if groups[index] in val:
                raise ValueError("record no longer belongs to baseline training split")
            # 10个训练原始病例与3个独立保留病例；按原始组去重，保留FDI覆盖。
            train,holdout = [],[]
            seen = set()
            for i in sorted(originals):
                if groups[i] in seen:
                    continue
                record = ds.reader[i]
                if int(record["variant_index"])!=0:
                    continue
                seen.add(groups[i])
                item = {"record_index":int(i),"source_group":int(groups[i]),"fdi":int(record["source_fdi"])}
                (holdout if groups[i] in val else train).append(item)
            rng = np.random.default_rng(self.report["seed"])
            def choose(items,count,include=None):
                first = [x for x in items if x["record_index"]==include]
                others = [items[i] for i in rng.permutation(len(items)) if items[i]["record_index"]!=include]
                used = {x["fdi"] for x in first}
                for item in others:
                    if len(first)>=count: break
                    if item["fdi"] not in used:
                        first.append(item)
                        used.add(item["fdi"])
                for item in others:
                    if len(first)>=count: break
                    if item not in first: first.append(item)
                return first
            train_cases,heldout_cases = choose(train,10,index),choose(holdout,3)
            if len(train_cases)!=10 or len(heldout_cases)!=3:
                raise ValueError("insufficient original case groups")
            if set(x["source_group"] for x in train_cases)&set(x["source_group"] for x in heldout_cases):
                raise ValueError("source group leakage")
            manifest = {"seed":self.report["seed"],"train":train_cases,"holdout":heldout_cases,
                        "train_groups_total":len(train),"holdout_groups_total":len(holdout),
                        "research_only":True,"training_started":False}
            (self.output/"multi_case_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
            self.emit({"event":"multi_case_manifest","train_cases":len(train_cases),"holdout_cases":len(heldout_cases),
                       "train_fdi":sorted(set(x["fdi"] for x in train_cases)),
                       "holdout_fdi":sorted(set(x["fdi"] for x in heldout_cases)),
                       "group_overlap":0,"training_started":False})
            self.sample=ds[index]
            self.ref_v=np.asarray(row["target_vertices"]).copy()
            self.ref_f=np.asarray(row["target_faces"]).copy()
        finally:
            ds.close()
        SindreMesh([self.ref_v,self.ref_f]).save(str(self.output/"reference.ply"))
        cpu=FDGDataset.collate([self.sample])
        self.batch={k:(v if isinstance(v,list) or k in ("fdg_center_mm","fdg_scale_mm") else v.cuda())
                    for k,v in cpu.items()}
        # 保存真实尺寸用于 loss，网络 size_known=False；评价显式置零，杜绝 GT 泄漏。
        self.batch["size_known"].fill_(False)
        keys=("view_features","jaw","target_position","margin_line","jaw_points","jaw_labels",
              "jaw_present","view_mask","view_scale_mm","size","size_known")
        self.condition={k:self.batch[k] for k in keys}
        self.condition["size"]=torch.zeros_like(self.condition["size"])
        self.gt=self.sample["fdg_coords"].cuda()
        self.offsets=self.sample["fdg_offsets"].cuda()
        self.flags=self.sample["fdg_intersected"].cuda()
        self.lookup=torch.full((self.mc.resolution**3,),-1,dtype=torch.long,device="cuda")
        self.lookup[self.ids(self.gt)]=torch.arange(len(self.gt),device="cuda")
        coarse=self.batch["coarse_target"].bool()
        shell=F.max_pool3d(coarse.float()[:,None],3,1,1)[:,0].bool() & ~coarse
        self.active_parents=torch.nonzero(coarse[0])
        self.shell_parents=torch.nonzero(shell[0])
        if not len(self.shell_parents):
            raise ValueError("empty candidate shell")
        self.report.update(gt_cells=len(self.gt),gt_coarse_cells=len(self.active_parents),
                           background_shell_cells=len(self.shell_parents))
        self.save()
        for arm in self.report["arms"]:
            self.fit("repair_only", steps=0, arm=arm)
        self.report["complete"]=True
        self.save()


if __name__=="__main__":
    experiment=SingleCaseExperiment(Path(os.environ["TF_PROJECT"]),
        Path(os.environ["TF_DB"]),Path(os.environ["TF_RESULTS"]))
    try:
        experiment.run()
    finally:
        experiment.save()
