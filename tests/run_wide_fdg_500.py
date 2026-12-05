"""第20轮：原始多病例权重初始化，100训练病例及原3个保留病例。

沿用现有 WSL2 回归入口、缓存及 SindrePy checkpoint；仅研究，不做网格修复。
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sindre.ai.utils import set_global_seeds, load_checkpoint, save_checkpoint
from sindre.utils3d.sindremesh import SindreMesh
from src.datasets import FDGDataset
from src.losses import CrownFDGLoss
from src.model import LightFDGConfig, LightFDGModel, create_light_fdg_model
from src.utils import CrownFDG, FDGConfig
from tests.run_model_regression import ModelRegression


class WideFDGModel(LightFDGModel):
    """整合已验证的三线性插值、Fourier、宽偏移与分类头，沿用原forward/predict。"""

    def __init__(self,condition_encoder,config):
        super().__init__(condition_encoder,config)
        width = self.local_head[0].in_features+42
        self.offset_fourier = self.capacity_head(width,128,1,3)
        self.offset_capacity = self.capacity_head(width,256,4,3)
        self.class_capacity = self.capacity_head(width,256,4,4)
        for head in (self.offset_fourier,self.offset_capacity,self.class_capacity):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    @staticmethod
    def capacity_head(width,hidden,depth,output):
        layers = []
        for _ in range(depth):
            layers.extend((nn.Linear(width,hidden),nn.SiLU()))
            width = hidden
        return nn.Sequential(*layers,nn.Linear(width,output))

    def predict_at_coords(model, cache, coords):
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



class MultiCaseExperiment:
    """训练和保留验证按原始病例组隔离；所有数据、权重、网格保存在本机。"""

    def __init__(self,project,source,output):
        self.project,self.source,self.output = project,source,output
        self.output.mkdir(parents=True,exist_ok=True)
        self.report = {
            "stage":"multi_case_fit","experiment":"wide_joint_100_cases_500_epochs",
            "research_only":True,"complete":False,"seed":1024,
            "initial_checkpoint":None,
            "source_epoch":0,"initialization":"fresh_to_prevent_holdout_leakage",
            "comparison_run":"46272975062-1","query_seed":155024,
            "manifest":"outputs/regression/runs/46397310169-2/molar6/augmented_manifest.json",
            "initial_step":0,"epochs":500,"steps":1820000,"samples_per_group":20,"batch_size":1,"query_count":32768,
            "jaw_points":4096,"head_lr":3e-4,"backbone_lr":3e-5,"precision":"float32",
            "augment":True,"coarse_threshold":.5,"fine_threshold":.5,
            "offset_weight":1.,"normal_weight":.1,"size_prior_weight":.4,
            "results":[],"independent_holdout_groups":True}
        self.mc = LightFDGConfig()
        self.converter = CrownFDG(FDGConfig(resolution=self.mc.resolution,padding_ratio=self.mc.padding_ratio))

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


    def activate(self,case):
        self.sample,self.ref_v,self.ref_f = case["sample"],case["vertices"],case["faces"]
        cpu = FDGDataset.collate([self.sample])
        self.batch = {k:(v if isinstance(v,list) or k in ("fdg_center_mm","fdg_scale_mm") else v.cuda())
                      for k,v in cpu.items()}
        
        keys = ("view_features","jaw","target_position","margin_line","jaw_points","jaw_labels",
                "jaw_present","view_mask","view_scale_mm","size","size_known")
        self.condition = {k:self.batch[k] for k in keys}
        self.condition["size"] = torch.where(self.batch["size_known"][:,None], self.batch["size"], torch.zeros_like(self.batch["size"]))
        self.gt = self.sample["fdg_coords"].cuda()
        self.offsets = self.sample["fdg_offsets"].cuda()
        self.flags = self.sample["fdg_intersected"].cuda()
        self.lookup = torch.full((self.mc.resolution**3,),-1,dtype=torch.long,device="cuda")
        self.lookup[self.ids(self.gt)] = torch.arange(len(self.gt),device="cuda")
        if "geometry" in case:
            (self.geom_faces,self.geom_normals,self.geom_edges,self.geom_edge_vectors,
             self.negative_pool) = (v.cuda() for v in case["geometry"])

    def prepare_case(self,case):
        self.activate(case)
        self.prepare_geometry()
        r,c = self.mc.resolution,self.mc.coarse_resolution
        stride = r//c
        coarse = self.batch["coarse_target"][0].bool()
        parent_mask = F.max_pool3d(coarse.float()[None,None],3,1,1)[0,0]>0
        parents = torch.nonzero(parent_mask)
        children = torch.cartesian_prod(*(torch.arange(stride,device="cuda"),)*3)
        coords = (parents[:,None]*stride+children[None]).reshape(-1,3)
        negatives = coords[self.lookup[self.ids(coords)]<0]
        if not len(negatives):
            raise ValueError("empty local background")
        case["geometry"] = tuple(v.cpu() for v in (self.geom_faces,self.geom_normals,self.geom_edges,
                            self.geom_edge_vectors,negatives))

    def query(self,model,cache,generator):
        # 全真实活跃体素 + 当前模型的局部难负例及全局随机背景；训练专用。
        need = max(1024,self.report["query_count"]-len(self.gt))
        local_count = need*3//4
        uniform_count = need-local_count
        pool = self.negative_pool
        with torch.no_grad():
            local = pool[torch.randint(len(pool),(local_count*2,),device="cuda",generator=generator)]
            scores = torch.cat([model.predict_at_coords(cache,p[None])["fine_logits"][0]
                                for p in local.split(8192)])
            hard_count = local_count//2
            hard = local[torch.topk(scores,hard_count).indices]
            random = local[torch.randint(len(local),(local_count-hard_count,),device="cuda",generator=generator)]
            # 全局背景的一半来自预测高分粗格，以覆盖远端误报。
            c,r = self.mc.coarse_resolution,self.mc.resolution
            stride = r//c
            parent_ids = torch.topk(cache["coarse_logits"][0].flatten(),min(512,c**3)).indices
            parents = self.coords(parent_ids,c)
            negatives = []
            remaining = uniform_count
            while remaining:
                p = parents[torch.randint(len(parents),(remaining,),device="cuda",generator=generator)]
                near = p*stride+torch.randint(stride,p.shape,device="cuda",generator=generator)
                uniform = torch.randint(r,(remaining,3),device="cuda",generator=generator)
                cand = torch.cat((near,uniform))
                cand = cand[self.lookup[self.ids(cand)]<0][:remaining]
                negatives.append(cand)
                remaining -= len(cand)
            query = torch.cat((self.gt,hard,random,*negatives))
        return query

    def loss(self,model,generator):
        cache = model.encode(self.condition)
        coords = self.query(model,cache,generator)
        # 分块调用限制单次前向峰值；训练时梯度仍回到主干。
        chunks = [model.predict_at_coords(cache,p[None]) for p in coords.split(8192)]
        out = {k:torch.cat([part[k][0] for part in chunks],0) for k in chunks[0]}
        n = len(self.gt)
        coarse = cache["coarse_logits"].float()
        target = self.batch["coarse_target"].float()
        coarse_loss = CrownFDGLoss._safe_bce(coarse,target,20.)+CrownFDGLoss._dice(coarse,target)
        fine = out["fine_logits"].float()
        fine_loss = .5*(F.softplus(-fine[:n]).mean()+F.softplus(fine[n:]).mean())
        flags = out["intersected_logits"].float()
        flag_loss = F.binary_cross_entropy_with_logits(flags[:n],self.flags.float())+.1*F.softplus(flags[n:]).mean()
        offsets = out["dual_offsets"][:n].float()
        offset_loss = F.smooth_l1_loss(offsets,self.offsets.float(),beta=.1)
        _,normal,_,_ = self.geometry_terms(offsets)
        size_prior = F.smooth_l1_loss(cache["predicted_size"].float(),self.batch["size"].float(),beta=.2)
        total = coarse_loss+fine_loss+flag_loss+offset_loss+.1*normal+.4*size_prior
        return total,{"coarse":coarse_loss,"fine":fine_loss,"intersection":flag_loss,
                      "offset":offset_loss,"normal":normal,"size_prior":size_prior,
                      "offset_mae":(offsets-self.offsets).abs().mean()}

    @torch.no_grad()
    def evaluate_case(self,model,case,step):
        self.activate(case)
        tag = f"{case['split']}_{case['slot']:02d}_{step}"
        if step==self.report["initial_step"]:
            SindreMesh([self.ref_v,self.ref_f]).save(str(self.output/(f"{case['split']}_{case['slot']:02d}_reference.ply")))
        # 预测使用固定0.5阈值；不使用真实坐标、标签或尺寸决定输出。
        item = {"label":tag,"split":case["split"],"slot":case["slot"],"fdi":case["fdi"],"step":step,
                "coarse_threshold":.5,"fine_threshold":.5,"gt_cells":len(self.gt)}
        cache = model.encode(self.condition)
        parts = [model.predict_at_coords(cache,p[None]) for p in self.gt.split(8192)]
        offset = torch.cat([p["dual_offsets"][0] for p in parts])
        flags = torch.cat([p["intersected_logits"][0] for p in parts])>=0
        truth = self.flags.bool()
        tp = int((flags&truth).sum())
        item.update(offset_mae_voxel=float((offset-self.offsets).abs().mean()),
                    intersection_precision_on_gt=tp/max(int(flags.sum()),1),
                    intersection_recall_on_gt=tp/max(int(truth.sum()),1))
        try:
            pred = model.predict(self.condition)[0]
            count = len(pred["coords"])
            hits = int((self.lookup[self.ids(pred["coords"])]>=0).sum()) if count else 0
            item.update(pred_cells=count,iou=hits/max(len(self.gt)+count-hits,1),
                        precision=hits/max(count,1),recall=hits/len(self.gt))
            item["mesh"] = self.mesh_metrics(pred,tag)
        except (ValueError,RuntimeError) as exc:
            if isinstance(exc,torch.cuda.OutOfMemoryError):
                raise
            item["prediction_error"] = str(exc)
            item["iou"] = 0.
        self.emit(item)
        return item

    @torch.no_grad()
    def evaluate_all(self,model,cases,step):
        model.eval()
        rows = [self.evaluate_case(model,case,step) for case in cases]
        for split in ("train","holdout"):
            selected = [x for x in rows if x["split"]==split]
            mesh = [x["mesh"] for x in selected if "surface_p95_mm" in x.get("mesh",{})]
            self.emit({"event":"split_summary","split":split,"step":step,"cases":len(selected),
                       "mean_iou":float(np.mean([x.get("iou",0.) for x in selected])),
                       "mean_offset_mae_voxel":float(np.mean([x["offset_mae_voxel"] for x in selected])),
                       "mean_intersection_precision_on_gt":float(np.mean([x["intersection_precision_on_gt"] for x in selected])),
                       "mean_intersection_recall_on_gt":float(np.mean([x["intersection_recall_on_gt"] for x in selected])),
                       "decoded_cases":len(mesh),"topology_pass_count":sum(bool(x.get("topology_pass")) for x in mesh),
                       "decoded_mean_surface_p95_mm":float(np.mean([x["surface_p95_mm"] for x in mesh])) if mesh else None,
                       "prediction_failures":len(selected)-len(mesh)})
        model.train()

    @torch.no_grad()
    def evaluate_degraded(self, model, cases, step):
        model.eval()
        for mode, offset in (("views_without_jaw",100),("jaw_without_views",200),("margin_only",300)):
            rows = []
            for case in cases:
                if case["split"] != "holdout":
                    continue
                sample = dict(case["sample"])
                if mode != "jaw_without_views":
                    for k in ("jaw_points","jaw_labels","jaw_present"):
                        sample[k] = torch.zeros_like(sample[k])
                if mode != "views_without_jaw":
                    for k in ("view_features","view_mask","view_scale_mm"):
                        sample[k] = torch.zeros_like(sample[k])
                sample["size_known"] = torch.tensor(False)
                result = self.evaluate_case(model,{**case,"slot":case["slot"]+offset,"sample":sample},step)
                rows.append(result)
            meshes = [x["mesh"] for x in rows if "surface_p95_mm" in x.get("mesh",{})]
            self.emit({"event":"degraded_holdout_summary","mode":mode,"step":step,"cases":len(rows),
                       "mean_iou":float(np.mean([x.get("iou",0.) for x in rows])),
                       "decoded_cases":len(meshes),"topology_pass_count":sum(bool(x.get("topology_pass")) for x in meshes),
                       "surface_p95_mm":float(np.mean([x["surface_p95_mm"] for x in meshes])) if meshes else None})
        model.train()

    def prepare_augmented_bank(self, ds, train):
        """先固定增强条件，复用原始 FDG 监督；训练阶段不重复渲染或增强。"""
        from collections import Counter
        import hashlib
        import shutil
        root = self.output / "augmented_conditions"
        root.mkdir(parents=True, exist_ok=True)
        keys = ("view_features","view_mask","view_scale_mm","jaw_points","jaw_labels","jaw_present","size_known")
        target_keys = ("margin_line","size","fdg_coords","fdg_offsets","fdg_intersected","fdg_center_mm","fdg_scale_mm","coarse_target")
        ds.query_count = 4  # 训练 loss 自行生成完整 32768 查询，不重复生成 Dataset 查询
        bank, counts = [], Counter()
        view_hashes = set()
        for gi, case in enumerate(train):
            idx = case["record_index"]
            row = ds.reader[idx]
            scans = sorted(str(k) for k in np.asarray(row.get("scan_keys",[])).reshape(-1))
            # 已经预计算的原始、大小范围裁剪、局部及预备体扫描条件。
            for slot in range(self.report["samples_per_group"]):
                ds.rng = np.random.default_rng(self.report["seed"] + idx*1009 + slot)
                if slot == 0:
                    sample, mode = case["sample"], "original"
                elif slot <= 10 and scans:
                    key = scans[(slot-1)%len(scans)]
                    sample, mode = ds[(idx,True,key)], "cached_crop_" + key.rsplit("_",2)[1]
                else:
                    sample, mode = ds[(idx,True)], "random_degraded"
                if slot in (14,15,18,19):
                    sample = dict(sample)
                    sample["jaw_points"] = torch.zeros_like(sample["jaw_points"])
                    sample["jaw_labels"] = torch.zeros_like(sample["jaw_labels"])
                    sample["jaw_present"] = torch.tensor(False)
                    mode = "views_without_jaw"
                if slot in (16,17,18,19):
                    sample = dict(sample)
                    for k in ("view_features","view_mask","view_scale_mm"):
                        sample[k] = torch.zeros_like(sample[k])
                    mode = "margin_only" if not bool(sample["jaw_present"]) else "jaw_without_views"
                if slot in (16,17) and not bool(sample["jaw_present"]):
                    sample["jaw_points"] = case["sample"]["jaw_points"].clone()
                    sample["jaw_labels"] = case["sample"]["jaw_labels"].clone()
                    sample["jaw_present"] = case["sample"]["jaw_present"].clone()
                    mode = "jaw_without_views" if bool(sample["jaw_present"]) else "margin_only"
                if slot >= 14:
                    sample["size_known"] = torch.tensor(False)
                for key in target_keys:
                    if not torch.equal(sample[key],case["sample"][key]):
                        raise ValueError("augmentation changed supervised target: "+key)
                condition = {k:sample[k].clone() for k in keys if k!="view_features"}
                view = sample["view_features"].contiguous()
                digest = hashlib.sha256(view.numpy().tobytes()).hexdigest()
                view_path = root / ("view_"+digest+".pt")
                if digest not in view_hashes:
                    if shutil.disk_usage(root).free < 2*2**30:
                        raise RuntimeError("insufficient disk for augmentation cache")
                    torch.save(view,view_path)
                    view_hashes.add(digest)
                condition["view_file"] = view_path.name
                condition_path = root / f"condition_{gi:03d}_{slot:02d}.pt"
                torch.save(condition,condition_path)
                counts[mode] += 1
                bank.append({"group_index":gi,"slot":slot,"condition_file":condition_path.name,"mode":mode})
            if (gi+1)%10==0:
                self.emit({"event":"augmentation_progress","groups":gi+1,"samples":len(bank),"modes":dict(counts)})
        if not all(counts[k]>0 for k in ("original","margin_only","jaw_without_views","views_without_jaw")) or not any(k.startswith("cached_crop_") for k in counts):
            raise RuntimeError("required degraded input/crop coverage missing")
        manifest = {"samples":bank,"counts":dict(counts),"groups":len(train),"unique_views":len(view_hashes),"complete":True}
        (root/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
        self.emit({"event":"augmentation_complete","samples":len(bank),"groups":len(train),"modes":dict(counts),"unique_views":len(view_hashes)})
        return bank

    def load_augmented_case(self, train, entry):
        root = self.output / "augmented_conditions"
        base = train[entry["group_index"]]
        condition = torch.load(root/entry["condition_file"],map_location="cpu",weights_only=True)
        view_file = condition.pop("view_file")
        condition["view_features"] = torch.load(root/view_file,map_location="cpu",weights_only=True)
        return {**base,"sample":{**base["sample"],**condition}}

    @torch.no_grad()
    def evaluate_molar_conditions(self, model, entries, step, load_case):
        model.eval()
        from collections import defaultdict
        rows = defaultdict(list)
        for entry in entries:
            case = load_case(self,entry,evaluation=True)
            item = self.evaluate_case(model,case,step)
            rows[entry["mode"]].append(item)
        for mode, items in rows.items():
            meshes=[x["mesh"] for x in items if "surface_p95_mm" in x.get("mesh",{})]
            self.emit({"event":"molar6_holdout_summary","mode":mode,"step":step,"cases":len(items),
                       "mean_iou":float(np.mean([x.get("iou",0.) for x in items])),
                       "decoded_cases":len(meshes),"topology_pass_count":sum(bool(x.get("topology_pass")) for x in meshes),
                       "surface_p95_mm":float(np.mean([x["surface_p95_mm"] for x in meshes])) if meshes else None})
        model.train()

    def run(self):
        set_global_seeds(self.report["seed"])
        free,total = torch.cuda.mem_get_info()
        budget = max(0,free-max(512*2**20,int(.05*total)))
        if budget<2**30:
            raise RuntimeError("GPU budget too low")
        torch.cuda.set_per_process_memory_fraction(budget/total,device=0)
        self.report.update(gpu=torch.cuda.get_device_name(0),gpu_free_mib=free/2**20,
                           gpu_total_mib=total/2**20,allocator_budget_mib=budget/2**20)
        torch.backends.cudnn.benchmark=False
        from tests.molar6_fdg_data import prepare_molar6, load_molar6_case
        cases,bank,held = prepare_molar6(self)
        self.report.update(experiment="molar6_wide_fdg_500",steps=len(bank)*500,
                           train_groups=200,holdout_groups=20,train_conditions=len(bank),
                           holdout_conditions=len(held),initialization="fresh_to_prevent_holdout_leakage")
        self.save()
        train = [x for x in cases if x["split"]=="train"]
        monitor_entries = [x for x in held if x["mode"] in
                           ("full","line_only","line_sparse","line_noise","radius_8","missing_neighbor","preparation_only")]
        self.emit({"event":"manifest_verified","train_cases":len(train),"holdout_cases":len(cases)-len(train),
                   "train_conditions":len(bank),"holdout_conditions":len(held),"group_overlap":0})
        sample = load_molar6_case(self,train[0])["sample"]
        base = create_light_fdg_model(image_dim=sample["view_features"].shape[-1],
                   margin_points=sample["margin_line"].shape[0],config=self.mc)
        model = WideFDGModel(base.condition_encoder,self.mc)
        missing,unexpected = model.load_state_dict(base.state_dict(),strict=False)
        prefixes = ("offset_fourier.","offset_capacity.","class_capacity.")
        expected = {k for k in model.state_dict() if k.startswith(prefixes)}
        if set(missing)!=expected or unexpected:
            raise RuntimeError("unexpected WideFDG architecture difference")
        del base
        model = model.cuda()
        epoch = 0
        self.emit({"event":"initialization_verified","model":"WideFDGModel",
                   "fresh_initialization":True,"no_prior_training_group_leakage":True})
        heads,backbone = [],[]
        for name,p in model.named_parameters():
            (heads if name.startswith(("offset_fourier.","offset_capacity.","class_capacity.","coarse_head.","local_head.")) else backbone).append(p)
        opt = torch.optim.AdamW([{"params":backbone,"lr":self.report["backbone_lr"]},
                                 {"params":heads,"lr":self.report["head_lr"]}],weight_decay=.01,betas=(.9,.95))
        generator = torch.Generator(device="cuda").manual_seed(self.report["query_seed"])
        rng = np.random.default_rng(self.report["seed"])
        self.report.update(model_parameters=sum(p.numel() for p in model.parameters()),
                           trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
        monitor = [load_molar6_case(self,e,evaluation=True) for e in train[:10]+[x for x in cases if x["split"]=="holdout"]]
        resume_dir = self.project/"outputs"/"training"/("molar6-wide-fdg-aug500-"+os.environ.get("GITHUB_RUN_ID",self.output.name))
        resume_dir.mkdir(parents=True,exist_ok=True)
        resume_file = resume_dir/"resume.pt"
        start_step = 0
        if resume_file.exists():
            state = torch.load(resume_file,map_location="cpu",weights_only=True)
            if state["bank_size"]!=len(bank) or state["step"]%len(bank)!=0 or state["step"]>self.report["steps"]:
                raise ValueError("invalid epoch checkpoint")
            model.load_state_dict(state["model"],strict=True)
            opt.load_state_dict(state["optimizer"])
            start_step = state["step"]
            del state
            self.emit({"event":"resume","step":start_step,"epoch":start_step//len(bank)})
        self.evaluate_all(model,monitor,start_step)
        self.evaluate_molar_conditions(model,monitor_entries,start_step,load_molar6_case)
        torch.cuda.reset_peak_memory_stats()
        started = perf_counter()
        accum = {}
        step = start_step
        for step in range(start_step+1,self.report["steps"]+1):
            i = (step-epoch-1)%len(bank)
            if i==0:
                epoch_seed = self.report["seed"] + (step-1)//len(bank)
                set_global_seeds(epoch_seed)
                generator.manual_seed(self.report["query_seed"] + (step-1)//len(bank))
                order = np.random.default_rng(epoch_seed).permutation(len(bank))
            case = load_molar6_case(self,bank[int(order[i])])
            self.activate(case)
            opt.zero_grad(set_to_none=True)
            loss,terms = self.loss(model,generator)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("nonfinite joint loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            for k,value in {"loss":loss,**terms}.items():
                accum[k] = accum.get(k,0.)+float(value.detach())
            if (step-epoch)%100==0:
                self.emit({"event":"training","step":step,"epoch":(step-epoch)//len(bank),"epochs":self.report["epochs"],"epoch_step":(step-epoch-1)%len(bank)+1,"losses":{k:v/100 for k,v in accum.items()},
                           "peak_allocated_mib":torch.cuda.max_memory_allocated()/2**20,
                           "peak_reserved_mib":torch.cuda.max_memory_reserved()/2**20,
                           "elapsed_seconds":perf_counter()-started})
                accum = {}
            if step%len(bank)==0:
                tmp = resume_file.with_suffix(".tmp")
                torch.save({"model":model.state_dict(),"optimizer":opt.state_dict(),"step":step,"bank_size":len(bank)},tmp)
                tmp.replace(resume_file)
            if step%(20*len(bank))==0:
                save_checkpoint(save_path=str(self.output/f"joint_{step}.pt"),network=model,optimizer=opt,
                                loss=float(loss.detach()),curr_iter=step,save_best_only=False,
                                extra_info={"fdg_schema":"toothforge3d_fdg_v3","model_config":asdict(self.mc),
                                    "model_class":"WideFDGModel","feature_sampling":"trilinear",
                                    "offset_fourier":True,"offset_capacity":True,"class_capacity":True,
                                    "wide_hidden":256,"wide_layers":4,"class_hidden":256,"class_layers":4,
                                    "experiment":"molar6_wide_fdg_500","research_only":True,
                                    "source_epoch":0,
                                    "query_seed":self.report["query_seed"],"seed":self.report["seed"]})
                self.evaluate_all(model,monitor,step)
                self.evaluate_molar_conditions(model,held if step==self.report["steps"] else monitor_entries,step,load_molar6_case)
        self.report.update(complete=True,completed_epochs=(step-epoch)//len(bank),elapsed_seconds=perf_counter()-started)
        self.save()


if __name__=="__main__":
    # Explicit one-shot inference task; do not enter the training loop.
    if os.environ.get("GITHUB_ACTIONS") == "true":
        import subprocess
        message = subprocess.check_output(["git", "log", "-1", "--format=%B"], text=True)
        if "[train-encoder-wide]" in message.splitlines():
            from tests.train_encoder_wide import main
            main()
            raise SystemExit(0)
        if "[train-canonical-surface-pilot]" in message.splitlines():
            from tests.train_canonical_surface_pilot import main
            main()
            raise SystemExit(0)
        if "[train-canonical-recall-margin]" in message.splitlines():
            from tests.train_canonical_recall_margin import main
            main()
            raise SystemExit(0)
        if "[train-canonical-augmentations]" in message.splitlines():
            from tests.train_canonical_augmentations import main
            main()
            raise SystemExit(0)
        if "[prepare-canonical-augmentations]" in message.splitlines():
            from tests.prepare_canonical_augmentations import main
            main()
            raise SystemExit(0)
        if "[train-canonical-full-originals]" in message.splitlines():
            from tests.train_canonical_full_originals import main
            main()
            raise SystemExit(0)
        if "[prepare-canonical-full]" in message.splitlines():
            from tests.prepare_canonical_full import main
            main()
            raise SystemExit(0)
        if "[finetune-canonical-precision]" in message.splitlines():
            from tests.finetune_canonical_precision import main
            main()
            raise SystemExit(0)
        if "[audit-preparation-center]" in message.splitlines():
            from tests.audit_preparation_center import main
            main()
            raise SystemExit(0)
        if "[finetune-canonical-pilot]" in message.splitlines():
            from tests.finetune_canonical_pilot import main
            main()
            raise SystemExit(0)
        if "[audit-ai-conditions]" in message.splitlines():
            from tests.audit_ai_conditions import main
            main()
            raise SystemExit(0)
        if "[template-geometric-pilot]" in message.splitlines():
            from tests.template_geometric_pilot import main
            main()
            raise SystemExit(0)
        if "[finetune-spatial-residual]" in message.splitlines():
            from tests.finetune_spatial_residual import main
            main()
            raise SystemExit(0)
        if "[diagnose-condition-sensitivity]" in message.splitlines():
            from tests.diagnose_condition_sensitivity import main
            main()
            raise SystemExit(0)
        if "[finetune-fdg-pilot]" in message.splitlines():
            from tests.finetune_fdg_pilot import main
            main()
            raise SystemExit(0)
        if "[repair-fdg-oracle]" in message.splitlines():
            from tests.repair_fdg_oracle import main
            main()
            raise SystemExit(0)
        if "[diagnose-fdg-components]" in message.splitlines():
            from tests.diagnose_fdg_components import main
            main()
            raise SystemExit(0)
        if "[collect-one-pair]" in message.splitlines():
            from tests.collect_one_pair import main
            main()
            raise SystemExit(0)
        if "[compare-last-best]" in message.splitlines():
            from tests.compare_wide_fdg_checkpoints import main
            main()
            raise SystemExit(0)
    experiment = MultiCaseExperiment(Path(os.environ["TF_PROJECT"]),Path(os.environ["TF_DB"]),Path(os.environ["TF_RESULTS"]))
    try:
        experiment.run()
    finally:
        experiment.save()
