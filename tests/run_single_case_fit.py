"""第26轮：偏移饱和梯度辅助监督单因素消融。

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
                "offset_logits":raw[...,1:4],
                "intersected_logits":flags}



class SpatialFDGModel(WideFDGModel):
    """从同颌扫描和颈缘生成局部空间特征；视图使用条件注意力。"""

    def __init__(self,condition_encoder,config):
        super().__init__(condition_encoder,config)
        ch = config.base_channels
        self.spatial_geometry = nn.Sequential(
            nn.Conv3d(9,ch,3,padding=1),nn.GroupNorm(4,ch),nn.SiLU(),
            nn.Conv3d(ch,ch,3,padding=1),nn.GroupNorm(4,ch),nn.SiLU())
        self.spatial_query = nn.Conv3d(ch+3,32,1)
        self.spatial_view_projection = nn.Linear(config.hidden_dim,32)
        self.spatial_attention = nn.MultiheadAttention(32,4,batch_first=True)
        self.spatial_residual = nn.Sequential(
            nn.Conv3d(ch+32,ch,3,padding=1),nn.GroupNorm(4,ch),nn.SiLU(),
            nn.Conv3d(ch,ch,1))
        nn.init.zeros_(self.spatial_residual[-1].weight)
        nn.init.zeros_(self.spatial_residual[-1].bias)

    def encode(self,batch):
        # 捕获原编码器的同一次输出，避免重复运行随机PTv3。
        captured = {}
        def capture(module,args,result):
            captured["condition"] = result
        handle = self.condition_encoder.register_forward_hook(capture)
        try:
            cache = super().encode(batch)
        finally:
            handle.remove()
        conditions = captured["condition"]
        local = self.spatial_geometry(batch["spatial_map"])
        vol = self.grid.expand(len(local),-1,-1,-1,-1)
        q = self.spatial_query(F.avg_pool3d(torch.cat((local,vol),dim=1),2))
        b,dim,x,y,z = q.shape
        q = q.flatten(2).transpose(1,2)
        count = self.condition_encoder.missing_view.shape[1]*self.condition_encoder.missing_view.shape[2]
        tokens = self.spatial_view_projection(conditions["tokens"][:,:count])
        attended,_ = self.spatial_attention(q,tokens,tokens,
                    key_padding_mask=~conditions["mask"][:,:count],need_weights=False)
        attended = attended.transpose(1,2).reshape(b,dim,x,y,z)
        attended = F.interpolate(attended,size=local.shape[-3:],mode="trilinear",align_corners=False)
        cache["volume"] = cache["volume"]+self.spatial_residual(torch.cat((local,attended),dim=1))
        cache["coarse_logits"] = self.coarse_head(cache["volume"])[:,0]
        return cache


class MultiCaseExperiment:
    """训练和保留验证按原始病例组隔离；所有数据、权重、网格保存在本机。"""

    def __init__(self,project,source,output):
        self.project,self.source,self.output = project,source,output
        self.output.mkdir(parents=True,exist_ok=True)
        self.report = {
            "stage":"spatial_condition_ablation","experiment":"spatial_condition_augmentation",
            "research_only":True,"complete":False,"seed":1024,
            "initial_checkpoint":"outputs/regression/runs/46289688525-1/spatial_fusion_14000.pt",
            "initial_step":14000,"steps":12000,"batch_size":1,"query_count":32768,
            "jaw_points":4096,"head_lr":3e-4,"backbone_lr":3e-5,"precision":"float32",
            "query_seed":155024,"augment":False,"coarse_threshold":.5,"fine_threshold":.5,
            "manifest":"outputs/regression/runs/46278601185-1/multi_case_manifest.json",
            "arms":["augmentation_control","condition_augmentation"],"offset_logit_weight":0.,
            "variant_probability":.25,"results":[]}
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


    @torch.no_grad()
    def make_spatial_map(self,sample):
        """颈缘近邻向量/距离、扫描密度/法线、扫描可用标记；无GT输入。"""
        c = self.mc.coarse_resolution
        margin = sample["margin_line"].cuda().float()
        center,scale = self.converter.get_condition_frame(sample["margin_line"].numpy())
        center = torch.as_tensor(center,device="cuda",dtype=torch.float32)
        axis = (torch.arange(c,device="cuda",dtype=torch.float32)+.5)/c-.5
        xyz = torch.cartesian_prod(axis,axis,axis)*scale+center
        dist,nearest = torch.cdist(xyz,margin).min(dim=1)
        margin_feature = torch.cat(((margin[nearest]-xyz)/10.,dist[:,None]/10.),dim=1)
        count = torch.zeros(c**3,device="cuda")
        normals = torch.zeros(c**3,3,device="cuda")
        present = bool(sample["jaw_present"])
        if present:
            points = sample["jaw_points"].cuda().float()
            index = torch.floor(((points[:,:3]-center)/scale+.5)*c).long()
            valid = ((index>=0)&(index<c)).all(dim=1)
            index = index[valid]
            ids = index[:,0]*c*c+index[:,1]*c+index[:,2]
            count.index_add_(0,ids,torch.ones(len(ids),device="cuda"))
            normals.index_add_(0,ids,points[valid,3:6])
        density = F.avg_pool3d(count.reshape(1,1,c,c,c),3,1,1)*27.
        summed = F.avg_pool3d(normals.T.reshape(1,3,c,c,c),3,1,1)*27.
        feature = torch.cat((margin_feature.T.reshape(1,4,c,c,c),
                            torch.log1p(density),summed/density.clamp_min(1.),
                            torch.full_like(density,float(present))),dim=1)
        if not bool(torch.isfinite(feature).all()):
            raise ValueError("invalid local spatial map")
        return feature.cpu(),int(count.sum().item()),present

    def activate(self,case):
        self.sample,self.ref_v,self.ref_f = case["sample"],case["vertices"],case["faces"]
        cpu = FDGDataset.collate([self.sample])
        self.batch = {k:(v if isinstance(v,list) or k in ("fdg_center_mm","fdg_scale_mm") else v.cuda())
                      for k,v in cpu.items()}
        explicit_variant = bool(case.get("variant",False))
        self.batch["size_known"].fill_(explicit_variant)
        keys = ("view_features","jaw","target_position","margin_line","jaw_points","jaw_labels",
                "jaw_present","view_mask","view_scale_mm","size","size_known")
        self.condition = {k:self.batch[k] for k in keys}
        if not explicit_variant:
            self.condition["size"] = torch.zeros_like(self.condition["size"])
        self.condition["spatial_map"] = case["spatial_map"].cuda()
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
        coarse_weight = 20.
        coarse_loss = CrownFDGLoss._safe_bce(coarse,target,coarse_weight)+CrownFDGLoss._dice(coarse,target)
        fine = out["fine_logits"].float()
        fine_positive = 2.
        fine_loss = (fine_positive*F.softplus(-fine[:n]).mean()+F.softplus(fine[n:]).mean())/(fine_positive+1.)
        flags = out["intersected_logits"].float()
        truth = self.flags.float()
        flag_positive = 2.
        flag_weights = 1. + (flag_positive-1.)*truth
        flag_loss = (F.binary_cross_entropy_with_logits(flags[:n],truth,reduction="none")*flag_weights).sum()/flag_weights.sum().clamp_min(1.)+.1*F.softplus(flags[n:]).mean()
        offsets = out["dual_offsets"][:n].float()
        offset_loss = F.smooth_l1_loss(offsets,self.offsets.float(),beta=.1)
        # 辅助监督作用于sigmoid之前的logits，避免严重预测误差时梯度被sigmoid压缩。
        # 连续软目标使用原解码映射的逆归一化，越界目标单独记录，不用裁剪掩盖误差。
        target_probability = (self.offsets.float()+.5)*.5
        valid = (target_probability>=0.) & (target_probability<=1.)
        raw_offset = out["offset_logits"][:n].float()
        target_probability = target_probability.clamp(0.,1.)
        offset_logit_loss = (F.binary_cross_entropy_with_logits(
            raw_offset,target_probability,reduction="none")*valid).sum()/valid.sum().clamp_min(1)
        offset_weight = 0.
        _,normal,_,_ = self.geometry_terms(offsets)
        size_prior = (F.smooth_l1_loss(cache["predicted_size"].float(),self.batch["size"].float(),beta=.2)
                      if bool(self.batch["size_prior_mask"].all()) else cache["predicted_size"].sum()*0.)
        total = coarse_loss+fine_loss+flag_loss+offset_loss+offset_weight*offset_logit_loss+.1*normal+.4*size_prior
        return total,{"coarse":coarse_loss,"fine":fine_loss,"intersection":flag_loss,
                      "offset":offset_loss,"offset_logit_bce":offset_logit_loss,
                      "offset_target_out_of_range":1.-valid.float().mean(),
                      "normal":normal,"size_prior":size_prior,
                      "offset_mae":(offsets-self.offsets).abs().mean()}

    @torch.no_grad()
    def evaluate_case(self,model,case,step):
        self.activate(case)
        tag = f"{self.arm}_{case['split']}_{case['slot']:02d}_{step}"
        if step==self.report["initial_step"]:
            SindreMesh([self.ref_v,self.ref_f]).save(str(self.output/(f"{case['split']}_{case['slot']:02d}_reference.ply")))
        # 预测使用固定0.5阈值；不使用真实坐标、标签或尺寸决定输出。
        item = {"label":tag,"arm":self.arm,"split":case["split"],"slot":case["slot"],"fdi":case["fdi"],"step":step,
                "coarse_threshold":.5,"fine_threshold":.5,"gt_cells":len(self.gt)}
        cache = model.encode(self.condition)
        coarse = cache["coarse_logits"][0]>=0
        gt_coarse = self.batch["coarse_target"][0].bool()
        item["coarse_recall"] = float((coarse & gt_coarse).sum()/gt_coarse.sum().clamp_min(1))
        parts = [model.predict_at_coords(cache,p[None]) for p in self.gt.split(8192)]
        offset = torch.cat([p["dual_offsets"][0] for p in parts])
        flags = torch.cat([p["intersected_logits"][0] for p in parts])>=0
        truth = self.flags.bool()
        tp = int((flags&truth).sum())
        item.update(offset_mae_voxel=float((offset-self.offsets).abs().mean()),
                    offset_saturation=float(((offset<-.45)|(offset>1.45)).float().mean()),
                    gt_cell_fine_recall=float(torch.cat([p["fine_logits"][0] for p in parts]).ge(0).float().mean()),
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
        rows = []
        for case in cases:
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                torch.manual_seed(self.report["seed"]+case["slot"])
                rows.append(self.evaluate_case(model,case,step))
        for split in ("train","holdout","extra_holdout"):
            selected = [x for x in rows if x["split"]==split]
            if not selected:
                continue
            mesh = [x["mesh"] for x in selected if "surface_p95_mm" in x.get("mesh",{})]
            self.emit({"event":"split_summary","arm":self.arm,"split":split,"step":step,"cases":len(selected),
                       "mean_iou":float(np.mean([x.get("iou",0.) for x in selected])),
                       "mean_offset_mae_voxel":float(np.mean([x["offset_mae_voxel"] for x in selected])),
                       "mean_coarse_recall":float(np.mean([x["coarse_recall"] for x in selected])),
                       "mean_gt_cell_fine_recall":float(np.mean([x["gt_cell_fine_recall"] for x in selected])),
                       "mean_offset_saturation":float(np.mean([x["offset_saturation"] for x in selected])),
                       "mean_intersection_precision_on_gt":float(np.mean([x["intersection_precision_on_gt"] for x in selected])),
                       "mean_intersection_recall_on_gt":float(np.mean([x["intersection_recall_on_gt"] for x in selected])),
                       "decoded_cases":len(mesh),"topology_pass_count":sum(bool(x.get("topology_pass")) for x in mesh),
                       "decoded_mean_surface_p95_mm":float(np.mean([x["surface_p95_mm"] for x in mesh])) if mesh else None,
                       "prediction_failures":len(selected)-len(mesh)})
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
        gate = ModelRegression(self.project,self.source,self.output)
        originals = set(gate.check_data())
        manifest = json.loads((self.project/self.report["manifest"]).read_text())
        ds = FDGDataset(gate.database,resolution=self.mc.resolution,coarse_resolution=self.mc.coarse_resolution,
                        padding_ratio=self.mc.padding_ratio,query_count=self.report["query_count"],
                        jaw_points=self.report["jaw_points"],augment=False,size_dropout=1.,seed=self.report["seed"])
        cases = []
        variants = {}
        try:
            groups = ds.get_source_groups()
            unique = sorted(set(groups))
            order = torch.randperm(len(unique),generator=torch.Generator().manual_seed(1024)).tolist()
            val = {unique[i] for i in order[:max(1,min(len(unique)-1,round(len(unique)*.1)))]}
            training_groups = {x["source_group"] for x in manifest["train"]}
            if len(training_groups)!=100 or training_groups & val or len(manifest["holdout"])!=3:
                raise ValueError("invalid round 20 manifest")
            seen = set()
            def add(idx,split):
                row = ds.reader[idx]
                group = groups[idx]
                if idx not in originals or group in seen or int(row["variant_index"])!=0:
                    raise ValueError("duplicate or invalid source group")
                if (group in val)!=(split!="train"):
                    raise ValueError("group split mismatch")
                seen.add(group)
                cases.append({"split":split,"slot":len(cases),"fdi":int(row["source_fdi"]),
                              "record_index":idx,"group":group,
                              "sample":ds[idx],"vertices":np.asarray(row["target_vertices"]).copy(),
                              "faces":np.asarray(row["target_faces"]).copy()})
            for split in ("train","holdout"):
                for entry in manifest[split]:
                    idx = int(entry["record_index"])
                    if groups[idx]!=entry["source_group"] or int(ds.reader[idx]["source_fdi"])!=entry["fdi"]:
                        raise ValueError("manifest mismatch")
                    add(idx,split)
            for idx in sorted(originals):
                if groups[idx] in val and groups[idx] not in seen and int(ds.reader[idx]["variant_index"])==0:
                    add(idx,"extra_holdout")
            # 已通过315记录的历史几何门禁；只从100个训练组取配对尺寸变体。
            ds.query_count = 4  # 实际训练查询由 self.query() 生成，不重复采样32768点。
            original_by_group = {x["group"]:x for x in cases if x["split"]=="train"}
            for idx,group in enumerate(groups):
                if group not in original_by_group:
                    continue
                row = ds.reader[idx]
                if int(row["variant_index"])==0:
                    continue
                original = original_by_group[group]
                sample = ds[idx]
                if (not bool(sample["size_known"]) or bool(sample["size_prior_mask"])
                    or int(row["source_fdi"])!=original["fdi"]
                    or not torch.equal(sample["margin_line"],original["sample"]["margin_line"])
                    or not torch.allclose(sample["fdg_center_mm"],original["sample"]["fdg_center_mm"],atol=1e-5,rtol=0)
                    or not torch.allclose(sample["fdg_scale_mm"],original["sample"]["fdg_scale_mm"],atol=1e-5,rtol=0)):
                    raise ValueError("size variant condition/frame mismatch")
                variants.setdefault(group,[]).append({"split":"train","slot":original["slot"],
                    "fdi":original["fdi"],"record_index":idx,"group":group,"variant":True,
                    "sample":sample,"vertices":np.asarray(row["target_vertices"]).copy(),
                    "faces":np.asarray(row["target_faces"]).copy()})
        finally:
            ds.close()
        train = [x for x in cases if x["split"]=="train"]
        held = [x for x in cases if x["split"]!="train"]
        if len(train)!=100 or len(held)!=13:
            raise ValueError("expected 100 training and 13 held-out original groups")
        scans = []
        for case in cases:
            case["spatial_map"],inside,present = self.make_spatial_map(case["sample"])
            scans.append((inside,present))
        for case in train:
            self.prepare_case(case)
        for entries in variants.values():
            for case in entries:
                case["spatial_map"],_,_ = self.make_spatial_map(case["sample"])
                self.prepare_case(case)
        self.emit({"event":"augmentation_data_verified","training_groups":len(train),
                   "variant_groups":len(variants),"variant_records":sum(map(len,variants.values())),
                   "holdout_variant_records":0,"original_size_hidden":True,
                   "variant_size_explicit":True})
        self.emit({"event":"offset_target_range","splits":{split:{"min":min(float(x["sample"]["fdg_offsets"].min()) for x in cases if x["split"]==split),
            "max":max(float(x["sample"]["fdg_offsets"].max()) for x in cases if x["split"]==split),
            "outside_count":sum(int(((x["sample"]["fdg_offsets"]<-.5)|(x["sample"]["fdg_offsets"]>1.5)).sum()) for x in cases if x["split"]==split),
            "total_components":sum(x["sample"]["fdg_offsets"].numel() for x in cases if x["split"]==split)} for split in ("train","holdout","extra_holdout")}})
        self.emit({"event":"manifest_verified","train_cases":len(train),"holdout_cases":len(held),
                   "group_overlap":0,"scan_present_cases":sum(p for n,p in scans),
                   "scan_nonempty_in_frame":sum(n>0 for n,p in scans),
                   "mean_scan_points_in_frame":float(np.mean([n for n,p in scans]))})
        try:
            for arm in self.report["arms"]:
                self.arm = arm
                self.fit_arm(cases,train,ds,variants)
        finally:
            ds.close()
        self.report["complete"] = True
        self.save()

    def fit_arm(self,cases,train,ds,variants):
        set_global_seeds(self.report["seed"])
        sample = train[0]["sample"]
        base = create_light_fdg_model(image_dim=sample["view_features"].shape[-1],
                   margin_points=sample["margin_line"].shape[0],config=self.mc)
        model = SpatialFDGModel(base.condition_encoder,self.mc).cuda()
        del base
        epoch,initial_loss,_ = load_checkpoint(str(self.project/self.report["initial_checkpoint"]),
                                      model,strict=True,map_location="cpu")
        if epoch!=self.report["initial_step"] or not np.isfinite(initial_loss):
            raise ValueError("wrong initial checkpoint")
        self.emit({"event":"augmentation_ablation","arm":self.arm,
                   "coarse_positive_weight":20.,"fine_positive_weight":2.,"intersection_positive_weight":2.,
                   "offset_smooth_l1_weight":1.,"offset_logit_weight":0.,
                   "scan_augmentation":self.arm=="condition_augmentation",
                   "variant_probability":self.report["variant_probability"] if self.arm=="condition_augmentation" else 0.,
                   "strict_checkpoint":True})
        self.emit({"event":"initialization_verified","arm":self.arm,"source_step":epoch,
                   "initial_loss":float(initial_loss),"parameters":sum(p.numel() for p in model.parameters())})
        set_global_seeds(self.report["seed"])
        heads,backbone = [],[]
        for name,p in model.named_parameters():
            (heads if name.startswith(("offset_fourier.","offset_capacity.","class_capacity.","coarse_head.","local_head.","spatial_")) else backbone).append(p)
        opt = torch.optim.AdamW([{"params":backbone,"lr":self.report["backbone_lr"]},
                                 {"params":heads,"lr":self.report["head_lr"]}],weight_decay=.01,betas=(.9,.95))
        generator = torch.Generator(device="cuda").manual_seed(self.report["query_seed"])
        rng = np.random.default_rng(self.report["seed"])
        augment_rng = np.random.default_rng(self.report["seed"]+31)
        ds.rng = np.random.default_rng(self.report["seed"]+73)
        counts = {"original_steps":0,"variant_steps":0,"scan_missing":0,"view_missing":0,"augmented_steps":0}
        self.report.update(initial_loss=float(initial_loss),model_parameters=sum(p.numel() for p in model.parameters()),
                           trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
        monitor = train[:10]+[x for x in cases if x["split"]!="train"]
        self.evaluate_all(model,monitor,epoch)
        torch.cuda.reset_peak_memory_stats()
        started = perf_counter()
        accum = {}
        for step in range(epoch+1,epoch+self.report["steps"]+1):
            i = (step-epoch-1)%len(train)
            if i==0:
                order = rng.permutation(len(train))
            case = train[int(order[i])]
            if self.arm=="condition_augmentation":
                pool = variants.get(case["group"],[])
                if pool and augment_rng.random()<self.report["variant_probability"]:
                    case = pool[int(augment_rng.integers(len(pool)))]
                sample = ds[(case["record_index"],True)]
                # 数据增强只改变扫描条件；同一记录的监督及空间框必须严格保持不变。
                for key in ("margin_line","size","fdg_coords","fdg_offsets","fdg_intersected","fdg_center_mm","fdg_scale_mm"):
                    if not torch.equal(sample[key],case["sample"][key]):
                        raise ValueError("augmentation changed supervision: "+key)
                if bool(sample["size_known"])!=bool(case.get("variant",False)):
                    raise ValueError("unexpected explicit size condition")
                spatial,_,_ = self.make_spatial_map(sample)
                case = {**case,"sample":sample,"spatial_map":spatial}
                counts["augmented_steps"] += 1
            counts["variant_steps" if case.get("variant",False) else "original_steps"] += 1
            counts["scan_missing"] += int(not bool(case["sample"]["jaw_present"]))
            counts["view_missing"] += int(not bool(case["sample"]["view_mask"].all()))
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
                self.emit({"event":"training","arm":self.arm,"step":step,"losses":{k:v/100 for k,v in accum.items()},
                           "peak_allocated_mib":torch.cuda.max_memory_allocated()/2**20,
                           "peak_reserved_mib":torch.cuda.max_memory_reserved()/2**20,
                           "elapsed_seconds":perf_counter()-started,"augmentation_counts":dict(counts)})
                accum = {}
            if (step-epoch)%2000==0:
                save_checkpoint(save_path=str(self.output/f"{self.arm}_{step}.pt"),network=model,optimizer=opt,
                                loss=float(loss.detach()),curr_iter=step,save_best_only=False,
                                extra_info={"fdg_schema":"toothforge3d_fdg_v3","model_config":asdict(self.mc),
                                    "model_class":type(model).__name__,"feature_sampling":"trilinear",
                                    "offset_fourier":True,"offset_capacity":True,"class_capacity":True,
                                    "wide_hidden":256,"wide_layers":4,"class_hidden":256,"class_layers":4,
                                    "experiment":"spatial_condition_augmentation","research_only":True,
                                    "arm":self.arm,"source_step":self.report["initial_step"],
                                    "offset_logit_weight":0.,"augmentation":self.arm=="condition_augmentation",
                                    "initial_checkpoint":self.report["initial_checkpoint"],
                                    "query_seed":self.report["query_seed"],"seed":self.report["seed"]})
                self.evaluate_all(model,cases if step==epoch+self.report["steps"] else monitor,step)
        self.emit({"event":"arm_complete","arm":self.arm,"step":step,"elapsed_seconds":perf_counter()-started,
                   "augmentation_counts":dict(counts)})
        del model,opt
        torch.cuda.empty_cache()


if __name__=="__main__":
    experiment = MultiCaseExperiment(Path(os.environ["TF_PROJECT"]),Path(os.environ["TF_DB"]),Path(os.environ["TF_RESULTS"]))
    try:
        experiment.run()
    finally:
        experiment.save()
