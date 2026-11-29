"""第21轮：条件编码响应、尺寸诊断与粗细结构瓶颈定位。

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



class ConditionExperiment:
    """训练和保留验证按原始病例组隔离；所有数据、权重、网格保存在本机。"""

    def __init__(self,project,source,output):
        self.project,self.source,self.output = project,source,output
        self.output.mkdir(parents=True,exist_ok=True)
        self.report = {"stage":"condition_diagnostics","experiment":"condition_response",
            "research_only":True,"complete":False,"seed":1024,"steps":0,
            "prior_run":"46278601185-1",
            "manifest":"outputs/regression/runs/46278601185-1/multi_case_manifest.json",
            "checkpoints":[2000,26000,36000],"train_sample_count":10,
            "query_count":32768,"jaw_points":4096,"threshold":.5,"results":[]}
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

    def load_cases(self):
        """抽取原10训练组和全部原验证组；新增验证组不参与此前联合训练。"""
        gate = ModelRegression(self.project,self.source,self.output)
        originals = set(gate.check_data())
        manifest = json.loads((self.project/self.report["manifest"]).read_text())
        ds = FDGDataset(gate.database,resolution=self.mc.resolution,coarse_resolution=self.mc.coarse_resolution,
                        padding_ratio=self.mc.padding_ratio,query_count=self.report["query_count"],
                        jaw_points=self.report["jaw_points"],augment=False,seed=self.report["seed"])
        cases = []
        try:
            groups = ds.get_source_groups()
            unique = sorted(set(groups))
            order = torch.randperm(len(unique),generator=torch.Generator().manual_seed(1024)).tolist()
            val = {unique[i] for i in order[:max(1,min(len(unique)-1,round(len(unique)*.1)))]}
            training_groups = {x["source_group"] for x in manifest["train"]}
            if len(training_groups)!=100 or training_groups & val:
                raise ValueError("training group leakage or invalid manifest")
            seen = set()
            def add(idx,split):
                row = ds.reader[idx]
                group = groups[idx]
                if idx not in originals or group in seen or int(row["variant_index"])!=0:
                    raise ValueError("invalid or duplicate diagnostic case")
                if (group in val)!=(split!="train"):
                    raise ValueError("diagnostic split mismatch")
                seen.add(group)
                cases.append({"sample":ds[idx],"split":split,"slot":len(cases),
                              "fdi":int(row["source_fdi"])})
            for x in manifest["train"][:10]:
                add(int(x["record_index"]),"train")
            for x in manifest["holdout"]:
                add(int(x["record_index"]),"holdout")
            for idx in sorted(originals):
                if groups[idx] in val and groups[idx] not in seen and int(ds.reader[idx]["variant_index"])==0:
                    add(idx,"extra_holdout")
        finally:
            ds.close()
        self.emit({"event":"diagnostic_cases","train":sum(x["split"]=="train" for x in cases),
                   "holdout":sum(x["split"]=="holdout" for x in cases),
                   "extra_holdout":sum(x["split"]=="extra_holdout" for x in cases),
                   "training_group_overlap":0})
        return cases

    def inputs(self,case):
        s = case["sample"]
        keys = ("view_features","jaw","target_position","margin_line","jaw_points","jaw_labels",
                "jaw_present","view_mask","view_scale_mm","size","size_known")
        out = {k:s[k][None].cuda() for k in keys}
        out["size"] = torch.zeros_like(out["size"])
        out["size_known"] = torch.zeros_like(out["size_known"],dtype=torch.bool)
        return out

    def build_cache(self,model,cond,scale,*,override_size=None,encoded=None):
        """保持原病例FDG规范空间不变，允许复用同一次条件编码以验证空间前向。"""
        if encoded is None:
            encoded = model.condition_encoder(**cond)
        g = encoded["global_condition"]
        size = encoded["effective_size"].float() if override_size is None else override_size.float()
        vol = model.grid.expand(len(g),-1,-1,-1,-1)
        relative = vol*(scale[:,None,None,None,None]*.5)/size[:,:,None,None,None].clamp_min(1e-3)
        volume = model.grid_stem(torch.cat((vol,relative),dim=1))
        gamma,beta = model.film(g).chunk(2,dim=-1)
        volume = volume*(1+.1*torch.tanh(gamma)[...,None,None,None])+beta[...,None,None,None]
        volume = volume+model.backbone(volume)
        return {"volume":volume,"global":g,"size":size,"scale_mm":scale,
                "coarse_logits":model.coarse_head(volume)[:,0],
                "predicted_size":encoded["predicted_size"]}

    def evaluate(self,model,cache,case,base=None):
        """覆盖全部预测粗父格及真实父格，分别报告自主指标与GT辅助诊断。"""
        sample = case["sample"]
        gt = sample["fdg_coords"].cuda()
        offsets = sample["fdg_offsets"].cuda()
        flags = sample["fdg_intersected"].cuda().bool()
        r,c = self.mc.resolution,self.mc.coarse_resolution
        stride = r//c
        coarse_gt = sample["coarse_target"].cuda().bool().flatten()
        coarse = cache["coarse_logits"][0].sigmoid().flatten()>=.5
        lookup = torch.zeros(r**3,dtype=torch.bool,device="cuda")
        lookup[self.ids(gt)] = True
        union = torch.where(coarse | coarse_gt)[0]
        children = torch.cartesian_prod(*(torch.arange(stride,device="cuda"),)*3)
        # 自主预测无容量截断，仅计数；真实父格分支用于定位瓶颈，不用于自主生成。
        n=hit=oracle_n=oracle_hit=0
        for ids in union.split(128):
            coords = (self.coords(ids,c)[:,None]*stride+children[None]).reshape(-1,3)
            pred = model.predict_at_coords(cache,coords[None])["fine_logits"][0]>=0
            true = lookup[self.ids(coords)]
            auto = pred & coarse[ids].repeat_interleave(len(children))
            oracle = pred & coarse_gt[ids].repeat_interleave(len(children))
            n += int(auto.sum())
            hit += int((auto&true).sum())
            oracle_n += int(oracle.sum())
            oracle_hit += int((oracle&true).sum())
        parts = [model.predict_at_coords(cache,p[None]) for p in gt.split(8192)]
        geo = torch.cat([p["dual_offsets"][0] for p in parts])
        logits = torch.cat([p["fine_logits"][0] for p in parts])
        intersected = torch.cat([p["intersected_logits"][0] for p in parts])>=0
        tp = int((intersected&flags).sum())
        nc,tc,ic = int(coarse.sum()),int(coarse_gt.sum()),int((coarse&coarse_gt).sum())
        row = {"coarse_iou":ic/max(nc+tc-ic,1),"coarse_recall":ic/max(tc,1),
               "coarse_precision":ic/max(nc,1),
               "coarse_cells":nc,"pred_cells":n,"gt_cells":len(gt),
               "autonomous_iou_unbounded":hit/max(n+len(gt)-hit,1),
               "autonomous_recall":hit/len(gt),"autonomous_precision":hit/max(n,1),
               "within_capacity":0<nc<=self.mc.max_coarse_cells and 0<n<=self.mc.max_output_cells,
               "gt_parent_fine_iou":oracle_hit/max(oracle_n+len(gt)-oracle_hit,1),
               "gt_parent_fine_recall":oracle_hit/len(gt),
               "gt_cell_fine_recall":float((logits>=0).float().mean()),
               "offset_mae_on_gt":float((geo-offsets).abs().mean()),
               "offset_saturation":float(((geo<-.45)|(geo>1.45)).float().mean()),
               "intersection_precision_on_gt":tp/max(int(intersected.sum()),1),
               "intersection_recall_on_gt":tp/max(int(flags.sum()),1),
               "size_mae_mm":float((cache["predicted_size"][0]-sample["size"].cuda()).abs().mean()),
               "effective_size_mae_mm":float((cache["size"][0]-sample["size"].cuda()).abs().mean())}
        if base is not None:
            row["global_cosine"] = float(F.cosine_similarity(cache["global"],base["global"]).mean())
            row["global_delta_rms"] = float((cache["global"]-base["global"]).square().mean().sqrt())
            row["volume_delta_rms"] = float((cache["volume"]-base["volume"]).square().mean().sqrt())
            row["coarse_prob_delta_mean"] = float((cache["coarse_logits"].sigmoid()-base["coarse_logits"].sigmoid()).abs().mean())
            row["coarse_mask_iou_with_baseline"] = float((coarse & (base["coarse_logits"][0].flatten()>=0)).sum()/ (coarse | (base["coarse_logits"][0].flatten()>=0)).sum().clamp_min(1))
            ref = torch.cat([model.predict_at_coords(base,p[None])["dual_offsets"][0] for p in gt.split(8192)])
            row["offset_delta_on_gt"] = float((geo-ref).abs().mean())
        return row

    def variants(self,cond,donor,case):
        """真实输入之外的干预只作诊断，不计作自主正常输入表现。"""
        view_keys = ("view_features","view_mask","view_scale_mm")
        jaw_keys = ("jaw_points","jaw_labels","jaw_present")
        def swap(keys):
            return {**cond,**{k:donor[k] for k in keys}}
        yield "swap_view",swap(view_keys),None
        yield "zero_view_features",{**cond,"view_features":torch.zeros_like(cond["view_features"])},None
        yield "swap_margin_fixed_frame",swap(("margin_line",)),None
        yield "no_jaw",{**cond,"jaw_present":torch.zeros_like(cond["jaw_present"],dtype=torch.bool)},None
        yield "swap_jaw",swap(jaw_keys),None
        yield "swap_fdi_same_jaw",swap(("target_position",)),None
        gt_size = case["sample"]["size"][None].cuda()
        yield "oracle_size_spatial_only",cond,gt_size
        yield "oracle_size_explicit",{**cond,"size":gt_size,"size_known":torch.ones_like(cond["size_known"],dtype=torch.bool)},None

    @torch.no_grad()
    def run(self):
        set_global_seeds(self.report["seed"])
        free,total = torch.cuda.mem_get_info()
        budget = max(0,free-max(512*2**20,int(.05*total)))
        if budget<2**30:
            raise RuntimeError("GPU budget too low")
        torch.cuda.set_per_process_memory_fraction(budget/total,device=0)
        self.report.update(gpu=torch.cuda.get_device_name(0),allocator_budget_mib=budget/2**20)
        cases = self.load_cases()
        sample = cases[0]["sample"]
        base = create_light_fdg_model(image_dim=sample["view_features"].shape[-1],
                    margin_points=sample["margin_line"].shape[0],config=self.mc)
        model = WideFDGModel(base.condition_encoder,self.mc).cuda()
        del base
        model.eval()
        torch.cuda.reset_peak_memory_stats()
        started = perf_counter()
        for step in self.report["checkpoints"]:
            path = self.project/"outputs/regression/runs"/self.report["prior_run"]/f"joint_{step}.pt"
            epoch,loss,_ = load_checkpoint(str(path),model,strict=True,map_location="cpu")
            if epoch!=step or not np.isfinite(loss):
                raise ValueError("wrong checkpoint")
            rows = []
            globals_by_split = {}
            for case in cases:
                cond = self.inputs(case)
                # donor from same arch, different FDI; never use target geometry as input.
                donor_case = next((x for x in cases if x["fdi"]!=case["fdi"]
                    and int(x["sample"]["jaw"])==int(case["sample"]["jaw"])
                    and int(x["sample"]["target_position"])!=int(case["sample"]["target_position"])),None)
                if donor_case is None:
                    raise ValueError("no same-jaw donor")
                donor = self.inputs(donor_case)
                # PTv3 在 eval 时仍可能 shuffle_orders，不能用两次独立编码校验空间公式。
                # 捕获原生 encode() 实际使用的条件输出；所有干预使用同一随机种子。
                case_seed = self.report["seed"] + case["slot"]
                def reset_seed():
                    torch.random.default_generator.manual_seed(case_seed)
                    torch.cuda.manual_seed(case_seed)
                capture = {}
                def remember(module,args,result):
                    capture["encoded"] = result
                handle = model.condition_encoder.register_forward_hook(remember)
                try:
                    reset_seed()
                    baseline = model.encode(cond)
                finally:
                    handle.remove()
                encoded = capture["encoded"]
                scale = baseline["scale_mm"]
                expected_center,expected_scale = self.converter.get_condition_frame(case["sample"]["margin_line"].numpy())
                frame_error = abs(float(scale[0])-float(case["sample"]["fdg_scale_mm"]))
                center_error = float(np.linalg.norm(expected_center-case["sample"]["fdg_center_mm"].numpy()))
                frame_error = max(frame_error,abs(expected_scale-float(scale[0])))
                check = self.build_cache(model,cond,scale,encoded=encoded)
                if not torch.allclose(check["coarse_logits"],baseline["coarse_logits"],atol=1e-4,rtol=1e-4):
                    raise RuntimeError("same-encoding fixed-frame cache differs from original forward")
                # 独立重复前向使用同种子，量化残余非确定性，不能混为条件效应。
                reset_seed()
                repeated = model.encode(cond)
                repeat_coarse = float((repeated["coarse_logits"].sigmoid()-baseline["coarse_logits"].sigmoid()).abs().mean())
                repeat_global = float((repeated["global"]-baseline["global"]).square().mean().sqrt())
                repeat_volume = float((repeated["volume"]-baseline["volume"]).square().mean().sqrt())
                if not torch.allclose(repeated["coarse_logits"],baseline["coarse_logits"],atol=1e-4,rtol=1e-4):
                    self.emit({"event":"repeat_variability","step":step,"slot":case["slot"],
                        "split":case["split"],"coarse_prob_delta_mean":repeat_coarse,
                        "global_delta_rms":repeat_global,"volume_delta_rms":repeat_volume})
                globals_by_split.setdefault(case["split"],[]).append(baseline["global"][0].cpu())
                row = {"event":"case","step":step,"split":case["split"],"slot":case["slot"],
                       "fdi":case["fdi"],"donor_fdi":donor_case["fdi"],
                       "frame_scale_error_mm":frame_error,"frame_center_error_mm":center_error,
                       "mode":"baseline","repeat_coarse_prob_delta_mean":repeat_coarse,
                       "repeat_global_delta_rms":repeat_global,"repeat_volume_delta_rms":repeat_volume,
                       **self.evaluate(model,baseline,case)}
                rows.append(row)
                self.emit(row)
                for name,variant,override in self.variants(cond,donor,case):
                    reset_seed()
                    cache = self.build_cache(model,variant,scale,override_size=override,
                        encoded=encoded if name=="oracle_size_spatial_only" else None)
                    item = {"event":"case","step":step,"split":case["split"],"slot":case["slot"],
                            "fdi":case["fdi"],"mode":name,"diagnostic_only":True,
                            **self.evaluate(model,cache,case,baseline)}
                    rows.append(item)
                    self.emit(item)
            for split in globals_by_split:
                vectors = torch.stack(globals_by_split[split])
                unit = F.normalize(vectors,dim=-1)
                sim = unit@unit.T
                mask = ~torch.eye(len(vectors),dtype=torch.bool)
                self.emit({"event":"global_distribution","step":step,"split":split,"count":len(vectors),
                           "feature_std_mean":float(vectors.std(dim=0,unbiased=False).mean()),
                           "pairwise_cosine_mean":float(sim[mask].mean()) if mask.any() else None})
                for mode in sorted({x["mode"] for x in rows}):
                    selected = [x for x in rows if x["split"]==split and x["mode"]==mode]
                    keys = ("coarse_iou","coarse_recall","autonomous_iou_unbounded","gt_parent_fine_iou",
                            "gt_cell_fine_recall","offset_mae_on_gt","offset_saturation","size_mae_mm",
                            "effective_size_mae_mm","intersection_recall_on_gt","global_cosine",
                            "global_delta_rms","volume_delta_rms","coarse_prob_delta_mean","offset_delta_on_gt",
                            "repeat_coarse_prob_delta_mean","repeat_global_delta_rms","repeat_volume_delta_rms")
                    self.emit({"event":"diagnostic_summary","step":step,"split":split,"mode":mode,
                               "cases":len(selected),"within_capacity_count":sum(x["within_capacity"] for x in selected),
                               **{k:float(np.mean([x[k] for x in selected])) for k in keys if k in selected[0]}})
        self.report.update(complete=True,elapsed_seconds=perf_counter()-started,
                           peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
        self.save()


if __name__=="__main__":
    experiment = ConditionExperiment(Path(os.environ["TF_PROJECT"]),Path(os.environ["TF_DB"]),Path(os.environ["TF_RESULTS"]))
    try:
        experiment.run()
    finally:
        experiment.save()
