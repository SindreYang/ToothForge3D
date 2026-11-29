"""单病例 FDG 诊断：阈值扫描、真实候选采样和无 GT 生成。

仅用于研究拟合；同一病例评价不是独立验证。原始模型及权重不变。
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, replace
from pathlib import Path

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
                       "input_augmentation": False, "experiment": "fdg_topology_factorial_diagnosis", "prior_run": "46245105022-1", "initial_checkpoint": "outputs/regression/runs/46240969057-1/low_lr_64000.pt", "steps": 0, "training": False, "boundary_tolerance_mm": 0.3, "results": []}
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

    def mesh_metrics(self, pred, label):
        if not pred["valid"]:
            return {"error": "no predicted cells"}
        try:
            center, scale = self.converter.get_condition_frame(self.sample["margin_line"].numpy())
            v, f = self.converter.get_mesh({"coords": pred["coords"], "center_mm": center,
                "scale_mm": scale, "resolution": self.mc.resolution},
                dual_offsets=pred["dual_offsets"], intersected_logits=pred["intersected_logits"])
            if len(v) and len(f):
                SindreMesh([v.cpu().numpy(), f.cpu().numpy()]).save(
                    str(self.output / (label + "_diagnostic.ply")))
            result = {"vertices": len(v), "faces": len(f)}
            if len(f):
                # 开放冠颈缘是合法边界；单独统计远离真实颈缘的异常边。
                edge = torch.cat((f[:, [0,1]], f[:, [1,2]], f[:, [2,0]]))
                edge = edge.sort(dim=1).values
                edge, count = torch.unique(edge, dim=0, return_counts=True)
                boundary = edge[count == 1]
                result.update(nonmanifold_edges=int((count > 2).sum()),
                              boundary_edges=len(boundary))
                if len(boundary):
                    endpoints = v[boundary]
                    midpoint = endpoints.mean(dim=1)
                    points = torch.cat((endpoints[:,0], endpoints[:,1], midpoint))
                    margin = self.batch["margin_line"][0].float()
                    start, end = margin, margin.roll(-1, dims=0)
                    direction = end - start
                    norm = direction.square().sum(-1).clamp_min(1e-12)
                    distances = []
                    for part in points.split(512):
                        delta = part[:,None] - start[None]
                        t = ((delta * direction[None]).sum(-1) / norm[None]).clamp(0,1)
                        dist = (delta - t[...,None] * direction[None]).square().sum(-1)
                        distances.append(dist.amin(dim=1).sqrt())
                    distance = torch.cat(distances).reshape(3,-1).amax(dim=0)
                    result["off_margin_boundary_edges"] = int(
                        (distance > self.report["boundary_tolerance_mm"]).sum())
                    result["boundary_distance_p95_mm"] = float(torch.quantile(distance, .95))
                else:
                    result["off_margin_boundary_edges"] = 0
                # 退化面、重复面不隐式修复，保留原始诊断结果。
                tri = v[f]
                area2 = torch.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0],dim=-1).norm(dim=-1)
                result["degenerate_faces"] = int((area2 <= 1e-10).sum())
                result["duplicate_faces"] = len(f)-len(torch.unique(f.sort(dim=1).values,dim=0))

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
        if export:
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

    @torch.inference_mode()
    def diagnose(self):
        """控制变量定位 FDG 孔洞，GT 仅供诊断，不用于自主生成。"""
        set_global_seeds(self.report["seed"])
        model = self.new_model()
        initial = self.project / self.report["initial_checkpoint"]
        if not initial.is_file():
            raise FileNotFoundError(initial)
        step, initial_loss, _ = load_checkpoint(str(initial), model, strict=True, map_location="cpu")
        if step != 64000 or not np.isfinite(initial_loss):
            raise ValueError(f"expected step 64000, got {step}, {initial_loss}")
        self.report.update(initial_epoch=step, initial_loss=float(initial_loss))
        model.eval()
        torch.cuda.reset_peak_memory_stats()
        cache = model.encode(self.condition)

        def predict_at(coords):
            parts = [model.predict_at_coords(cache, p[None]) for p in coords.split(8192)]
            return {k:torch.cat([part[k][0] for part in parts]) for k in parts[0]}

        def decode(label, coords, offsets, logits, *, assisted, extra=None):
            pred = {"valid":len(coords)>0, "coords":coords,
                    "dual_offsets":offsets, "intersected_logits":logits}
            item = {"label":label,"gt_assisted":assisted,"input_cells":len(coords)}
            if extra:
                item.update(extra)
            item["mesh"] = self.mesh_metrics(pred,label)
            self.emit(item)
            return item

        true_logits = self.flags.float()*40-20
        gt_pred = predict_at(self.gt)
        gt_offset = gt_pred["dual_offsets"]
        gt_logits = gt_pred["intersected_logits"]
        decode("A_gt_roundtrip",self.gt,self.offsets,true_logits,assisted=True)
        decode("B_gt_topology_pred_offset",self.gt,gt_offset,true_logits,assisted=True)
        decode("C_gt_coords_offsets_pred_flags",self.gt,self.offsets,gt_logits,assisted=True)
        decode("D_gt_coords_pred_offset_flags",self.gt,gt_offset,gt_logits,assisted=True)

        # 固定第六轮训练病例已知的校准阈值；不得当独立验证阈值。
        # 不使用 GT 补充或选择自主预测体素。
        model.config = replace(self.mc,structure_threshold=.1,fine_threshold=.85)
        autonomous = model.predict(self.condition)[0]
        if not autonomous["valid"]:
            raise ValueError("calibrated autonomous prediction empty")
        coords = autonomous["coords"]
        offsets = autonomous["dual_offsets"]
        logits = autonomous["intersected_logits"]
        index = self.lookup[self.ids(coords)]
        match = index >= 0
        common_coords = coords[match]
        common_offsets = offsets[match]
        common_logits = logits[match]
        common_gt_offset = self.offsets[index[match]]
        common_gt_logits = true_logits[index[match]]
        self.report.update(pred_cells=len(coords), true_cells=len(self.gt),
                           shared_cells=int(match.sum()), missing_cells=len(self.gt)-int(match.sum()),
                           false_positive_cells=int((~match).sum()))
        self.save()
        # 共同体素的真实连接给出漏检造成的孔洞下界；删除误报仅作为 GT 诊断。
        decode("E_shared_gt_offset_flags",common_coords,common_gt_offset,common_gt_logits,assisted=True)
        decode("F_shared_pred_offset_gt_flags",common_coords,common_offsets,common_gt_logits,assisted=True)
        decode("G_shared_gt_offset_pred_flags",common_coords,common_gt_offset,common_logits,assisted=True)
        decode("H_shared_pred_offset_flags",common_coords,common_offsets,common_logits,assisted=True)

        # 真实坐标和自主坐标分别扫描相交阈值。移动 logit 等价于更改 sigmoid 阈值，
        # 保持生产 get_mesh 实现及 0.5 默认阈值完全不变。
        for threshold in (.2,.35,.5,.65,.75,.85,.9,.95):
            shift = float(np.log(threshold/(1-threshold)))
            flags = gt_logits > shift
            truth = self.flags.bool()
            tp = int((flags & truth).sum())
            metrics = {"intersection_threshold":threshold,
                       "intersection_precision_on_gt":tp/max(int(flags.sum()),1),
                       "intersection_recall_on_gt":tp/max(int(truth.sum()),1)}
            suffix = f"{int(threshold*100):02d}"
            decode("oracle_flags_t"+suffix,self.gt,gt_offset,gt_logits-shift,
                   assisted=True,extra=metrics)
            decode("autonomous_flags_t"+suffix,coords,offsets,logits-shift,
                   assisted=False,extra={**metrics,"coarse_threshold":.1,"fine_threshold":.85})
        self.report.update(peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                           peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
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
        self.diagnose()
        self.report["complete"]=True
        self.save()


if __name__=="__main__":
    experiment=SingleCaseExperiment(Path(os.environ["TF_PROJECT"]),
        Path(os.environ["TF_DB"]),Path(os.environ["TF_RESULTS"]))
    try:
        experiment.run()
    finally:
        experiment.save()
