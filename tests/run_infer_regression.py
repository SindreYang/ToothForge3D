"""阶段5：缓存容量、真实扫描独立推理、原生解码及质量门禁。

不使用监督坐标进行自主预测，不进行正式训练。真实参考 FDG 解码仅为
独立的后处理诊断，不作为模型生成结果。
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import traceback

import numpy as np
import torch
from sindre.lmdb import Reader

from src.infer import CrownInference, get_case, get_world_vertices
from src.model import LightFDGConfig
from src.utils import CrownFDG, FDGConfig
from src.losses import CrownFDGLoss
from process import DentalCase
from tests.run_model_regression import ModelRegression


class InferRegression(ModelRegression):
    """用四步冒烟权重验证安全行为，不评价训练收敛或临床形态。"""

    TRAIN_RUN = "46172520567-1"

    def __init__(self, project, source, output):
        super().__init__(project, source, output)
        self.report.update(stage="inference", formal_training=False,
                           trained_quality_verified=False, delivery_verified=False)

    def save(self):
        self.output.mkdir(parents=True, exist_ok=True)
        (self.output/"infer_aggregate.json").write_text(
            json.dumps(self.report, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8")

    def check_capacity(self, data, config):
        """逐条计算真实粗细体素需求，避免生产推理上限截断合法目标。"""
        fine, coarse = [], []
        stride=config.resolution//config.coarse_resolution
        for i in range(len(data)):
            coords=np.asarray(data[i]["fdg_coords"], dtype=np.int64)
            if (coords.ndim!=2 or coords.shape[1]!=3 or not len(coords)
                    or (coords<0).any() or (coords>=config.resolution).any()):
                raise ValueError("缓存 FDG 坐标非法")
            fine.append(len(coords))
            coarse.append(len(np.unique(coords//stride,axis=0)))
        result={"records":len(fine), "max_fine":max(fine), "max_coarse":max(coarse),
                "fine_limit":config.max_output_cells,"coarse_limit":config.max_coarse_cells,
                "fine_over_limit":sum(n>config.max_output_cells for n in fine),
                "coarse_over_limit":sum(n>config.max_coarse_cells for n in coarse)}
        self.report["capacity"]=result
        self.save()
        return not (result["fine_over_limit"] or result["coarse_over_limit"])

    def check_reference(self, row, converter):
        """只诊断真实 FDG 原生输出的拓扑及严格质量门禁，不修补或交付。"""
        margin=torch.as_tensor(row["margin_line"],device="cuda",dtype=torch.float32)
        record={"coords":row["fdg_coords"],"dual_offsets":row["fdg_dual_offsets"],
                "intersected":row["fdg_intersected"],"center_mm":row["fdg_center_mm"],
                "scale_mm":row["fdg_scale_mm"],"resolution":128}
        with torch.no_grad():
            v,f=converter.get_mesh(record)
            edges=CrownFDG.get_boundary_edges(f,len(v),allow_nonmanifold=True)
            result={"vertices":len(v),"faces":len(f),"boundary_edges":len(edges)}
            if not len(f) or not torch.isfinite(v).all():
                raise ValueError("参考网格无效")
            try:
                selected=CrownFDGLoss().get_reference_margin_edges(v,f,margin)
                result["reference_margin_coverage_pass"]=True
                result["reference_margin_edges"]=len(selected)
            except ValueError:
                result["reference_margin_coverage_pass"]=False
            try:
                result["quality"]=converter.get_mesh_quality(v.cpu().numpy(),f.cpu().numpy())
                result["strict_topology_pass"]=True
            except ValueError as exc:
                result["strict_topology_pass"]=False
                # 只报告诊断类型，不输出病例内容。
                result["strict_topology_error_type"]=type(exc).__name__
        return result

    def check_autonomous(self, row, checkpoint):
        """使用原始扫描和明确的输入颈缘线/牙位，真实模型不接触目标设计冠。"""
        transform=np.asarray(row["world_to_local_transform"],dtype=np.float64)
        local=np.asarray(row["margin_line"],dtype=np.float32)
        world=get_world_vertices(local,transform)
        restored=world@transform[:3,:3].T+transform[:3,3]
        error=float(np.abs(restored-local).max())
        if error>1e-4:
            raise AssertionError("颈缘线局部与世界坐标往返不一致")
        # 阶段1已确认真实边界来源；这里仅复用原始输入标注模拟用户，
        # 不把缓存中已重采样的线再次当成原始线，也不强制覆盖自动原点。
        with Reader(str(self.source)) as reader:
            raw=dict(reader[int(row["source_case_index"])])
        for key in ("local_frame","view_features","view_mask","view_scale_mm","frame_source"):
            raw.pop(key,None)
        reference= DentalCase(raw)
        if reference.margin_source_points is None:
            raise ValueError("原始颈缘线不可用")
        args={"index":int(row["source_case_index"]),"target_fdi":int(row["source_fdi"]),
              "margin_line":reference.margin_source_points}
        del reference,raw
        data=get_case(self.source,**args)
        if "design_mesh" in data or "size_mm" in data or "view_features" in data:
            raise AssertionError("真实设计冠条件泄漏")
        case=DentalCase(data,inference=True)
        frame_error=float(np.abs(case.world_to_local_transform-transform).max())
        self.report["autonomous_input"]={"gt_removed":True,"explicit_size":False,
              "coordinate_roundtrip_max_mm":error,"frame_max_abs_error":frame_error,
              "frame_source":case.frame_source}
        self.save()
        if frame_error>1e-4:
            raise AssertionError("真实扫描推理坐标与缓存坐标不一致")
        output=self.output/"smoke_prediction.ply"
        runner=CrownInference(checkpoint,device="cuda")
        try:
            pred=runner.infer(self.source,**args,jaw_points=self.JAW_POINTS,
                              output_path=output,validate_geometry=True,show=False)
        except (RuntimeError,ValueError) as exc:
            # 仅接受明确的生成/质量拒绝，不吞掉 CUDA OOM、依赖缺失或接口异常。
            prefixes=("预测粗体素","预测细体素","未预测到足够的有效 FDG",
                      "O-Voxel 返回空 Mesh","Mesh 含非流形边","Mesh 没有开放边界",
                      "单冠","生成冠")
            if not str(exc).startswith(prefixes) or output.exists() or runner.model is None:
                raise
            return {"safe_rejection":True,"output_written":False,
                    "rejection_type":type(exc).__name__,
                    "reason":next(p for p in prefixes if str(exc).startswith(p))}
        # 随机/四步权重即使偶然成功也只属于冒烟结果，不能标注正式可用。
        if not output.exists() or not len(pred["faces"]):
            raise AssertionError("成功返回与导出不一致")
        return {"safe_rejection":False,"output_written":True,
                "strict_geometry_verified":bool(pred["geometry_quality"]["verified"]),
                "preview":True}

    def run(self):
        stage="train_gate"
        try:
            root=self.root/"runs"/self.TRAIN_RUN
            prior=json.loads((root/"train_aggregate.json").read_text())
            if prior.get("passed") is not True or prior.get("optimizer_steps")!=4:
                raise ValueError("阶段4未通过")
            stage="data_gate"
            originals=self.check_data()
            free,total=torch.cuda.mem_get_info()
            budget=min(self.MAX_ALLOCATOR_MIB*2**20,int(.70*free))
            if budget<1024*2**20:
                raise RuntimeError("本机可用显存不足")
            torch.cuda.set_per_process_memory_fraction(budget/total,device=0)
            torch.cuda.reset_peak_memory_stats()
            torch.manual_seed(1024)
            torch.cuda.manual_seed_all(1024)
            self.report.update(allocator_budget_mib=budget/2**20,optimizer_steps=0,
                               train_gate_passed=True,gpu=torch.cuda.get_device_name(0))
            stage="capacity"
            config=LightFDGConfig()
            with Reader(str(self.database)) as data:
                capacity_ok=self.check_capacity(data,config)
                stage="reference_diagnostic"
                converter=CrownFDG(FDGConfig(resolution=128))
                results=[]
                for i in (originals[0], originals[len(originals)//2], originals[-1]):
                    results.append(self.check_reference(data[i],converter))
                row=data[originals[0]]
            self.report["reference_diagnostics"]=results
            self.save()
            stage="autonomous_infer"
            # 阶段4权重不改动；仅另存本地推理冒烟副本，应用本轮容量门禁。
            saved=torch.load(root/"smoke_checkpoints"/"last.pt",map_location="cpu",weights_only=True)
            changes={}
            for key in ("max_coarse_cells","max_output_cells"):
                old=saved["model_config"][key]
                new=getattr(config,key)
                saved["model_config"][key]=new
                changes[key]={"old":old,"new":new}
            checkpoint=self.output/"smoke_inference_limits.pt"
            torch.save(saved,checkpoint)
            del saved
            self.report["smoke_checkpoint_limit_override"]=changes
            self.save()
            self.report["autonomous"]=self.check_autonomous(row,checkpoint)
            self.report["checks"].append({"name":"autonomous_inference_safety","passed":True})
            self.report["checks"].append({"name":"all_cached_cell_capacity","passed":capacity_ok})
            self.report["reference_topology_pass_count"]=sum(x["strict_topology_pass"] for x in results)
            self.report["reference_topology_repair_pending"]=not all(x["strict_topology_pass"] for x in results)
            self.report["passed"]=bool(capacity_ok)
        except Exception as exc:
            traceback.print_exc()
            last=traceback.extract_tb(exc.__traceback__)[-1]
            self.report["fatal"]={"stage":stage,"error_type":type(exc).__name__,
                                  "function":last.name,"line":last.lineno}
            if isinstance(exc,ModuleNotFoundError):
                self.report["fatal"]["missing_module"]=exc.name
        finally:
            if torch.cuda.is_available():
                self.report["peak_allocated_mib"]=round(torch.cuda.max_memory_allocated()/2**20,2)
                self.report["peak_reserved_mib"]=round(torch.cuda.max_memory_reserved()/2**20,2)
            self.save()
        return bool(self.report["passed"])


if __name__=="__main__":
    runner=InferRegression(Path(os.environ["TF_PROJECT"]),Path(os.environ["TF_DB"]),
                           Path(os.environ["TF_RESULTS"]))
    raise SystemExit(0 if runner.run() else 1)
