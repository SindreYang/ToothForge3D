"""阶段2：从主机已验收的实际病例验证模型前向，不重复制造数据。"""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
import time
import traceback
from contextlib import nullcontext

import numpy as np
import torch
from sindre.lmdb import Reader
from process.cache import FDGCaseCache
from src.datasets import FDGDataset
from src.model import LightFDGConfig, create_light_fdg_model


class ModelRegression:
    """严格检查已验收数据、生产 PTv3 与多条件网络的前向接口。"""

    SOURCE_RUN = "46137612998-1"
    EXCLUDED = {17,24,47,49,68,71,74,78,107,118,124,136}
    JAW_POINTS = 1024
    QUERY_COUNT = 512
    MAX_ALLOCATOR_MIB = 6144

    def __init__(self, project: Path, source: Path, output: Path):
        self.root = project / "outputs" / "regression"
        self.source = source
        self.run_dir = self.root / "runs" / self.SOURCE_RUN
        self.database = self.run_dir / "fdg_v3_full.db"
        self.output = output
        self.report = {"stage": "model", "data_passed": False, "passed": False,
                       "training_started": False, "preprocessed_again": False, "checks": []}

    def save(self):
        self.output.mkdir(parents=True, exist_ok=True)
        (self.output / "model_aggregate.json").write_text(
            json.dumps(self.report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

    def check_data(self):
        """只接受用户确认排除的病例，核验旧数据记录和现有原始输入的内容键。"""
        prior = json.loads((self.run_dir / "summary.json").read_text(encoding="utf-8"))
        pre = prior["preprocess"]
        passed = {int(c["case_index"]) for c in prior["case_results"] if c["passed"]}
        failed = {int(c["case_index"]): c for c in prior["case_results"] if not c["passed"]}
        if (prior["source_cases"] != 140 or prior["tested"] != 140 or len(passed) != 128
                or set(failed) != self.EXCLUDED
                or any(c.get("error_type") != "ValueError" or
                       c.get("stage") != ("open_crown" if i == 107 else "case_frame")
                       for i,c in failed.items())
                or passed | set(failed) != set(range(140))
                or pre.get("status") != "passed" or not pre.get("all_records_checked")
                or pre.get("written") != 315 or pre.get("roundtrip_records_pass") != 315
                or pre.get("original_records") != 128 or pre.get("scan_conditions_checked") != 1152):
            raise ValueError("历史回归报告不满足明确批准的数据门禁")
        originals = []
        with Reader(str(self.source)) as source, Reader(str(self.database)) as data:
            if len(source) != 140 or len(data) != 315 or data.get_meta("build_complete") is not True:
                raise ValueError("原始/训练库记录数或完成标记不匹配")
            seen = set()
            current_index = None
            current_key = None
            for i in range(len(data)):
                row = data[i]
                idx = int(row["source_case_index"])
                key = str(row["case_cache_key"])
                if int(row["variant_index"]) == 0:
                    if idx in seen or idx not in passed or key != FDGCaseCache.get_key(source[idx], idx):
                        raise ValueError("病例内容变化或缓存关联错误")
                    originals.append(i)
                    seen.add(idx)
                    current_index, current_key = idx, key
                elif idx != current_index or key != current_key:
                    raise ValueError("尺寸增强与原始病例关联不一致")
            if seen != passed:
                raise ValueError("合格病例与数据库记录不一致")
        # 仅发布新的有效数据入口，不更改历史数据库或完整覆盖率标志。
        target = self.root / "training_ready"
        if target.exists() and not target.is_symlink():
            raise FileExistsError("training_ready 不是符号链接，拒绝覆盖")
        temp = self.root / f".training-ready-{os.getpid()}"
        temp.unlink(missing_ok=True)
        temp.symlink_to(Path("runs") / self.SOURCE_RUN, target_is_directory=True)
        temp.replace(target)
        self.report.update(data_passed=True, source_cases=140, accepted_cases=128,
                           excluded_cases=12, full_source_coverage=False,
                           training_records=315, scan_conditions=1152)
        self.save()
        return originals

    @staticmethod
    def get_condition_batch(samples):
        keys = ("view_features","jaw","target_position","margin_line","size","jaw_points",
                "jaw_labels","jaw_present","size_known","view_mask","view_scale_mm")
        batch = FDGDataset.collate(samples)
        inputs = {k: batch[k].cuda() for k in keys}
        return inputs, batch["fine_coords"].cuda(), batch["fdg_scale_mm"].cuda()

    def check_forward(self, model, name, samples, *, bf16=False, train_mode=False):
        """验证模型接口和显存，不做损失计算或权重更新。"""
        inputs, coords, expected_scale = self.get_condition_batch(samples)
        model.train(train_mode)
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        context = torch.autocast("cuda", dtype=torch.bfloat16) if bf16 else nullcontext()
        with torch.no_grad(), context:
            out = model(inputs, coords)
        torch.cuda.synchronize()
        b,n = coords.shape[:2]
        expected = {"coarse_logits": (b,32,32,32), "fine_logits": (b,n),
                    "dual_offsets": (b,n,3), "intersected_logits": (b,n,3),
                    "predicted_size": (b,3), "size": (b,3)}
        for key,shape in expected.items():
            if tuple(out[key].shape) != shape or not torch.isfinite(out[key]).all():
                raise AssertionError(f"{key} shape or finite-value check failed")
        if not torch.allclose(out["scale_mm"].float(), expected_scale.float(), atol=1e-4, rtol=1e-5):
            raise AssertionError("模型 FDG 尺度与预处理不一致")
        if bool(((out["dual_offsets"] < -.501) | (out["dual_offsets"] > 1.501)).any()):
            raise AssertionError("dual offsets out of range")
        if not (out["predicted_size"] > 0).all():
            raise AssertionError("invalid estimated size")
        if not torch.allclose(out["size"][inputs["size_known"]].float(),
                              inputs["size"][inputs["size_known"]].float(), atol=1e-5):
            raise AssertionError("明确指定尺寸未被保留")
        return {"seconds":round(time.perf_counter()-started,4),
                "peak_allocated_mib":round(torch.cuda.max_memory_allocated()/2**20,2),
                "peak_reserved_mib":round(torch.cuda.max_memory_reserved()/2**20,2),
                "batch_size":b,"queries":n,"dtype":"bf16" if bf16 else "fp32",
                "mode":"train_forward" if train_mode else "eval"}

    def check_invariance(self,model,sample):
        """被隐藏的尺寸、视图、邻牙内容不得泄漏到网络。"""
        model.eval()
        inputs,coords,_ = self.get_condition_batch([sample])
        inputs["size_known"].fill_(False)
        inputs["jaw_present"].fill_(False)
        inputs["view_mask"][:,0:2] = False
        changed = {k:v.clone() for k,v in inputs.items()}
        changed["size"] *= 9
        changed["jaw_points"] += 25
        changed["jaw_labels"].fill_(17)
        changed["view_features"][:,:2] += 10
        changed["view_scale_mm"][:,:2] += 100
        with torch.no_grad():
            a,b=model(inputs,coords),model(changed,coords)
            for k in ("coarse_logits","fine_logits","dual_offsets","intersected_logits","predicted_size"):
                if not torch.allclose(a[k],b[k],atol=1e-5,rtol=1e-5):
                    raise AssertionError(f"hidden condition leakage: {k}")
            explicit = dict(inputs,size_known=torch.ones_like(inputs["size_known"]),
                            size=inputs["size"]*1.1)
            c=model(explicit,coords)
            if torch.allclose(a["coarse_logits"],c["coarse_logits"],atol=1e-6,rtol=1e-6):
                raise AssertionError("size change has no effect on structure")
        return {"hidden_condition_leakage":False,"size_changes_structure":True}

    def run(self):
        stage = "checked_data"
        dataset = None
        try:
            indices = self.check_data()
            stage = "load_model"
            # 本机只跑通生产结构；不为冒烟测试降低 FDG 分辨率或网络通道。
            # 为桌面/其他进程保留至少30%当前可用显存，限制PyTorch缓存分配器。
            free_bytes, total_bytes = torch.cuda.mem_get_info()
            budget = min(self.MAX_ALLOCATOR_MIB * 2**20, int(free_bytes * .70))
            self.report.update(gpu=torch.cuda.get_device_name(0),
                total_vram_mib=round(total_bytes/2**20,2),
                initial_free_vram_mib=round(free_bytes/2**20,2),
                allocator_budget_mib=round(budget/2**20,2),
                smoke_batch_size=1, smoke_jaw_points=self.JAW_POINTS,
                smoke_query_count=self.QUERY_COUNT, fdg_resolution=128,
                coarse_resolution=32, optimizer_steps=0)
            if budget < 1024 * 2**20:
                raise RuntimeError("可用显存不足，停止冒烟测试，避免占满本机显存")
            torch.cuda.set_per_process_memory_fraction(budget/total_bytes, device=0)
            torch.manual_seed(1024)
            torch.cuda.manual_seed_all(1024)
            dataset = FDGDataset(self.database, query_count=self.QUERY_COUNT,
                                 jaw_points=self.JAW_POINTS, augment=False)
            first, second = dataset[indices[0]], dataset[indices[len(indices)//2]]
            # 使用真实离线裁剪的视图，而非伪造随机特征。
            cropped = {k:v.clone() if torch.is_tensor(v) else v for k,v in first.items()}
            preparation = {k:v.clone() if torch.is_tensor(v) else v for k,v in first.items()}
            reader = dataset.reader
            # Reader 由 Dataset 持有，避免重复打开同一 LMDB 环境。
            row=reader[indices[0]]
            for mode,sample in (("local",cropped),("preparation",preparation)):
                key=next(str(k) for k in np.asarray(row["scan_keys"]).reshape(-1)
                         if str(k).endswith(f"_{mode}_0"))
                with np.load(io.BytesIO(reader.get_meta(key)), allow_pickle=False) as condition:
                    jaw = condition["jaw_points"]
                    labels = condition["jaw_labels"]
                    present = bool(condition["jaw_present"])
                    if present:
                        ids = np.random.default_rng(1024).choice(len(jaw), self.JAW_POINTS, replace=len(jaw)<self.JAW_POINTS)
                        sample["jaw_points"] = torch.as_tensor(jaw[ids],dtype=torch.float32)
                        sample["jaw_labels"] = torch.as_tensor(labels[ids],dtype=torch.long)
                    else:
                        sample["jaw_points"].zero_()
                        sample["jaw_labels"].zero_()
                    sample["jaw_present"] = torch.tensor(present)
                    sample["view_features"] = torch.as_tensor(condition["view_features"],dtype=torch.float32)
                    sample["view_mask"] = torch.as_tensor(condition["view_mask"],dtype=torch.bool)
                    sample["view_scale_mm"] = torch.as_tensor(condition["view_scale_mm"],dtype=torch.float32)
            if bool(preparation["jaw_present"]):
                raise AssertionError("仅预备牙条件仍含邻牙")
            if bool(cropped["jaw_present"]):
                cropped["jaw_labels"].fill_(17)
            cropped["size_known"] = torch.tensor(True)
            config=LightFDGConfig()
            model=create_light_fdg_model(image_dim=first["view_features"].shape[-1],
                                         margin_points=first["margin_line"].shape[0],config=config).cuda()
            self.report.update(gpu=torch.cuda.get_device_name(0),
                               parameters=sum(p.numel() for p in model.parameters()),
                               bf16_supported=torch.cuda.is_bf16_supported())
            tests=[("full_fp32",lambda:self.check_forward(model,"full_fp32",[first])),
                   ("second_full_fp32",lambda:self.check_forward(model,"second",[second])),
                   ("cropped_unknown_fp32",lambda:self.check_forward(model,"cropped",[cropped])),
                   ("preparation_fp32",lambda:self.check_forward(model,"preparation",[preparation])),
                   ("masked_condition_invariance",lambda:self.check_invariance(model,preparation)),
                   ("train_forward_fp32",lambda:self.check_forward(model,"train",[first],train_mode=True))]
            if self.report["bf16_supported"]:
                tests.append(("train_forward_bf16",lambda:self.check_forward(model,"bf16",[first],bf16=True,train_mode=True)))
                tests.append(("preparation_bf16",lambda:self.check_forward(model,"prep_bf16",[preparation],bf16=True,train_mode=True)))
            for name,test in tests:
                stage=name
                try:
                    details=test()
                    self.report["checks"].append({"name":name,"passed":True,**details})
                except Exception as exc:
                    traceback.print_exc()
                    self.report["checks"].append({"name":name,"passed":False,"error_type":type(exc).__name__})
                    if isinstance(exc,torch.cuda.OutOfMemoryError):
                        torch.cuda.empty_cache()
                torch.cuda.empty_cache()
                self.save()
            self.report["passed"]=bool(self.report["checks"]) and all(c["passed"] for c in self.report["checks"])
        except Exception as exc:
            traceback.print_exc()
            self.report["fatal"]={"stage":stage,"error_type":type(exc).__name__}
            if isinstance(exc, ModuleNotFoundError):
                self.report["fatal"]["missing_module"] = exc.name
        finally:
            if dataset is not None:
                dataset.close()
            self.save()
        return bool(self.report["passed"])


if __name__=="__main__":
    regression=ModelRegression(Path(os.environ["TF_PROJECT"]),Path(os.environ["TF_DB"]),
                               Path(os.environ["TF_RESULTS"]))
    raise SystemExit(0 if regression.run() else 1)
