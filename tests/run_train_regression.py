"""阶段4：真实训练器四次更新、独立验证、保存和恢复往返。"""
from __future__ import annotations

from dataclasses import replace
import json
import math
import os
from pathlib import Path
import traceback

import torch
from torch.utils.data import Subset

from src.datasets import FDGDataset
from src.model import LightFDGConfig, create_light_fdg_model
from src.train import FDGTrainer, FDGTrainingConfig
from sindre.ai.utils import load_checkpoint
from tests.run_model_regression import ModelRegression


class BoundedTrainer(FDGTrainer):
    """仅在回归中限制真实数据 Loader，不修改生产训练循环。"""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.selected_groups = {}
        self.selected_counts = {}

    def make_loader(self, dataset, training):
        if not isinstance(dataset, Subset):
            raise ValueError("冒烟测试必须由正式病例分组逻辑划分")
        # 训练选择两条真实记录，验证只选一条原始冠。
        candidates = dataset.indices
        source = dataset.dataset
        groups = source.get_source_groups()
        positions = []
        limit = 2 if training else 1
        seen = set()
        for i,(index,augment) in enumerate(candidates):
            if groups[index] in seen:
                continue
            if not bool(source[(index,False)]["size_prior_mask"]):
                continue
            positions.append(i)
            seen.add(groups[index])
            if len(positions)==limit:
                break
        if len(positions)!=limit:
            raise ValueError("真实冒烟病例数量不足")
        self.selected_groups[training]=seen
        self.selected_counts[training]=len(positions)
        if False in self.selected_groups and True in self.selected_groups:
            if self.selected_groups[False] & self.selected_groups[True]:
                raise ValueError("训练验证病例泄漏")
        return super().make_loader(Subset(dataset,positions),training)


class TrainRegression(ModelRegression):
    LOSS_RUN = "46170885187-1"

    def __init__(self,project,source,output):
        super().__init__(project,source,output)
        self.report.update(stage="train_smoke",formal_training=False,optimizer_steps=0)

    def save(self):
        self.output.mkdir(parents=True,exist_ok=True)
        (self.output/"train_aggregate.json").write_text(
            json.dumps(self.report,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")

    @staticmethod
    def steps(checkpoint):
        state=checkpoint["optimizer"]["state"]
        return max(int(v["step"]) for v in state.values() if "step" in v)

    @staticmethod
    def changed(before,after):
        return any(not torch.equal(before[k],after[k]) for k in before
                   if k in after and before[k].is_floating_point() and k.endswith("weight"))

    @staticmethod
    def check_metrics(metrics):
        numeric={k:float(v) for k,v in metrics.items() if isinstance(v,(float,int))}
        if not all(math.isfinite(v) for v in numeric.values()):
            raise FloatingPointError("训练/验证指标非有限")
        if not {"train_loss","val_loss","train_margin_mm","val_margin_mm"} <= numeric.keys():
            raise ValueError("训练、验证或 Mesh Loss 未执行")
        return numeric

    def compare_reload(self, checkpoint_path, sample, expected):
        config=LightFDGConfig()
        a=create_light_fdg_model(image_dim=sample["view_features"].shape[-1],
             margin_points=sample["margin_line"].shape[0],config=config).cuda().eval()
        epoch,_,_=load_checkpoint(str(checkpoint_path),a,strict=True,map_location="cpu")
        if epoch!=2 or any(not torch.equal(v.cpu(),expected[k]) for k,v in a.state_dict().items()):
            raise AssertionError("checkpoint 重载参数不一致")
        inputs,coords,_=self.get_condition_batch([sample])
        with torch.no_grad():
            torch.manual_seed(777)
            torch.cuda.manual_seed_all(777)
            first=a(inputs,coords)
            b=create_light_fdg_model(image_dim=sample["view_features"].shape[-1],
                margin_points=sample["margin_line"].shape[0],config=config).cuda().eval()
            b.load_state_dict(expected,strict=True)
            torch.manual_seed(777)
            torch.cuda.manual_seed_all(777)
            second=b(inputs,coords)
            diffs={}
            for key in ("coarse_logits","fine_logits","dual_offsets","intersected_logits","predicted_size"):
                diffs[key]=float((first[key]-second[key]).abs().max())
                if not torch.allclose(first[key],second[key],atol=1e-5,rtol=1e-5):
                    raise AssertionError("checkpoint 往返预测不一致")
        return diffs

    def run(self):
        stage="loss_gate"
        try:
            prior=json.loads((self.root/"runs"/self.LOSS_RUN/"loss_aggregate.json").read_text())
            if prior.get("passed") is not True or prior.get("backward_steps")!=4:
                raise ValueError("阶段3尚未通过")
            stage="data_gate"
            indices=self.check_data()
            free,total=torch.cuda.mem_get_info()
            budget=min(self.MAX_ALLOCATOR_MIB*2**20,int(.70*free))
            if budget<1024*2**20:
                raise RuntimeError("本机显存不足")
            torch.cuda.set_per_process_memory_fraction(budget/total,device=0)
            torch.backends.cudnn.benchmark=False
            self.report.update(loss_gate_passed=True,allocator_budget_mib=budget/2**20,
                               gpu=torch.cuda.get_device_name(0),batch_size=1,
                               jaw_points=self.JAW_POINTS,query_count=self.QUERY_COUNT)
            checkpoints=self.output/"smoke_checkpoints"
            config=FDGTrainingConfig(epochs=2,batch_size=1,num_workers=0,
                jaw_points=self.JAW_POINTS,query_count=self.QUERY_COUNT,
                margin_every=1,device="cuda",use_bf16=True,generation_val_cases=0,
                checkpoint_dir=str(checkpoints),val_fraction=.10)
            torch.cuda.reset_peak_memory_stats()
            stage="first_epoch"
            trainer=BoundedTrainer(config=config)
            first_metrics=trainer.run(self.database,stop_after_epoch=1)
            first=torch.load(checkpoints/"last.pt",map_location="cpu",weights_only=True)
            if first["curr_iter"]!=1 or self.steps(first)!=2:
                raise AssertionError("首轮更新次数异常")
            self.report["optimizer_steps"]=2
            self.report["first_epoch"]=self.check_metrics(first_metrics)
            self.report["checks"].append({"name":"first_epoch_checkpoint","passed":True,
                 "optimizer_steps":2,"train_records":2,"val_records":1,
                 "disjoint_source_groups":not bool(trainer.selected_groups[True]&trainer.selected_groups[False])})
            del trainer
            torch.cuda.empty_cache()
            self.save()
            stage="resume_epoch"
            resumed=BoundedTrainer(config=replace(config,resume=True))
            second_metrics=resumed.run(self.database)
            second=torch.load(checkpoints/"last.pt",map_location="cpu",weights_only=True)
            if second["curr_iter"]!=2 or self.steps(second)!=4:
                raise AssertionError("恢复后优化器步数不连续")
            if not self.changed(first["state_dict"],second["state_dict"]):
                raise AssertionError("恢复后权重没有更新")
            if second["scheduler"]["last_epoch"]!=2 or first["scheduler"]["last_epoch"]!=1:
                raise AssertionError("学习率调度没有恢复")
            self.report["optimizer_steps"]=4
            self.report["second_epoch"]=self.check_metrics(second_metrics)
            self.report["checks"].append({"name":"resume_checkpoint","passed":True,
                 "optimizer_steps":4,"weights_changed":True,"scheduler_continuous":True})
            del resumed
            torch.cuda.empty_cache()
            self.save()
            stage="reload"
            dataset=FDGDataset(self.database,query_count=self.QUERY_COUNT,
                               jaw_points=self.JAW_POINTS,augment=False)
            try:
                sample=dataset[indices[0]]
            finally:
                dataset.close()
            differences=self.compare_reload(checkpoints/"last.pt",sample,second["state_dict"])
            self.report["checks"].append({"name":"checkpoint_prediction_roundtrip","passed":True,
                                         "max_abs_differences":differences})
            self.report["passed"]=True
        except Exception as exc:
            traceback.print_exc()
            last=traceback.extract_tb(exc.__traceback__)[-1]
            self.report["fatal"]={"stage":stage,"error_type":type(exc).__name__,
                                  "function":last.name,"line":last.lineno}
        finally:
            if torch.cuda.is_available():
                self.report["peak_allocated_mib"]=round(torch.cuda.max_memory_allocated()/2**20,2)
                self.report["peak_reserved_mib"]=round(torch.cuda.max_memory_reserved()/2**20,2)
            self.save()
        return bool(self.report["passed"])


if __name__=="__main__":
    regression=TrainRegression(Path(os.environ["TF_PROJECT"]),Path(os.environ["TF_DB"]),
                               Path(os.environ["TF_RESULTS"]))
    raise SystemExit(0 if regression.run() else 1)
