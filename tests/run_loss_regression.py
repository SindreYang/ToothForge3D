"""阶段3：真实生产模型、缓存病例与原生网格损失的有限步反向验收。"""
from __future__ import annotations

from contextlib import nullcontext
import json
import os
from pathlib import Path
import time
import traceback

import torch

from src.datasets import FDGDataset
from src.losses import CrownFDGLoss
from src.model import LightFDGConfig, create_light_fdg_model
from src.train import get_margin_meshes
from src.utils import CrownFDG, FDGConfig
from tests.run_model_regression import ModelRegression


class LossRegression(ModelRegression):
    """只做四次反向传播，无优化器、无 Epoch、无训练权重保存。"""

    MODEL_RUN = "46170344086-1"

    def __init__(self, project, source, output):
        super().__init__(project, source, output)
        self.report.update(stage="loss", optimizer_steps=0, backward_steps=0)

    def save(self):
        self.output.mkdir(parents=True, exist_ok=True)
        (self.output/"loss_aggregate.json").write_text(
            json.dumps(self.report,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")

    @staticmethod
    def get_batch(sample):
        cpu_only = {"fdg_coords","fdg_offsets","fdg_intersected","fdg_center_mm","fdg_scale_mm"}
        return {k:v if k in cpu_only else v.cuda() for k,v in FDGDataset.collate([sample]).items()}

    def check_loss(self,model,criterion,converter,sample,*,bf16,mesh):
        """分别检查梯度存在性、有限性、颈缘和尺寸网格梯度及显存。"""
        model.train()
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        batch=self.get_batch(sample)
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=bf16):
            prediction=model(batch,batch["fine_coords"])
        meshes=get_margin_meshes(model,prediction,batch,converter,criterion) if mesh else None
        terms=criterion(prediction,batch,margin_meshes=meshes)
        expected={"loss","coarse","fine","offset","intersection","size_prior"}
        if mesh:
            expected.update({"margin","size","margin_mm","size_mae_mm",
                             "pred_to_margin_loss","margin_to_pred_loss",
                             "pred_to_margin_max_mm","margin_to_pred_max_mm"})
        if not expected <= terms.keys() or not all(torch.isfinite(v).all() for v in terms.values()):
            raise AssertionError("缺少损失或存在非有限值")
        geometry_grad={}
        if mesh:
            for name in ("margin","size","pred_to_margin_loss","margin_to_pred_loss"):
                grad=torch.autograd.grad(terms[name],model.local_head[-1].weight,retain_graph=True)[0]
                norm=float(grad.float().norm())
                if not torch.isfinite(grad).all() or (float(terms[name].detach())>1e-8 and norm<=0):
                    raise AssertionError(f"{name} 未向几何头传播有效梯度")
                geometry_grad[name]=norm
        terms["loss"].backward()
        groups={"coarse_head":model.coarse_head,"local_head":model.local_head,
                "point_encoder":model.condition_encoder.point_encoder,
                "size_predictor":model.condition_encoder.size_predictor,
                "view_projection":model.condition_encoder.view_projection}
        grad_norms={}
        for name,group in groups.items():
            grads=[p.grad for p in group.parameters() if p.grad is not None]
            if not grads or not all(torch.isfinite(g).all() for g in grads):
                raise AssertionError(f"{name} 梯度缺失或非有限")
            norm=float(torch.stack([g.float().square().sum() for g in grads]).sum().sqrt())
            if norm<=0:
                raise AssertionError(f"{name} 梯度全零")
            grad_norms[name]=norm
        if not all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()):
            raise AssertionError("存在非有限模型梯度")
        torch.cuda.synchronize()
        self.report["backward_steps"]+=1
        return {"loss_terms":{k:float(v.detach().float()) for k,v in terms.items()},
                "gradient_norms":grad_norms,"mesh_gradient_norms":geometry_grad,
                "fdg_cells":len(sample["fdg_coords"]),
                "mesh_vertices":len(meshes[0][0]) if meshes else 0,
                "reference_margin_edges":len(meshes[0][2]) if meshes else 0,
                "seconds":round(time.perf_counter()-start,4),
                "peak_allocated_mib":round(torch.cuda.max_memory_allocated()/2**20,2),
                "peak_reserved_mib":round(torch.cuda.max_memory_reserved()/2**20,2)}

    def run(self):
        dataset=None
        stage="model_gate"
        try:
            prior=json.loads((self.root/"runs"/self.MODEL_RUN/"model_aggregate.json").read_text())
            if prior.get("passed") is not True or len(prior.get("checks",[]))!=8:
                raise ValueError("阶段2未通过")
            stage="data_gate"
            indices=self.check_data()
            stage="memory"
            free,total=torch.cuda.mem_get_info()
            budget=min(self.MAX_ALLOCATOR_MIB*2**20,int(.70*free))
            if budget<1024*2**20:
                raise RuntimeError("本机可用显存不足")
            torch.cuda.set_per_process_memory_fraction(budget/total,device=0)
            torch.manual_seed(1024)
            torch.cuda.manual_seed_all(1024)
            torch.backends.cudnn.benchmark=False
            self.report.update(gpu=torch.cuda.get_device_name(0),
                               allocator_budget_mib=budget/2**20,batch_size=1,
                               jaw_points=self.JAW_POINTS,query_count=self.QUERY_COUNT,
                               model_gate_passed=True)
            stage="load_model"
            dataset=FDGDataset(self.database,query_count=self.QUERY_COUNT,
                               jaw_points=self.JAW_POINTS,augment=False)
            sample=dataset[indices[0]]
            if not bool(sample["jaw_present"]) or not bool(sample["size_prior_mask"]):
                raise ValueError("实际梯度验收需要原始有邻牙病例")
            model=create_light_fdg_model(image_dim=sample["view_features"].shape[-1],
                        margin_points=sample["margin_line"].shape[0],config=LightFDGConfig()).cuda()
            criterion=CrownFDGLoss()
            converter=CrownFDG(FDGConfig(resolution=128))
            for bf16 in (False,True):
                if bf16 and not torch.cuda.is_bf16_supported():
                    raise RuntimeError("实际 BF16 验收环境不支持")
                for mesh in (False,True):
                    stage=("bf16" if bf16 else "fp32")+("_mesh" if mesh else "_voxel")
                    try:
                        result=self.check_loss(model,criterion,converter,sample,bf16=bf16,mesh=mesh)
                        self.report["checks"].append({"name":stage,"passed":True,**result})
                    except Exception as exc:
                        traceback.print_exc()
                        info={"name":stage,"passed":False,"error_type":type(exc).__name__}
                        last=traceback.extract_tb(exc.__traceback__)[-1]
                        info.update(function=last.name,line=last.lineno)
                        self.report["checks"].append(info)
                    finally:
                        model.zero_grad(set_to_none=True)
                        torch.cuda.empty_cache()
                        self.save()
            self.report["passed"]=len(self.report["checks"])==4 and all(c["passed"] for c in self.report["checks"])
        except Exception as exc:
            traceback.print_exc()
            last=traceback.extract_tb(exc.__traceback__)[-1]
            self.report["fatal"]={"stage":stage,"error_type":type(exc).__name__,
                                  "function":last.name,"line":last.lineno}
        finally:
            if dataset is not None:
                dataset.close()
            self.save()
        return bool(self.report["passed"])


if __name__=="__main__":
    regression=LossRegression(Path(os.environ["TF_PROJECT"]),Path(os.environ["TF_DB"]),
                              Path(os.environ["TF_RESULTS"]))
    raise SystemExit(0 if regression.run() else 1)
