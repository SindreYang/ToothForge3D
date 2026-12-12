"""固定权重诊断：交线概率阈值、分类排序能力及网格连续性。"""
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import torch
from src.direct_fdg import DirectFDG
from tests.train_direct_fdg import DirectFDGTraining
from tests.train_native_structure_flow import batch,SEED,REVISION
from tests.train_native_shape_flow import summarize
from tests.audit_direct_fdg_geometry import GeometryDiagnostic
from tests.prepare_v4_full50_cache import save_json


class IntersectionAudit:
    """在同一真实支撑及固定预测支撑上扫描交线阈值，不更新参数。"""

    thresholds=(.15,.25,.35,.5,.65)

    def __init__(self):
        self.data=DirectFDGTraining()
        self.out=self.data.out
        self.root=Path(os.environ["TF_PROJECT"])/"outputs/regression/runs"
        self.report={"complete":False,"manifest_sha256":self.data.contract["manifest_sha256"],
                     "protocol":"oracle256 geometry-head diagnostic and free fine support from true16. Sweep is exploratory on original held20; no independent tuning/test split.",
                     "weights":{},"cases":[]}

    @staticmethod
    def classification(prob,gt,threshold):
        """真实256³支撑上的二分类统计，阈值不改变预测偏移。"""
        pred=prob>threshold
        tp=int((pred&gt).sum());fp=int((pred&~gt).sum());fn=int((~pred&gt).sum())
        return {"precision":tp/max(1,tp+fp),"recall":tp/max(1,tp+fn),
                "f1":2*tp/max(1,2*tp+fp+fn),"predicted":tp+fp,"target":tp+fn,
                "positive_rate":float(pred.float().mean())}

    @staticmethod
    def ranking(prob,gt):
        """按概率排序评估PR-AUC（AP）及ROC-AUC；以相同概率分组消除排序并列偏差。"""
        p=prob.flatten().cpu().numpy();y=gt.flatten().cpu().numpy().astype(np.int64)
        order=np.argsort(-p,kind="stable");p=p[order];y=y[order]
        ends=np.r_[np.flatnonzero(p[:-1]!=p[1:]),len(p)-1]
        tp=np.cumsum(y)[ends];fp=ends+1-tp
        recall=tp/max(1,int(y.sum()));precision=tp/(ends+1)
        fpr=fp/max(1,int(len(y)-y.sum()))
        return {"ap":float(np.sum(np.diff(np.r_[0.,recall])*precision)),
                "roc_auc":float(np.sum(np.diff(np.r_[0.,fpr])*(np.r_[0.,recall][:-1]+recall)/2)),
                "positive_rate":float(y.mean()),"positive_mean_probability":float(p[y==1].mean()),
                "negative_mean_probability":float(p[y==0].mean())}

    @torch.no_grad()
    def run(self):
        for mode,folder in (("none","unet-geometry-fdg-shape-48830084223"),
                            ("single","direct-fdg-grid-single-48947314651"),
                            ("multi","direct-fdg-grid-multi-48947314651")):
            path=self.root/folder/"best.pt"
            ck=torch.load(path,map_location="cpu",weights_only=False,mmap=True)
            contract=ck["contract"]
            assert contract["manifest_sha256"]==self.report["manifest_sha256"] and contract["revision"]==REVISION
            assert contract["stage"]=="shape" and contract.get("interpolation","none")==mode
            assert ck["step"]==ck["epoch"]*1820
            model=DirectFDG(interpolation=mode).cuda().eval().requires_grad_(False)
            model.load_state_dict(ck["model"],strict=True)
            with path.open("rb") as f:sha=hashlib.file_digest(f,"sha256").hexdigest()
            self.report["weights"][mode]={"epoch":ck["epoch"],"sha256":sha}
            del ck
            for i in self.data.held:
                row=self.data.rows[i];cond=batch(self.data.data,[i])
                keys,off,gt=self.data.targets([i]);gt=gt.bool()
                with np.load(row["target"],allow_pickle=False) as a:
                    reference=(a["vertices"],a["faces"],a["margin_line"])
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    _,c,p,f=model(cond,keys[16],keys)
                    levels,free_c,free_p,free_f=model(cond,keys[16])
                k=model.get_keys(c,256)
                loc=torch.searchsorted(keys[256],k)
                assert torch.equal(keys[256][loc],k)
                gt=gt[loc];prob=f.sigmoid()
                item={"model":mode,"row":i,"fdi":int(row["fdi"]),
                      "ranking":self.ranking(prob,gt),
                      "offset_l1_voxel":float((p-off[loc]).abs().mean()),
                      "thresholds":{}}
                for t in self.thresholds:
                    result={"classification":self.classification(prob,gt,t)}
                    for name,coords,offsets,flags in (("oracle256",c,p,prob>t),
                        ("free256",free_c,free_p,free_f.sigmoid()>t)):
                        try:
                            result[name]={"valid":True,"geometry":GeometryDiagnostic.geometry(self,row,cond,coords,offsets,flags,reference,None)}
                        except torch.cuda.OutOfMemoryError:raise
                        except Exception as e:result[name]={"valid":False,"error":str(e)}
                    item["thresholds"][str(t)]=result
                self.report["cases"].append(item)
                save_json(self.out/"report.json",self.report)
                print("FLAG_AUDIT_CASE",mode,i,flush=True)
            del model
        summary={}
        for mode in self.report["weights"]:
            items=[a for a in self.report["cases"] if a["model"]==mode]
            assert len(items)==20
            s={"ranking":{k:float(np.mean([a["ranking"][k] for a in items])) for k in items[0]["ranking"]},
               "offset_l1_voxel":float(np.mean([a["offset_l1_voxel"] for a in items])),"thresholds":{}}
            for t in self.thresholds:
                rs=[a["thresholds"][str(t)] for a in items]
                p={"classification":{k:float(np.mean([a["classification"][k] for a in rs])) for k in rs[0]["classification"]}}
                for name in ("oracle256","free256"):
                    valid=[a[name]["geometry"] for a in rs if a[name]["valid"]]
                    p[name]={"attempted":20,"valid":len(valid),"failed":20-len(valid),**(summarize(valid) if valid else {})}
                s["thresholds"][str(t)]=p
            summary[mode]=s
        self.report.update(complete=True,summary=summary)
        save_json(self.out/"report.json",self.report)
        print("FLAG_AUDIT_COMPLETE",json.dumps(summary,allow_nan=False),flush=True)


if __name__=="__main__":
    assert torch.cuda.device_count()==1 and "4090" in torch.cuda.get_device_name(0)
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    IntersectionAudit().run()
