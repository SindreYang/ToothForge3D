"""双 Flow 输入增强敏感性审计；只读权重、缓存，不训练。"""
import json
import os
from collections import defaultdict
import numpy as np
import torch
from tests.audit_native_flow_condition import FlowDiagnostic
from tests.audit_native_joint_inference import load_flow
from tests.prepare_v4_full50_cache import save_json
from tests.train_native_structure_flow import ConditionalFlow, batch, SEED
from tests.train_native_shape_flow import ShapeFlow


class AugmentationAudit(FlowDiagnostic):
    """相同病例与目标下比较完整扫描、旋转、裁剪和邻牙缺失。"""

    def get_conditions(self, full_index, index):
        """使用扫描确定的已缓存坐标变换，构造对应角度的完整输入。"""
        full=batch(self.data,[full_index])
        if index==full_index:
            return full
        with np.load(self.rows[full_index]["target"],allow_pickle=False) as a:
            origin0=a["origin"];frame0=a["frame"]
        with np.load(self.rows[index]["target"],allow_pickle=False) as a:
            origin=a["origin"];frame=a["frame"]
        r=torch.as_tensor(frame0.T@frame,device="cuda",dtype=torch.float32)
        d=torch.as_tensor((origin0-origin)@frame,device="cuda",dtype=torch.float32)
        full["jaw_points"]=full["jaw_points"].clone()
        full["jaw_points"][...,:3]=full["jaw_points"][...,:3]@r+d
        full["jaw_points"][...,3:]=full["jaw_points"][...,3:]@r
        full["margin_line"]=full["margin_line"]@r+d
        actual=self.data["margin_line"][index].cuda()
        line=full["margin_line"][0]
        shift=int(torch.linalg.vector_norm(line-actual[0],dim=-1).argmin())
        assert torch.allclose(torch.roll(line,-shift,0),actual,atol=2e-5,rtol=0)
        return full

    def get_metrics(self, i, cond, seed):
        """固定每个目标的初始噪声，评估自由生成及几何指标。"""
        target,coords,center,scale=self.feature(i)
        g=torch.Generator(device="cuda").manual_seed(seed)
        noise=torch.randn(target.shape,device="cuda",generator=g)
        torch.manual_seed(seed)
        token=self.model.encode(cond)
        x=self.sample(noise,coords,token,25 if coords is None else 12,3)
        reference=None
        if coords is not None:
            with np.load(self.rows[i]["target"],allow_pickle=False) as a:
                reference=(a["vertices"],a["faces"],a["margin_line"])
        metrics=self.evaluate(x,target,coords,center,scale,i,reference)
        if coords is None:
            return {"latent_rmse":metrics["latent_rmse"],"iou64":metrics["64"]["iou"],
                    "iou16":metrics["16"]["iou"],"recall16":metrics["16"]["recall"]}
        return metrics

    @staticmethod
    def summarize(items, key):
        """先在每个独立病例内平均，再对病例平均。"""
        groups=defaultdict(list)
        for item in items:
            if key in item:groups[item["group"]].append(item[key])
        if not groups:return None
        values=[{k:float(np.mean([m[k] for m in group])) for k in group[0]} for group in groups.values()]
        return {"cases":len(groups),"inputs":sum(map(len,groups.values())),
                **{k:float(np.mean([v[k] for v in values])) for k in values[0]}}

    @torch.no_grad()
    def run(self):
        full_by_group={self.rows[i]["group"]:i for i in self.held}
        groups=defaultdict(list)
        for i,row in enumerate(self.rows):
            if row["split"]=="val":groups[row["group"]].append(i)
        assert len(groups)==len(full_by_group)==20 and sum(map(len,groups.values()))==365
        spatial_path=f"native-flow-spatial-condition-{self.stage}-48736022906"
        self.report["protocol"]="paired full-context versus cached augmentation at same target roll and noise; each independent held case equally weighted; Shape uses true sparse support"
        self.report["models"]={}
        for name in ("original_condition","spatial_condition"):
            if name=="spatial_condition":
                model=ConditionalFlow(compact=True,spatial_condition=True) if self.stage=="structure" else ShapeFlow(spatial_condition=True)
                self.model,ct,h=load_flow(self.base,spatial_path,model,self.digest,self.stage,self.stage=="structure")
                assert ct["condition_parameters"]==1128704
                self.report["models"][name]={"sha256":h}
            else:self.report["models"][name]={"sha256":self.report["weight_sha256"]}
            records=[];full_records=[]
            for group,indices in groups.items():
                full_index=full_by_group[group]
                by_roll={}
                for i in indices:
                    roll=int(self.rows[i]["roll_index"])
                    by_roll.setdefault(roll,[]).append(i)
                assert set(by_roll)=={0,1,2,3}
                for roll,ids in by_roll.items():
                    i=ids[0]
                    seed=SEED+int(self.rows[i]["source_index"])*17+roll
                    full_metrics=self.get_metrics(i,self.get_conditions(full_index,i),seed)
                    full_records.append({"group":str(group),"roll":roll,"metrics":full_metrics})
                    for j in ids:
                        row=self.rows[j]
                        metrics=full_metrics if j==full_index else self.get_metrics(j,batch(self.data,[j]),seed)
                        rec={"group":str(group),"row":j,"roll":roll,"mode":row["mode"],"metrics":metrics,
                             "delta":{k:metrics[k]-full_metrics[k] for k in metrics}}
                        records.append(rec)
                print("AUG_AUDIT_CASE",self.stage,name,self.rows[full_index]["source_index"],len(records),flush=True)
            modes=sorted({r["mode"] for r in records})
            summary={"full_by_roll":{str(k):self.summarize([r for r in full_records if r["roll"]==k],"metrics") for k in range(4)},
                     "cached_by_mode":{m:{"metrics":self.summarize([r for r in records if r["mode"]==m],"metrics"),
                                          "delta_vs_full_same_roll":self.summarize([r for r in records if r["mode"]==m],"delta")} for m in modes}}
            self.report["models"][name].update(records=records,full_records=full_records,summary=summary)
            save_json(self.out/"report.json",self.report)
            print("AUG_AUDIT_MODEL",self.stage,name,json.dumps(summary,allow_nan=False),flush=True)
            assert len(records)==365 and len(full_records)==80
        self.report["complete"]=True
        save_json(self.out/"report.json",self.report)
        print("AUG_AUDIT_COMPLETE",self.stage,flush=True)


if __name__=="__main__":
    assert torch.cuda.device_count()==1
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    AugmentationAudit(os.environ["TF_STAGE"]).run()
