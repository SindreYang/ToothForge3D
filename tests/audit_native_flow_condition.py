"""双 Flow 固定权重诊断：条件交换、噪声稳定性、采样与速度场误差。
只读原有检查点，不训练，不使用真实 latent 作为自由生成输入。
"""
import json
import os
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from trellis2.modules.sparse import SparseTensor
from tests.prepare_v4_full50_cache import get_paths, save_json
from tests.train_native_structure_flow import ConditionalFlow, get_data, batch, SEED, SIGMA
from tests.train_native_shape_flow import ShapeFlow, load_sources
from tests.audit_native_joint_inference import load_flow, overlap
from tests.audit_native_exported_geometry import audit

class FlowDiagnostic:
    """复用已验收训练配置，对两个阶段使用相同的诊断协议。"""

    def __init__(self, stage):
        self.stage=stage
        self.out=Path(os.environ["TF_RESULTS"])
        self.out.mkdir(parents=True,exist_ok=False)
        self.base=Path(os.environ["TF_PROJECT"])/"outputs/regression/runs"
        _,self.digest,self.rows,_=get_paths()
        if stage=="structure":
            digest,source,self.z,self.occ,self.dec,self.data,self.index,train,self.held=get_data()
            self.model,ct,h=load_flow(self.base,"native-structure-flow-compact-48200501861",ConditionalFlow(compact=True),digest,stage,True)
            assert ct["source_vae_sha256"]==source
        elif stage=="shape":
            digest,hashes,rows,self.cache,self.data,train,self.held,self.mean,self.std,self.vae=load_sources()
            assert [r["cache_key"] for r in rows]==[r["cache_key"] for r in self.rows]
            self.model,ct,h=load_flow(self.base,"native-shape-flow-48470176394",ShapeFlow(),digest,stage)
            assert ct["source_sha256"]==hashes
            assert torch.allclose(self.mean,torch.tensor(ct["normalization_mean"],device="cuda"),atol=1e-6,rtol=1e-6)
            assert torch.allclose(self.std,torch.tensor(ct["normalization_std"],device="cuda"),atol=1e-6,rtol=1e-6)
        else:
            raise ValueError(stage)
        assert digest==self.digest
        self.model.eval().requires_grad_(False)
        self.train=[]
        groups=set()
        for i in train:
            row=self.rows[i]
            if row["slot"]==0 and row["group"] not in groups:
                self.train.append(i);groups.add(row["group"])
            if len(self.train)==20:break
        assert len(self.train)==len(self.held)==20
        self.report={"complete":False,"stage":stage,"weight_sha256":h,"manifest_sha256":digest,"cases":[],"protocol":"same noise across condition and sampler variants; shape uses true sparse support; teacher-forcing is a separate diagnostic, not free generation"}

    def feature(self, i):
        if self.stage=="structure":
            return self.z[self.index[[i]]],None,None,None
        c,f,center,scale=self.cache[self.rows[i]["cache_key"]]
        c=c.cuda()
        coords=torch.cat((torch.zeros_like(c[:,:1]),c),dim=1).int().contiguous()
        return (f.cuda()-self.mean)/self.std,coords,center,scale

    def velocity(self, x, coords, t, token):
        with torch.autocast("cuda",dtype=torch.bfloat16):
            if coords is None:
                return self.model.flow(x.contiguous(),t,token).float()
            v=self.model.flow(SparseTensor(x.contiguous(),coords),t,token)
            assert torch.equal(v.coords,coords)
            return v.feats.float()

    def sample(self, noise, coords, token, steps, cfg):
        x=noise.clone()
        zero=torch.zeros_like(token)
        for t in torch.linspace(1.,0.,steps+1,device="cuda")[:-1]:
            v=self.velocity(x,coords,t.expand(1)*1000,token)
            if cfg!=1:
                u=self.velocity(x,coords,t.expand(1)*1000,zero)
                v=u+cfg*(v-u)
            x=x-v/steps
        assert torch.isfinite(x).all()
        return x

    def evaluate(self, x, target, coords, center, scale, i, reference):
        result={"latent_rmse":float((x-target).square().mean().sqrt())}
        if coords is None:
            with torch.autocast("cuda",dtype=torch.bfloat16):
                p=self.dec(x)>0
            q=self.occ[self.index[[i]]].bool()
            result["64"]=overlap(p,q)
            result["16"]=overlap(F.max_pool3d(p.float(),4,4)>0,F.max_pool3d(q.float(),4,4)>0)
            return result
        v,f=self.vae.decode_latent(coords,x*self.std+self.mean,resolution=256,center_mm=center,scale_mm=scale)
        gt,gf,margin=reference
        metrics=audit(gt,gf,margin,v.cpu().numpy(),f.cpu().numpy())
        result.update(surface_mean_mm=metrics["surface_mean_mm"],surface_p95_mm=metrics["surface_p95_mm"],margin_max_mm=metrics["margin_to_surface"]["max_mm"],nonmanifold=metrics["topology"]["nonmanifold_edges"])
        return result

    @torch.no_grad()
    def run(self):
        for split,ids in (("train",self.train),("held",self.held)):
            for position,i in enumerate(ids):
                row=self.rows[i]
                # 优先选择同牙位的其他独立病例，避免仅通过牙位区分。
                same=[j for j in ids if self.rows[j]["fdi"]==row["fdi"] and self.rows[j]["group"]!=row["group"]]
                other=same[(position+1)%len(same)] if same else ids[(position+1)%len(ids)]
                assert i!=other and self.rows[other]["group"]!=row["group"]
                b=batch(self.data,[i]);c=self.model.encode(b)
                c_repeat=self.model.encode(b)
                c_swap=self.model.encode(batch(self.data,[other]))
                # 用有效 token 的整体尺度衡量重复编码和跨病例区别。
                rms=lambda a:float(a.float().square().mean().sqrt())
                enc={"rms":rms(c),"repeat_rmse":rms(c-c_repeat),"swap_rmse":rms(c-c_swap),
                     "swap_cosine":float(F.cosine_similarity(c.float().flatten(1),c_swap.float().flatten(1)).mean()),
                     "batch_repeat_rmse":rms(c-self.model.encode(batch(self.data,[i,other]))[:1])}
                target,coords,center,scale=self.feature(i)
                reference=None
                if coords is not None:
                    with np.load(row["target"],allow_pickle=False) as a:
                        reference=(a["vertices"],a["faces"],a["margin_line"])
                g=torch.Generator(device="cuda").manual_seed(SEED+100+i)
                noise=torch.randn(target.shape,device="cuda",generator=g)
                noise2=torch.randn(target.shape,device="cuda",generator=g)
                steps=25 if coords is None else 12
                modes={"correct":(c,noise,steps,3),"swapped":(c_swap,noise,steps,3),
                       "zero":(torch.zeros_like(c),noise,steps,1),"noise2":(c,noise2,steps,3),
                       "cfg1":(c,noise,steps,1),"long":(c,noise,steps*4,3)}
                item={"split":split,"row":i,"fdi":int(row["fdi"]),"swapped_row":other,"same_fdi":bool(self.rows[other]["fdi"]==row["fdi"]),"encoder":enc,"modes":{},"teacher":{}}
                predictions={}
                for name,(token,n,steps_used,cfg) in modes.items():
                    try:
                        x=self.sample(n,coords,token,steps_used,cfg)
                        item["modes"][name]=self.evaluate(x,target,coords,center,scale,i,reference)
                        predictions[name]=x
                    except Exception as e:
                        item["modes"][name]={"error":str(e)}
                for name,x in predictions.items():
                    if "correct" in predictions:
                        item["modes"][name]["delta_from_correct_rmse"]=rms(x-predictions["correct"])
                # 固定真实加噪 latent 和同一噪声，仅比较速度预测；禁止将此指标当作自由生成。
                for t in (.1,.5,.9,1.):
                    xt=(1-t)*target+(SIGMA+(1-SIGMA)*t)*noise
                    truth=(1-SIGMA)*noise-target
                    tt=torch.tensor([t*1000],device="cuda")
                    item["teacher"][str(t)]={name:float((self.velocity(xt,coords,tt,token)-truth).square().mean()) for name,token in (("correct",c),("swapped",c_swap),("zero",torch.zeros_like(c)))}
                self.report["cases"].append(item)
                save_json(self.out/"report.json",self.report)
                print("FLOW_DIAG_CASE",json.dumps(item,allow_nan=False),flush=True)
        summary={}
        for split in ("train","held"):
            items=[r for r in self.report["cases"] if r["split"]==split]
            d={"cases":len(items),"same_fdi_swaps":sum(r["same_fdi"] for r in items),"encoder":{},"modes":{},"teacher":{}}
            for k in items[0]["encoder"]:
                d["encoder"][k]=float(np.mean([r["encoder"][k] for r in items]))
            for name in items[0]["modes"]:
                good=[r["modes"][name] for r in items if "error" not in r["modes"][name]]
                m={"valid":len(good)}
                if good:
                    for k,v in good[0].items():
                        if isinstance(v,dict):
                            m[k]={kk:float(np.mean([r[k][kk] for r in good])) for kk in v}
                        elif isinstance(v,(int,float)):
                            m[k]=float(np.mean([r[k] for r in good]))
                d["modes"][name]=m
            for t in items[0]["teacher"]:
                d["teacher"][t]={k:float(np.mean([r["teacher"][t][k] for r in items])) for k in ("correct","swapped","zero")}
            summary[split]=d
        self.report.update(complete=True,summary=summary)
        save_json(self.out/"report.json",self.report)
        print("FLOW_DIAG_COMPLETE",json.dumps(summary,allow_nan=False),flush=True)
        assert all(m["valid"]==20 for d in summary.values() for m in d["modes"].values())

if __name__=="__main__":
    assert torch.cuda.device_count()==1
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    FlowDiagnostic(os.environ["TF_STAGE"]).run()
