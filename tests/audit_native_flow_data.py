"""只读审计双 Flow 实际使用的数据、增强与空间对应关系。"""
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np


class FlowDataAudit:
    """核对全部4005个输入与880个FDG目标，独立病例级统计。"""

    def __init__(self):
        project=Path(os.environ["TF_PROJECT"])
        self.digest=hashlib.sha256((project/"datasets/augmented_manifest.json").read_bytes()).hexdigest()
        self.root=project/"outputs/training/v4_full50_cache_v1"/self.digest[:16]
        inv=json.loads((project/"outputs/training/v4_z_only_roll4_open_crown_v1"/self.digest[:16]/"inventory.json").read_text())
        assert inv["complete"] and not inv["errors"] and inv["manifest_sha256"]==self.digest
        self.rows=sorted(inv["entries"],key=lambda r:(int(r["source_index"]),int(r["slot"])))
        self.targets={}
        self.cases=[]
        self.errors=[]
        self.out=Path(os.environ["TF_RESULTS"])
        self.out.mkdir(parents=True,exist_ok=False)
        cache=json.loads((self.root/"inventory.json").read_text())
        assert cache["complete"] and not cache["errors"] and cache["manifest_sha256"]==self.digest
        self.cache_keys=set(cache["targets"])
        assert len(self.cache_keys)==880

    @staticmethod
    def stats(x):
        a=np.asarray(x,np.float64)
        return {"min":float(a.min()),"mean":float(a.mean()),"median":float(np.median(a)),"p95":float(np.quantile(a,.95)),"max":float(a.max())}

    def load_target(self,row):
        key=f'{row["source_index"]}_{row["roll_index"]}'
        if key in self.targets:
            assert self.targets[key]["path"]==row["target"]
            return self.targets[key]
        with np.load(row["target"],allow_pickle=False) as t:
            assert int(t["source_index"])==int(row["source_index"]) and int(t["fdi"])==int(row["fdi"])
            assert str(t["manifest_sha256"])==self.digest
            v=t["vertices"].astype(np.float64);m=t["margin_line"].astype(np.float64)
            f=t["frame"];origin=t["origin"];angle=float(t["roll"])
        assert len(v)>0 and m.shape==(128,3) and np.isfinite(v).all() and np.isfinite(m).all()
        center=m.mean(0);span=np.ptp(m,axis=0);scale=2*max(1.4*float(span.max()),10.)/(1-2*.08)
        assert key in self.cache_keys
        with np.load(self.root/(key+".npz"),allow_pickle=False) as c:
            xyz=c["coords"].astype(np.int64)
            cc=c["center_mm"];cs=float(c["scale_mm"])
            cm=c["margin_line_mm"]
            resolution=int(c["resolution"])
        assert resolution==256 and len(xyz)>0 and xyz.min()>=0 and xyz.max()<256
        occ64=np.unique((xyz[:,0]//4)*4096+(xyz[:,1]//4)*64+xyz[:,2]//4)
        occ16=np.unique((xyz[:,0]//16)*256+(xyz[:,1]//16)*16+xyz[:,2]//16)
        entry={"path":row["target"],"line":m,"frame":f,"origin":origin,"roll":angle,
               "frame_orth_error":float(np.max(np.abs(f.T@f-np.eye(3)))),
               "frame_det":float(np.linalg.det(f)),
               "cache_center_error_mm":float(np.linalg.norm(cc-center)),
               "cache_scale_error_mm":abs(cs-scale),
               "cache_margin_error_mm":float(np.linalg.norm(cm-m,axis=1).max()),
               "target_outside_fraction":float((np.abs((v-center)/scale)>.5).any(1).mean()),
               "size_mm":np.ptp(v,axis=0).tolist(),
               "target_z_p99_mm":float(np.quantile(v[:,2],.99)),
               "target_z_p01_mm":float(np.quantile(v[:,2],.01)),
               "target_center_mm":v.mean(0).tolist(),
               "occ64":occ64,"occ16":occ16}
        self.targets[key]=entry
        return entry

    def audit_row(self,row):
        t=self.load_target(row)
        with np.load(row["file"],allow_pickle=False) as a:
            assert int(a["source_index"])==int(row["source_index"]) and int(a["fdi"])==int(row["fdi"])
            assert int(a["roll_index"])==int(row["roll_index"]) and str(a["manifest_sha256"])==self.digest
            p=a["jaw_points"].astype(np.float64);labels=a["jaw_labels"];line=a["margin_line"].astype(np.float64)
            jaw=int(a["jaw"]);pos=int(a["target_position"]);nprep=int(a["preparation_points"])
        fdi=int(row["fdi"])
        expected_pos=fdi%10+8*((fdi//10-1)%2)
        assert jaw==int(fdi>=30) and pos==expected_pos
        assert p.shape==(4096,6) and labels.shape==(4096,) and line.shape==(128,3)
        assert np.isfinite(p).all() and np.isfinite(line).all() and labels.min()>=0 and labels.max()<=17
        assert nprep==int(row["preparation_points"]) and int((labels==pos).sum())==nprep
        # 环形起点变化是合法增强，不将其误判为空间错位。
        m=t["line"]
        first=np.argsort(np.linalg.norm(m-line[0],axis=1))[:4]
        err=min(float(np.linalg.norm(line-np.roll(m,-int(i),axis=0),axis=1).max()) for i in first)
        center=line.mean(0);scale=2*max(1.4*float(np.ptp(line,axis=0).max()),10.)/(1-2*.08)
        prep=p[labels==pos,:3];context=p[labels!=pos,:3]
        # 完整病例的输入描述符只依赖实际扫描及颈缘线；目标仅用于后续评估。
        def describe(x):
            if not len(x):return np.zeros(9)
            return np.r_[x.mean(0),x.std(0),np.ptp(x,axis=0)]
        descriptor=np.r_[describe(line),describe(prep),describe(context)]
        item={"source_index":int(row["source_index"]),"split":row["split"],"group":str(row["group"]),"fdi":fdi,
              "slot":int(row["slot"]),"roll_index":int(row["roll_index"]),"mode":row["mode"],"nprep":nprep,
              "margin_alignment_max_mm":err,"frame_center_difference_mm":float(np.linalg.norm(center-m.mean(0))),
              "frame_scale_difference_mm":abs(scale-2*max(1.4*float(np.ptp(m,axis=0).max()),10.)/(1-2*.08)),
              "prep_center_z_mm":float(prep.mean(0)[2]),"prep_center_xy_mm":float(np.linalg.norm(prep.mean(0)[:2])),
              "context_outside_fdg_fraction":float((np.abs((context-center)/scale)>.5).any(1).mean()) if len(context) else None,
              "normal_length_mean":float(np.linalg.norm(p[:,3:],axis=1).mean()),"descriptor":descriptor.tolist()}
        return item

    def run(self):
        for i,row in enumerate(self.rows):
            try:self.cases.append(self.audit_row(row))
            except Exception as e:self.errors.append({"row":i,"source":int(row["source_index"]),"error":str(e)})
            if (i+1)%500==0:print("FLOW_DATA_PROGRESS",i+1,"errors",len(self.errors),flush=True)
        summary={}
        for split in ("train","val"):
            entries=[r for r in self.cases if r["split"]==split]
            full=[r for r in entries if r["slot"]==0]
            targets=[self.targets[f'{r["source_index"]}_{r["roll_index"]}'] for r in entries if r["slot"]==r["roll_index"]]
            assert len(full)>0 and len(targets)>0
            d={"inputs":len(entries),"independent_cases":len({r["group"] for r in entries}),"unique_rotated_targets":len(targets),
               "fdi_cases":dict(Counter(str(r["fdi"]) for r in full)),"modes":dict(Counter(r["mode"] for r in entries)),
               "rolls":dict(Counter(str(r["roll_index"]) for r in entries)),
               "condition_margin_max_mm":self.stats([r["margin_alignment_max_mm"] for r in entries]),
               "condition_frame_center_mm":self.stats([r["frame_center_difference_mm"] for r in entries]),
               "condition_frame_scale_mm":self.stats([r["frame_scale_difference_mm"] for r in entries]),
               "target_frame_center_mm":self.stats([t["cache_center_error_mm"] for t in targets]),
               "target_frame_scale_mm":self.stats([t["cache_scale_error_mm"] for t in targets]),
               "cache_margin_max_mm":self.stats([t["cache_margin_error_mm"] for t in targets]),
               "frame_orth_error":self.stats([t["frame_orth_error"] for t in targets]),
               "frame_det":self.stats([t["frame_det"] for t in targets]),
               "target_outside_fraction":self.stats([t["target_outside_fraction"] for t in targets]),
               "target_height_mm":self.stats([self.targets[f'{r["source_index"]}_0']["size_mm"][2] for r in full]),
               "prep_center_xy_mm":self.stats([r["prep_center_xy_mm"] for r in full]),
               "prep_center_z_mm":self.stats([r["prep_center_z_mm"] for r in full]),
               "full_context_outside_fdg_fraction":self.stats([r["context_outside_fdg_fraction"] for r in full if r["context_outside_fdg_fraction"] is not None])}
            summary[split]=d
        # 仅用同牙位训练原始病例作最近邻基线，禁止验证目标参与输入选择。
        train=[r for r in self.cases if r["split"]=="train" and r["slot"]==0]
        val=[r for r in self.cases if r["split"]=="val" and r["slot"]==0]
        nn=[]
        for r in val:
            candidates=[a for a in train if a["fdi"]==r["fdi"]]
            x=np.asarray([a["descriptor"] for a in candidates])
            scale=x.std(0).clip(.05,None)
            distances=np.linalg.norm((x-np.asarray(r["descriptor"]))/scale,axis=1)
            target=self.targets[f'{r["source_index"]}_0']
            def iou(a,size):
                p=self.targets[f'{a["source_index"]}_0'][f"occ{size}"]
                q=target[f"occ{size}"]
                n=len(np.intersect1d(p,q,assume_unique=True))
                return n/(len(p)+len(q)-n)
            near=candidates[int(distances.argmin())]
            nn.append({"source_index":r["source_index"],"fdi":r["fdi"],"nearest_source":near["source_index"],
                       "input_distance":float(distances.min()),"nearest_iou64":iou(near,64),"nearest_iou16":iou(near,16),
                       "oracle_best_iou64":max(iou(a,64) for a in candidates),"oracle_best_iou16":max(iou(a,16) for a in candidates)})
        summary["nearest_neighbor"]={k:self.stats([a[k] for a in nn]) for k in ("input_distance","nearest_iou64","nearest_iou16","oracle_best_iou64","oracle_best_iou16")}
        assert not ({r["group"] for r in train}&{r["group"] for r in val})
        report={"complete":not self.errors and len(self.cases)==4005 and len(self.targets)==880,
                "manifest_sha256":self.digest,"summary":summary,"errors":self.errors,"nearest_neighbor_cases":nn,
                "cases":self.cases,"note":"Oracle best uses targets for diagnostic upper bound within the original training template set, not deployable inference."}
        (self.out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
        print("FLOW_DATA_COMPLETE",json.dumps({"complete":report["complete"],"summary":summary,"errors":self.errors[:20]},allow_nan=False),flush=True)
        assert report["complete"]
        assert all(r["margin_alignment_max_mm"]<1e-4 for r in self.cases)
        assert all(t["cache_center_error_mm"]<1e-4 and t["cache_scale_error_mm"]<1e-4 and t["cache_margin_error_mm"]<1e-4 for t in self.targets.values())

if __name__=="__main__":
    FlowDataAudit().run()
