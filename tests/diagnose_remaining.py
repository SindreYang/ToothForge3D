"""只诊断最近一次真实回归失败病例；不生成训练数据、不公开病例网格。"""
from __future__ import annotations

import json
import os
from pathlib import Path
from collections import Counter
from itertools import combinations
import traceback

import numpy as np
from sindre.lmdb import Reader
from sindre.utils3d.sindremesh import SindreMesh
from sindre.utils3d.core.dental.arch.alignment import DentalArchAlignment, DentalArchFrame
from process import DentalCase
from src.utils import CrownFDG
from src.views import CrownViews


class RemainingCaseDiagnostic:
    """检查原始数据坐标、标签与局部曲面，保留详细结果供本机阅图。"""

    def __init__(self, source: Path, previous: Path, output: Path):
        self.source, self.previous, self.output = source, previous, output
        self.converter = CrownFDG()

    def inspect_frame(self, raw, case):
        """不改变训练规则，测试多个独立几何候选并报告歧义。"""
        line = np.asarray(case.margin_line, dtype=float)
        center = line.mean(axis=0)
        points = case.scene_vertices.astype(float)
        labels = case.scene_fdi_labels
        target = case.target_fdi
        upper = target // 10 in (1, 2)
        reflect = np.diag([1., -1. if upper else 1.])
        nominal = np.asarray(DentalArchAlignment.fdi_xy(target)[1:])
        report = {
            "same_jaw_vertex_count": len(points),
            "has_preparation": bool(len(case.base_vertex_ids)),
            "labels_known": bool(case.labels_known),
            "raw_labels": {str(int(k)): int(n) for k,n in zip(*np.unique(
                np.asarray(case.current_mesh.get("vertex_labels", []), dtype=np.int64), return_counts=True))},
            "resolved_labels": {str(int(k)): int(n) for k,n in zip(*np.unique(labels, return_counts=True))},
            "margin_extent_mm": np.ptp(line, axis=0).tolist(),
            "scan_extent_mm": np.ptp(points, axis=0).tolist(),
            "scan_distance_to_margin_center_mm": np.quantile(np.linalg.norm(points-center,axis=1), [0,.1,.5,.9,1]).tolist(),
        }
        if case.opposite_vertices is not None:
            report["opposite_distance_to_margin_center_mm"] = np.quantile(
                np.linalg.norm(case.opposite_vertices-center,axis=1),[0,.1,.5,.9,1]).tolist()
        anchors = []
        for fdi in case.valid_fdi:
            if fdi == target:
                continue
            tooth = points[labels==fdi]
            if len(tooth)<20:
                continue
            delta = tooth.mean(axis=0)-center
            expected = (np.asarray(DentalArchAlignment.fdi_xy(fdi)[1:])-nominal) @ reflect
            observed = float(np.linalg.norm(delta[:2]))
            length = float(np.linalg.norm(expected))
            ratio = observed/max(length,1e-8)
            accepted = 4<=observed<=32 and 4<=length<=30 and .55<=ratio<=1.8 and abs(delta[2])<=max(8.,observed)
            anchors.append({"fdi":int(fdi),"observed_mm":observed,"nominal_mm":length,
                            "ratio":ratio,"height_mm":float(delta[2]),"passes_current_filter":bool(accepted),
                            "delta":delta[:2].tolist(),"expected":expected.tolist()})
        report["anchors"] = anchors
        report["anchor_count"] = len(anchors)
        report["accepted_anchor_count"] = sum(a["passes_current_filter"] for a in anchors)
        # 试验局部真实牙位对应的方向，不用于训练，仅统计可能的合理候选。
        pairs = []
        for a,b in combinations(anchors,2):
            obs=np.asarray([[0.,0.],a["delta"],b["delta"]])
            exp=np.asarray([[0.,0.],a["expected"],b["expected"]])
            if min(np.linalg.norm(obs[1:],axis=1))<3. or min(np.linalg.norm(exp[1:],axis=1))<3.:
                continue
            try:
                q,scale,rms=DentalArchAlignment.template_fit(obs,exp)
                max_error=float(np.linalg.norm(obs@q*scale-exp,axis=1).max())
                if .65<=scale<=1.5 and rms<=3 and max_error<=3.5:
                    pairs.append({"fdi":[a["fdi"],b["fdi"]],"scale":float(scale),
                                  "rms":float(rms),"max_error":max_error,
                                  "rotation_deg":float(np.degrees(np.arctan2(q[1,0],q[0,0])))})
            except ValueError:
                continue
        report["pair_candidates"]=pairs
        pair_angles=np.deg2rad([p["rotation_deg"] for p in pairs])
        report["pair_direction_consistent"]=bool(len(pairs)>=2 and
            np.min(np.cos(pair_angles[:,None]-pair_angles[None,:]))>=np.cos(np.deg2rad(20.)))
        # 原始冠向仍为 +Z；这里只探索稳健网格尺度与真正牙冠点子集。
        subsets={"scene":points}
        known=points[np.isin(labels,case.valid_fdi)&(labels!=target)]
        if len(known)>=20:
            subsets["labeled_teeth"]=known
        fits=[]
        for name,subset in subsets.items():
            for grid in (.5,1.,1.5,2.):
                try:
                    r=DentalArchFrame(subset,line,grid_mm=grid).get_frame()
                    fits.append({"subset":name,"grid_mm":grid,"confidence":float(r["confidence"]),
                                 "fit_error_mm":float(r["fit_error_mm"]),
                                 "target_distance_mm":float(r["target_distance_mm"]),
                                 "buccal":r["frame"][:,1].tolist()})
                except ValueError:
                    continue
        report["curve_candidates"]=fits
        directions=np.asarray([f["buccal"] for f in fits])
        report["curve_direction_consistent"]=bool(len(fits)>=2 and
             np.min(directions@directions.T)>=np.cos(np.deg2rad(20.)))
        if len(anchors)<2:
            category="fewer_than_two_labeled_neighbors"
        elif report["accepted_anchor_count"]<2:
            category="anchor_distance_or_height_rejected"
        else:
            category="anchor_fit_rejected"
        report["category"]=category
        return report

    def inspect_crown(self,case,index):
        """只记录真实源冠自交范围与修复失败，不输出新训练标签。"""
        raw_v, raw_f = case.design_vertices, case.design_faces
        v,f=self.converter.get_clean_source_crown(raw_v,raw_f)
        mesh=SindreMesh([v,f])
        pairs=np.asarray(mesh.get_self_intersections(method="meshlib"),dtype=np.int64).reshape(-1,2)
        info={"category":"source_self_intersection","intersection_pairs":len(pairs),"faces":len(f)}
        if len(pairs):
            ids=np.unique(pairs.reshape(-1))
            ids=ids[(ids>=0)&(ids<len(f))]
            if len(ids):
                bad=v[f[ids]]
                info["affected_faces"]=len(ids)
                info["affected_area_mm2"]=float(.5*np.linalg.norm(
                    np.cross(bad[:,1]-bad[:,0],bad[:,2]-bad[:,0]),axis=1).sum())
                line=np.asarray(case.margin_line)
                distances=np.linalg.norm(bad.reshape(-1,3)[:,None,:]-line[None,:,:],axis=2)
                info["intersection_to_margin_min_mm"]=float(distances.min())
                mesh.save(str(self.output/f"case_{index:03d}_source.ply"))
                SindreMesh([v,f[ids]]).save(str(self.output/f"case_{index:03d}_intersection.ply"))
        try:
            self.converter.get_verified_open_crown(v,f,case.margin_line)
            info["existing_repair_passed"]=True
        except ValueError:
            info["existing_repair_passed"]=False
        return info

    def run(self):
        prior=json.loads((self.previous/"summary.json").read_text(encoding="utf-8"))
        failed=[item for item in prior["case_results"] if not item["passed"]]
        results=[]
        with Reader(str(self.source)) as reader:
            for item in failed:
                index=int(item["case_index"])
                result={"case_index":index,"stage":item["stage"]}
                try:
                    raw=dict(reader[index])
                    for key in ("local_frame","view_features","view_mask","view_scale_mm","frame_source"):
                        raw.pop(key,None)
                    # 仅诊断使用显式单位轴绕过坐标门禁；绝不写入训练库。
                    raw["local_frame"]=np.eye(3,dtype=np.float32)
                    case=DentalCase(raw)
                    if case.margin_line is None:
                        raise ValueError("missing margin")
                    result.update(self.inspect_frame(raw,case) if item["stage"]=="case_frame"
                                  else self.inspect_crown(case,index))
                except Exception as exc:
                    traceback.print_exc()
                    result.update(category="diagnostic_error",error_type=type(exc).__name__)
                results.append(result)
        self.output.mkdir(parents=True,exist_ok=True)
        (self.output/"diagnostic_details.json").write_text(json.dumps(results,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
        frames=[r for r in results if r["stage"]=="case_frame"]
        public={"failed_cases_checked":len(results),"categories":dict(Counter(r["category"] for r in results)),
                "consistent_curve_candidates":sum(r.get("curve_direction_consistent",False) for r in frames),
                "consistent_pair_candidates":sum(r.get("pair_direction_consistent",False) for r in frames),
                "any_curve_candidates":sum(bool(r.get("curve_candidates")) for r in frames),
                "any_pair_candidates":sum(bool(r.get("pair_candidates")) for r in frames),
                "self_intersection_summary":[{k:r[k] for k in ("intersection_pairs","affected_faces","affected_area_mm2",
                    "intersection_to_margin_min_mm","existing_repair_passed") if k in r}
                    for r in results if r["category"]=="source_self_intersection"],
                "no_training_data_regenerated":True}
        (self.output/"diagnostic_aggregate.json").write_text(json.dumps(public,indent=2,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    root=Path(os.environ["TF_PROJECT"])/"outputs"/"regression"
    RemainingCaseDiagnostic(Path(os.environ["TF_DB"]),root/"runs"/"46137612998-1",
                            Path(os.environ["TF_RESULTS"])).run()
