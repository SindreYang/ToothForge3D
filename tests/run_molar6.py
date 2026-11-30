"""第一磨牙专模研究：扫描条件驱动的保边界模板变形；不使用FDG解码。

病例、源索引、模型权重与网格均只保存于自托管主机。
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import traceback
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from sindre.lmdb import Reader
from sindre.utils3d.sindremesh import SindreMesh
from process import DentalCase
from process.process import normalize_record
from process.extract_simple import get_target_fdi
from src.utils import CrownFDG, FDGConfig, _validate_training_frame


FDIS = (16, 26, 36, 46)
SEED = 1024
TRAIN_PER_FDI = 50
VAL_PER_FDI = 5
PREP_SECONDS = 3600
TRAIN_SECONDS = 5400
STEPS = 12000
CONTINUATION_RUN = "46395115546-1"
REUSE_RUN = "46390218324-1"
ORIGINAL_RUN = "46387404988-1"
INITIAL_STEP = 0


def emit(**value):
    print("MOLAR6 " + json.dumps(value, ensure_ascii=False, allow_nan=False), flush=True)


def save_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def ring_indices(faces):
    """从唯一开放环按拓扑顺序获取顶点，拒绝分叉/多环。"""
    e = np.sort(np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])), axis=1)
    edges, count = np.unique(e, axis=0, return_counts=True)
    boundary = edges[count == 1]
    adj = {}
    for a, b in boundary:
        adj.setdefault(int(a), []).append(int(b))
        adj.setdefault(int(b), []).append(int(a))
    if not adj or any(len(v) != 2 for v in adj.values()):
        raise ValueError("invalid boundary")
    start = min(adj)
    loop = [start]
    prev, cur = start, adj[start][0]
    while cur != start:
        if cur in loop or len(loop) >= len(adj):
            raise ValueError("invalid loop traversal")
        loop.append(cur)
        nxt = adj[cur][0] if adj[cur][1] == prev else adj[cur][1]
        prev, cur = cur, nxt
    if len(loop) != len(adj):
        raise ValueError("multiple boundaries")
    return np.asarray(loop), edges


def arc_parameter(line):
    line=np.asarray(line,dtype=np.float64)
    lengths = np.linalg.norm(np.roll(line, -1, axis=0)-line, axis=1)
    if (lengths < 1e-8).any():
        raise ValueError("degenerate line")
    return np.r_[0., np.cumsum(lengths[:-1])] / lengths.sum()


def sample_line(line, u):
    t = np.r_[arc_parameter(line), 1.]
    closed = np.vstack((line, line[0]))
    return np.stack([np.interp(u % 1., t, closed[:, j]) for j in range(3)], axis=1)


def line_distance(points, line):
    a = line
    d = np.roll(line, -1, axis=0) - a
    result=[]
    for start in range(0,len(points),256):
        delta = points[start:start+256,None] - a[None]
        w = np.clip((delta*d[None]).sum(-1) / np.maximum((d*d).sum(-1), 1e-12), 0, 1)
        result.append(np.sqrt(((delta-w[..., None]*d[None])**2).sum(-1).min(1)))
    return np.concatenate(result)


def sample_surface(v, f, n, rng):
    tri = v[f]
    areas = np.linalg.norm(np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]), axis=1).astype(np.float64)
    if not np.isfinite(areas).all() or areas.sum() <= 0:
        raise ValueError("empty surface")
    ids = rng.choice(len(f), n, p=areas/areas.sum(dtype=np.float64))
    uv = rng.random((n, 2))
    uv[uv.sum(1) > 1] = 1-uv[uv.sum(1) > 1]
    bary = np.column_stack((1-uv.sum(1), uv)).astype(np.float32)
    return f[ids], bary


def source_selection(source, out, converter):
    """仅允许明确订单分组且源冠通过质量检查的原始病例。"""
    started = perf_counter()
    counts = Counter()
    rejected = Counter()
    seen_groups, seen_meshes = set(), set()
    records = []
    rng = np.random.default_rng(SEED)
    root = out / "cases"
    root.mkdir()
    with Reader(str(source)) as reader:
        emit(event="source_inventory", source_count=len(reader), requested_train=200, requested_val=20)
        for index in rng.permutation(len(reader)):
            if perf_counter()-started > PREP_SECONDS:
                break
            if all(counts[(f, "train")] >= TRAIN_PER_FDI and counts[(f, "val")] >= VAL_PER_FDI for f in FDIS):
                break
            raw = normalize_record(reader[int(index)])
            try:
                fdi = get_target_fdi(raw, int(index))
            except (ValueError, TypeError, KeyError):
                rejected["missing_fdi"] += 1
                continue
            if fdi not in FDIS:
                continue
            order = raw.get("order_name")
            if order is None or not str(order).strip():
                rejected["unknown_order"] += 1
                continue
            group = hashlib.sha256(str(order).strip().encode("utf-8")).hexdigest()
            # 先按订单划分，再按牙位限额选择，不使用验证冠生成模板。
            split = "val" if int(group[:8], 16) % 5 == 0 else "train"
            cap = VAL_PER_FDI if split == "val" else TRAIN_PER_FDI
            if counts[(fdi, split)] >= cap or group in seen_groups:
                continue
            try:
                design = raw["design_mesh"]
                digest = hashlib.sha256()
                for key, dtype in (("vertices", "<f4"), ("faces", "<i8")):
                    x = np.ascontiguousarray(design[key], dtype=dtype)
                    digest.update(np.asarray(x.shape, dtype="<i8").tobytes())
                    digest.update(x.tobytes())
                mesh_key = digest.hexdigest()
                if mesh_key in seen_meshes:
                    rejected["duplicate_mesh"] += 1
                    continue
                margin_explicit = raw.get("margin_line",design.get("margin_line")) is not None
                case = DentalCase(raw)
                sample = case.get_condition(num_points=2048, crop_mode="full", tooth_dropout=0.,
                                            rng=random.Random(SEED+int(index)), render_views=False,
                                            image_encoder=None)
                _validate_training_frame(str(sample["frame_source"]))
                margin = np.asarray(sample["margin_line"], dtype=np.float32)
                if margin.shape != (128, 3) or not np.isfinite(margin).all():
                    raise ValueError("invalid margin")
                arc_parameter(margin)
                v, f = converter.get_verified_open_crown(sample["target_vertices"], sample["target_faces"], margin)
                v, f = np.asarray(v, np.float32), np.asarray(f, np.int64)
                converter.get_mesh_quality(v, f)
                ring, _ = ring_indices(f)
                if max(line_distance(v[ring], margin).max(), line_distance(margin, v[ring]).max()) > .25:
                    raise ValueError("source margin error")
                # 所有条件和目标共同平移到真实输入颈缘中心；不使用目标冠姿态/尺寸。
                center = margin.mean(0)
                margin = margin-center
                v = v-center
                scan = np.asarray(sample["jaw_points"], dtype=np.float32).copy()
                if len(scan):
                    scan[:, :3] -= center
                    scan = scan[np.linalg.norm(scan[:, :3], axis=1) <= 20.]
                if not np.isfinite(scan).all():
                    raise ValueError("nonfinite scan")
                ids, bary = sample_surface(v, f, 4096, np.random.default_rng(SEED+int(index)))
                points = (v[ids]*bary[..., None]).sum(1)
                path = root / f"{split}_{fdi}_{counts[(fdi, split)]:03d}.npz"
                np.savez(path, vertices=v, faces=f, margin=margin, scan=scan, target_points=points,
                         center=center, world_to_local=sample["world_to_local_transform"])
                records.append({"path": str(path), "fdi": fdi, "split": split,
                                "source_index": int(index), "group": group, "mesh_digest": mesh_key,
                                "descriptor": np.r_[np.ptp(margin, axis=0), np.ptp(v, axis=0)].tolist(),
                                "vertex_count": len(v), "scan_count": len(scan),
                                "margin_explicit": margin_explicit})
                counts[(fdi, split)] += 1
                seen_groups.add(group)
                seen_meshes.add(mesh_key)
                save_json(out / "manifest.json", records)
                if len(records) % 10 == 0:
                    emit(event="selection_progress", train=sum(x["split"]=="train" for x in records),
                         val=sum(x["split"]=="val" for x in records), seconds=round(perf_counter()-started, 1))
            except (ValueError, RuntimeError, KeyError, TypeError, IndexError) as exc:
                if isinstance(exc, torch.cuda.OutOfMemoryError):
                    raise
                rejected[type(exc).__name__] += 1
    emit(event="selection_complete", counts={str(f): {s:counts[(f,s)] for s in ("train","val")} for f in FDIS},
         rejected=dict(rejected), seconds=round(perf_counter()-started,1),
         group_overlap=0, duplicate_mesh_overlap=0,
         requested_train=200, actual_train=sum(x["split"]=="train" for x in records),
         explicit_margin_cases=sum(x["margin_explicit"] for x in records),
         derived_margin_cases=sum(not x["margin_explicit"] for x in records))
    # 数据不足时允许短研究训练，但各牙位至少10训练/3独立监测例。
    if any(counts[(f, "train")] < 10 or counts[(f, "val")] < 3 for f in FDIS):
        raise ValueError("insufficient qualified distinct-order molars per FDI")
    return records


class Prior:
    """真实训练冠的固定拓扑；按输入颈缘建立仿射及调和边界适配。"""
    def __init__(self, v, f, margin):
        self.v, self.f, self.margin = v, f, margin
        self.ring, self.edges = ring_indices(f)
        raw_u = arc_parameter(v[self.ring])
        # FP64 弧长并给极短边保留最小参数间隔，避免映射至FP32后重合。
        self.u = .98*raw_u+.02*np.arange(len(raw_u),dtype=np.float64)/len(raw_u)
        self.interior = np.setdiff1d(np.arange(len(v)), self.ring)
        a, b = self.edges.T
        graph = coo_matrix((np.ones(2*len(a)), (np.r_[a,b], np.r_[b,a])), shape=(len(v),len(v))).tocsr()
        lap = diags(np.asarray(graph.sum(1)).ravel())-graph
        self.lu = splu(lap[self.interior][:, self.interior].tocsc())
        self.rhs = -lap[self.interior][:, self.ring]

    def adapt(self, line, scan):
        ratio = np.ptp(line, axis=0)[:2] / np.maximum(np.ptp(self.margin, axis=0)[:2], .1)
        # 高度只根据输入线尺度与模板推断，不读取真实冠高。
        ratio = np.clip(ratio, .60, 1.60)
        v = self.v * np.r_[ratio, np.sqrt(ratio.prod())]
        ring = v[self.ring]
        # 选择闭环方向与起始相位，不将不对应的顶点强行一一连接。
        best, best_error = None, float("inf")
        for sign in (1., -1.):
            for phase in np.arange(128)/128.:
                candidate = sample_line(line, sign*self.u+phase)
                error = np.mean(np.sum((candidate-ring)**2, axis=1))
                if error < best_error:
                    best, best_error = candidate, error
        delta = best-ring
        v[self.interior] += self.lu.solve(self.rhs @ delta)
        v[self.ring] = best
        # 验证最终实际保存的FP32颈缘；不能靠评估时删除重复顶点掩盖问题。
        arc_parameter(v[self.ring].astype(np.float32))
        taper = np.clip(cKDTree(v[self.ring]).query(v)[0]/2., 0., 1.).astype(np.float32)
        taper[self.ring] = 0.
        if len(scan):
            d, nearest = cKDTree(scan[:, :3]).query(v)
            relative = scan[nearest, :3]-v
            relative = np.clip(relative, -10., 10.)/10.
            local = np.column_stack((relative, np.minimum(d,10.)/10., np.ones(len(v))))
        else:
            local = np.zeros((len(v), 5), dtype=np.float32)
        if not np.isfinite(v).all():
            raise ValueError("invalid prior deformation")
        return v.astype(np.float32), taper, local.astype(np.float32)


class Molar6Model(nn.Module):
    """共享条件网络 + 独立FDI模板，边界位移为零。"""
    def __init__(self):
        super().__init__()
        self.margin_encoder = nn.Sequential(nn.Linear(3,64),nn.SiLU(),nn.Linear(64,64))
        self.scan_encoder = nn.Sequential(nn.Linear(6,64),nn.SiLU(),nn.Linear(64,64))
        self.fdi = nn.Embedding(4,16)
        self.head = nn.Sequential(nn.Linear(3+5+64+64+16+1,128),nn.SiLU(),
                                  nn.Linear(128,128),nn.SiLU(),nn.Linear(128,64),nn.SiLU(),nn.Linear(64,3))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, base, taper, local, margin, scan, fdi):
        v,r=self.forward_batch(base[None],taper[None],local[None],margin[None],
                               scan[None],torch.ones((1,len(scan)),device=scan.device,dtype=torch.bool),fdi.reshape(1))
        return v[0],r[0]

    def forward_batch(self,base,taper,local,margin,scan,mask,fdi):
        """同FDI共享模板拓扑，批量并行；空点云与padding均不参与池化。"""
        m=self.margin_encoder(margin/10.).amax(1)
        present=mask.any(1)
        if scan.shape[1]:
            features=self.scan_encoder(torch.cat((scan[...,:3]/10.,scan[...,3:]),dim=-1))
            sc=features.masked_fill(~mask[...,None],-torch.inf).amax(1)
            sc=torch.where(present[:,None],sc,torch.zeros_like(sc))
        else:
            sc=m.new_zeros((len(m),64))
        g=torch.cat((m,sc,self.fdi(fdi),present[:,None].to(m.dtype)),dim=-1)
        residual=torch.tanh(self.head(torch.cat((base/10.,local,g[:,None].expand(-1,base.shape[1],-1)),dim=-1)))*1.5*taper[...,None]
        return base+residual,residual


def make_priors(records,out):
    priors = {}
    for fdi in FDIS:
        pool = [r for r in records if r["split"]=="train" and r["fdi"]==fdi]
        desc = np.asarray([r["descriptor"] for r in pool])
        scale = np.maximum(desc.std(0),.1)
        medoid = np.linalg.norm((desc[:,None]-desc[None,:])/scale,axis=2).mean(1)
        # 优先同类中面数适中的真实冠，避免重复重网格。
        order = np.argsort(medoid)
        selected = next((pool[k] for k in order if pool[k]["vertex_count"]<=40000),pool[int(order[0])])
        with np.load(selected["path"],allow_pickle=False) as z:
            v,f,line = z["vertices"],z["faces"],z["margin"]
        prior = Prior(v,f,line)
        priors[fdi] = prior
        np.savez(out/f"prior_{fdi}.npz",vertices=v,faces=f,margin=line)
    return priors


def tensor(a, dtype=torch.float32):
    return torch.as_tensor(a,dtype=dtype,device="cuda")


def prepare_inputs(records,priors,out):
    root=out/"adapted"
    root.mkdir()
    started=perf_counter()
    for i,row in enumerate(records):
        with np.load(row["path"],allow_pickle=False) as z:
            line,scan,points=z["margin"],z["scan"],z["target_points"]
        base,taper,local=priors[row["fdi"]].adapt(line,scan)
        path=root/f"{i:03d}.npz"
        np.savez(path,base=base,taper=taper,local=local,margin=line,scan=scan,target_points=points)
        row["adapted"]=str(path)
        if i%20==0:
            emit(event="prior_adaptation",completed=i+1,total=len(records),seconds=round(perf_counter()-started,1))
    save_json(out/"manifest.json",records)


def condition_arrays(row):
    if "original_adapted" in row:
        with np.load(row["original_adapted"],allow_pickle=False) as z:
            data={k:z[k] for k in ("base","taper","target_points")}
        with np.load(row["adapted"],allow_pickle=False) as z:
            data.update({k:z[k] for k in z.files})
        return data
    with np.load(row["adapted"],allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def load_inputs(row):
    return {k:tensor(v) for k,v in condition_arrays(row).items()}


def predict(model,row,d):
    return model(d["base"],d["taper"],d["local"],d["margin"],d["scan"],
                 tensor(FDIS.index(row["fdi"]),torch.long))


def sampled_prediction(vertices, prior, rng, n=2048):
    ids,bary=sample_surface(prior.v,prior.f,n,rng)
    return (vertices[tensor(ids,torch.long)]*tensor(bary)[...,None]).sum(1)


def chamfer(a,b):
    distances=torch.cdist(a[None],b[None])[0].square()
    return .5*(distances.min(0).values.mean()+distances.min(1).values.mean())


@torch.no_grad()
def evaluate(model, rows, priors, out, label, strict=False):
    model.eval()
    scores=[]
    for i,row in enumerate(rows):
        d=load_inputs(row)
        prior=priors[row["fdi"]]
        vertices=d["base"] if label=="prior" else predict(model,row,d)[0]
        p=sampled_prediction(vertices,prior,np.random.default_rng(SEED+i),4096)
        cd=float(chamfer(p,d["target_points"]).sqrt())
        item={"fdi":row["fdi"],"mode":row.get("mode","full"),"chamfer_rms_mm":cd}
        if strict:
            v=vertices.cpu().numpy()
            line=d["margin"].cpu().numpy()
            item["margin_max_mm"]=float(max(line_distance(sample_line(line,np.arange(512)/512.),v[prior.ring]).max(),
                                                 line_distance(sample_line(v[prior.ring],np.arange(512)/512.),line).max()))
            try:
                CrownFDG.get_mesh_quality(v,prior.f)
                item["topology_pass"]=True
            except (ValueError,RuntimeError):
                item["topology_pass"]=False
            item["geometry_pass"]=bool(item["topology_pass"] and item["margin_max_mm"]<=.25)
            stem=out/f"{label}_{row['fdi']}_{i:02d}"
            SindreMesh([v,prior.f]).save(str(stem.with_suffix(".ply")))
            with np.load(row["path"],allow_pickle=False) as z:
                SindreMesh([z["vertices"],z["faces"]]).save(str(stem.with_name(stem.name+"_reference.ply")))
                np.save(stem.with_name(stem.name+"_margin.npy"),line)
                ref_v,ref_f=z["vertices"],z["faces"]
            # 双向最近真实三角表面距离；采样指标而非连续曲面证明。
            try:
                pred_mesh=SindreMesh([v,prior.f])
                ref_mesh=SindreMesh([ref_v,ref_f])
                _,d1=ref_mesh.get_closest_point(p.cpu().numpy(),method="meshlib",return_distance=True)
                _,d2=pred_mesh.get_closest_point(d["target_points"].cpu().numpy(),method="meshlib",return_distance=True)
                item["surface_p95_mm"]=float(max(np.quantile(d1,.95),np.quantile(d2,.95)))
                item["surface_sample_max_mm"]=float(max(np.max(d1),np.max(d2)))
            except (ValueError,RuntimeError,TypeError,AttributeError):
                item["surface_metric_unavailable"]=True
        scores.append(item)
    result={"event":"validation","label":label,"cases":len(scores),"mean_chamfer_rms_mm":float(np.mean([r["chamfer_rms_mm"] for r in scores])),
            "by_fdi":{str(f):float(np.mean([r["chamfer_rms_mm"] for r in scores if r["fdi"]==f])) for f in FDIS}}
    if any("mode" in row for row in rows):
        mode_stats={}
        for mode in sorted({r["mode"] for r in scores}):
            pool=[r for r in scores if r["mode"]==mode]
            entry={"cases":len(pool),"rms_mm":float(np.mean([r["chamfer_rms_mm"] for r in pool]))}
            if strict:
                entry.update(topology_pass=sum(r["topology_pass"] for r in pool),
                             geometry_pass=sum(r["geometry_pass"] for r in pool),
                             max_margin_mm=max(r["margin_max_mm"] for r in pool))
            mode_stats[mode]=entry
        result["by_mode"]=mode_stats
        result["mean_chamfer_rms_mm"]=float(np.mean([r["rms_mm"] for r in mode_stats.values()]))
    if strict:
        result.update(topology_pass=sum(r["topology_pass"] for r in scores),
                      geometry_pass=sum(r["geometry_pass"] for r in scores),
                      mean_margin_max_mm=float(np.mean([r["margin_max_mm"] for r in scores])),
                      max_margin_mm=max(r["margin_max_mm"] for r in scores),
                      surface_p95_mm=float(np.mean([r["surface_p95_mm"] for r in scores])) if all("surface_p95_mm" in r for r in scores) else None)
        save_json(out/f"{label}_validation.json",scores)
    emit(**result)
    return result["mean_chamfer_rms_mm"]


@torch.no_grad()
def infer(case_input, model_dir, *, device="cuda"):
    """输入明确的FDI、颈缘线与同颌扫描；无设计冠，返回世界坐标开放冠。

    必须通过严格单环/自交及双向颈缘检查；失败时拒绝输出。
    首轮仅研究接口，未完成临床或咬合/内冠装配验收。
    """
    from src.views import transform_points

    root=Path(model_dir)
    case=DentalCase(case_input,inference=True)
    if case.target_fdi not in FDIS:
        raise ValueError("only FDI 16/26/36/46 supported")
    sample=case.get_condition(num_points=2048,crop_mode="full",tooth_dropout=0.,
                              rng=random.Random(SEED),render_views=False,image_encoder=None)
    _validate_training_frame(str(sample["frame_source"]))
    line=np.asarray(sample["margin_line"],np.float32)
    if line.shape!=(128,3) or not np.isfinite(line).all():
        raise ValueError("valid input margin required")
    center=line.mean(0)
    line=line-center
    scan=np.asarray(sample["jaw_points"],np.float32).copy()
    if len(scan):
        scan[:,:3]-=center
        scan=scan[np.linalg.norm(scan[:,:3],axis=1)<=20.]
    with np.load(root/f"prior_{case.target_fdi}.npz",allow_pickle=False) as z:
        prior=Prior(z["vertices"],z["faces"],z["margin"])
    base,taper,local=prior.adapt(line,scan)
    model=Molar6Model().to(device)
    model.load_state_dict(torch.load(root/"best.pt",map_location=device,weights_only=True)["model"],strict=True)
    model.eval()
    values=[torch.as_tensor(x,device=device,dtype=torch.float32) for x in (base,taper,local,line,scan)]
    pred,_=model(*values,torch.tensor(FDIS.index(case.target_fdi),device=device))
    v=pred.cpu().numpy()
    CrownFDG.get_mesh_quality(v,prior.f)
    error=max(line_distance(sample_line(line,np.arange(512)/512.),v[prior.ring]).max(),
              line_distance(sample_line(v[prior.ring],np.arange(512)/512.),line).max())
    if error>.25:
        raise ValueError("margin maximum distance exceeds research gate")
    world=transform_points(v+center,np.linalg.inv(sample["world_to_local_transform"]))
    return {"vertices":world,"faces":prior.f,"fdi":case.target_fdi,"margin_max_mm":float(error),
            "research_only":True}


def reuse_prepared(out,converter):
    """复用首轮完整220例缓存；核验分组、路径和输入监督一致性，不重筛数据。"""
    previous=Path(os.environ["TF_PROJECT"])/"outputs/regression/runs"/REUSE_RUN
    # 只输出异常类型与研究脚本函数/行号，不公开本地原始日志或病例内容。
    old_log=previous/"molar6.log"
    if old_log.is_file():
        old=old_log.read_text(encoding="utf-8",errors="replace").splitlines()
        frames=[]
        for line in old:
            match=re.search(r'File "[^"]*run_molar6\.py", line (\d+), in ([\w<>]+)',line)
            if match:
                frames.append({"line":int(match[1]),"function":match[2]})
        errors=[m[1] for line in old if (m:=re.match(r"^(?:[\w.]+\.)?([A-Za-z_][\w]*(?:Error|Exception|Interrupt)):",line))]
        # 仅公开已知固定异常短语，不发布未知消息或路径。
        known=[name for name,phrase in (("probability_normalization","probabilities do not sum to 1"),
              ("degenerate_line","degenerate line"),("cuda_oom","CUDA out of memory"),
              ("numpy_json_type","is not JSON serializable")) if any(phrase in line for line in old)]
        emit(event="previous_failure_diagnostic",frames=frames[-8:],exception_type=errors[-1] if errors else None,known_signatures=known)
    root=previous/"molar6"
    original_root=previous.parent/ORIGINAL_RUN/"molar6"
    records=json.loads((root/"manifest.json").read_text(encoding="utf-8"))
    counts=Counter((r["fdi"],r["split"]) for r in records)
    if len(records)!=220 or len({r["group"] for r in records})!=220 or len({r["mesh_digest"] for r in records})!=220:
        raise ValueError("cached group/mesh count mismatch")
    if any(counts[(f,"train")]!=50 or counts[(f,"val")]!=5 for f in FDIS):
        raise ValueError("cached FDI counts mismatch")
    priors={}
    for fdi in FDIS:
        path=root/f"prior_{fdi}.npz"
        with np.load(path,allow_pickle=False) as z:
            v,f,line=z["vertices"],z["faces"],z["margin"]
        converter.get_mesh_quality(v,f)
        priors[fdi]=Prior(v,f,line)
        shutil.copy2(path,out/path.name)
    for row in records:
        path,adapted=Path(row["path"]),Path(row["adapted"])
        if not path.resolve().is_relative_to((original_root/"cases").resolve()) or not adapted.resolve().is_relative_to((root/"adapted").resolve()):
            raise ValueError("unexpected cached path")
        prior=priors[row["fdi"]]
        with np.load(path,allow_pickle=False) as z,np.load(adapted,allow_pickle=False) as a:
            for k in ("margin","scan","target_points"):
                if not np.array_equal(z[k],a[k]):
                    raise ValueError("cached condition mismatch")
            for k in a.files:
                if not np.isfinite(a[k]).all():
                    raise ValueError("nonfinite cached condition")
            if a["base"].shape!=prior.v.shape or a["taper"].shape!=(len(prior.v),) or a["local"].shape!=(len(prior.v),5):
                raise ValueError("cached template shape mismatch")
            if np.any(a["taper"][prior.ring]!=0):
                raise ValueError("cached boundary not fixed")
    emit(event="cached_data_verified",train=200,val=20,group_overlap=0,duplicate_mesh_overlap=0,
         priors=4,adapted=220,source_run=REUSE_RUN)
    # 续训严格使用上一轮已经通过边界验证的缓存，不重新适配。
    save_json(out/"manifest.json",records)
    minimum=float("inf")
    for row in records:
        with np.load(row["adapted"],allow_pickle=False) as a:
            ring=a["base"][priors[row["fdi"]].ring].astype(np.float64)
            lengths=np.linalg.norm(np.roll(ring,-1,axis=0)-ring,axis=1)
            minimum=min(minimum,float(lengths.min()))
            if lengths.min()<1e-8:
                raise ValueError("adapted boundary has zero-length edge")
    emit(event="boundary_resampling_verified",cases=len(records),minimum_edge_mm=minimum)
    return records,priors


def gpu_utilization():
    """可用时报告真实设备GPU利用率；不能用显存占用冒充GPU利用率。"""
    try:
        result=subprocess.run(["nvidia-smi","--query-gpu=utilization.gpu,memory.used,memory.total",
                               "--format=csv,noheader,nounits"],capture_output=True,text=True,timeout=3,check=True)
        values=[int(x.strip()) for x in result.stdout.splitlines()[0].split(",")]
        return {"device_gpu_util_percent":values[0],"device_used_mib":values[1],"device_total_mib":values[2]}
    except (OSError,ValueError,IndexError,subprocess.SubprocessError):
        return {"device_gpu_util_percent":None}


class BatchTrainer:
    """实测每个FDI批量吞吐，按当前显存动态选择，不盲目占满显存。"""
    def __init__(self,model,train,priors,budget):
        self.model,self.priors=model,priors
        self.rows={f:[r for r in train if r["fdi"]==f] for f in FDIS}
        self.cache={}
        self.batch_sizes={}
        self.edges={f:tensor(p.edges,torch.long) for f,p in priors.items()}
        # 全量小缓存优先放GPU；超过当前可用预算的1/4则保留CPU缓存按批上传。
        arrays={}
        common={}
        for f in FDIS:
            for r in self.rows[f]:
                if "original_adapted" in r:
                    key=r["original_adapted"]
                    if key not in common:
                        with np.load(key,allow_pickle=False) as z:
                            common[key]={k:z[k] for k in ("base","taper","target_points")}
                with np.load(r["adapted"],allow_pickle=False) as z:
                    arrays[r["adapted"]]={k:z[k] for k in z.files}
        cache_bytes=sum(a.nbytes for d in (*arrays.values(),*common.values()) for a in d.values())
        self.cache_device="cuda" if cache_bytes<budget*.35 else "cpu"
        common={key:{k:torch.as_tensor(a,device=self.cache_device) for k,a in d.items()} for key,d in common.items()}
        self.cache={}
        for f in FDIS:
            for row in self.rows[f]:
                self.cache[row["adapted"]]={**common.get(row.get("original_adapted"),{}),
                    **{k:torch.as_tensor(a,device=self.cache_device) for k,a in arrays[row["adapted"]].items()}}
        emit(event="training_cache",device=self.cache_device,mib=round(cache_bytes/2**20,1),cases=len(arrays))
        del arrays

    def batch(self,rows,rng):
        fdi=rows[0]["fdi"]
        data=[self.cache[r["adapted"]] for r in rows]
        d={k:torch.stack([a[k] for a in data]).to("cuda") for k in ("base","taper","local","margin","target_points")}
        n=max(1,max(len(a["scan"]) for a in data))
        scan=torch.zeros((len(data),n,6),device="cuda")
        mask=torch.zeros((len(data),n),dtype=torch.bool,device="cuda")
        for i,a in enumerate(data):
            scan[i,:len(a["scan"])]=a["scan"].to("cuda")
            mask[i,:len(a["scan"])]=True
        v,r=self.model.forward_batch(d["base"],d["taper"],d["local"],d["margin"],scan,mask,
                                      torch.full((len(data),),FDIS.index(fdi),dtype=torch.long,device="cuda"))
        # 同牙位共享固定模板表面抽样，跨病例向量化。
        prior=self.priors[fdi]
        ids,bary=sample_surface(prior.v,prior.f,2048,rng)
        points=(v[:,tensor(ids,torch.long)]*tensor(bary)[None,...,None]).sum(2)
        target=d["target_points"][:,tensor(rng.choice(d["target_points"].shape[1],2048,replace=False),torch.long)]
        distances=torch.cdist(points.float(),target.float()).square()
        surface=.5*(distances.min(1).values.mean()+distances.min(2).values.mean())
        edges=self.edges[fdi]
        smooth=(r[:,edges[:,0]]-r[:,edges[:,1]]).square().mean()
        return surface+.2*smooth+.02*r.square().mean()

    def tune(self):
        """真实前反向吞吐试测，不更新权重；OOM只在试测阶段回退。"""
        self.model.train()
        for fdi in FDIS:
            measurements=[]
            for count in (1,2,4,8,16,25):
                try:
                    self.model.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                    rng=np.random.default_rng(SEED)
                    # 一次预热及三次计时，保持优化器未更新。
                    loss=self.batch(self.rows[fdi][:count],rng)
                    loss.backward()
                    del loss
                    torch.cuda.synchronize()
                    start=perf_counter()
                    for _ in range(3):
                        self.model.zero_grad(set_to_none=True)
                        loss=self.batch(self.rows[fdi][:count],rng)
                        if not bool(torch.isfinite(loss)):
                            raise FloatingPointError("nonfinite batch calibration")
                        loss.backward()
                        del loss
                    torch.cuda.synchronize()
                    throughput=3*count/max(perf_counter()-start,1e-6)
                    measurements.append({"batch":count,"cases_per_second":round(throughput,3),
                         "peak_mib":round(torch.cuda.max_memory_allocated()/2**20,1)})
                except torch.cuda.OutOfMemoryError:
                    self.model.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    break
            if not measurements:
                raise RuntimeError("no feasible batch")
            # 在最高实测吞吐附近选择最小batch，避免只为填满显存而增加优化难度。
            best=max(x["cases_per_second"] for x in measurements)
            self.batch_sizes[fdi]=next(x["batch"] for x in measurements if x["cases_per_second"]>=best*.95)
            emit(event="batch_calibration",fdi=fdi,selected=self.batch_sizes[fdi],measurements=measurements)
        self.model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()

    def epoch(self,rng):
        batches=[]
        for fdi,rows in self.rows.items():
            n=self.batch_sizes[fdi]
            order=rng.permutation(len(rows))
            batches.extend([rows[int(i)] for i in order[k:k+n]] for k in range(0,len(rows),n))
        rng.shuffle(batches)
        return batches


AUG_MODES=("line_only","full","md_positive","md_negative","bl_positive","bl_negative",
    "radius_18","radius_12","radius_8","radius_4","missing_neighbor","sector_missing",
    "random_half","sparse_128","sparse_32","noise_dropout","preparation_only","line_sparse","line_noise")
MONITOR=("line_only","full","md_positive","md_negative","radius_8","sparse_32","noise_dropout","preparation_only","line_sparse","line_noise")


def resample_margin(line):
    line=np.asarray(line,np.float64)
    if line.ndim!=2 or line.shape[1]!=3 or len(line)<8 or not np.isfinite(line).all():
        raise ValueError("invalid ordered margin")
    if np.linalg.norm(line[0]-line[-1])<1e-6:
        line=line[:-1]
    line=line[np.r_[True,np.linalg.norm(np.diff(line,axis=0),axis=1)>1e-7]]
    if len(line)<8:
        raise ValueError("invalid margin")
    lengths=np.linalg.norm(np.roll(line,-1,axis=0)-line,axis=1)
    if lengths.max()>max(2.,5*float(np.median(lengths))):
        raise ValueError("large margin discontinuity")
    return sample_line(line,np.arange(128)/128.).astype(np.float32)


# 每个进程单独持有只读LMDB及本地模板分解，不跨进程传输大网格。
def init_augmentation_worker(prior_dir):
    global _AUG_PRIORS
    torch.set_num_threads(1)
    _AUG_PRIORS={}
    for fdi in FDIS:
        with np.load(Path(prior_dir)/f"prior_{fdi}.npz",allow_pickle=False) as z:
            _AUG_PRIORS[fdi]=Prior(z["vertices"],z["faces"],z["margin"])


def augment_one_case(task):
    """一个病例的全部增强在同一CPU进程内生成；路径与随机种子固定。"""
    from src.views import transform_points
    i,row,source,root=task
    priors=_AUG_PRIORS
    counts=Counter()
    rejected=Counter()
    result=[]
    with Reader(str(source)) as reader:
        with np.load(row["adapted"],allow_pickle=False) as z:
            original={k:z[k] for k in z.files}
        rng=np.random.default_rng(SEED+i*7919)
        scan=original["scan"]
        xyz=scan[:,:3]
        radius=np.linalg.norm(xyz,axis=1)
        prep=None
        try:
            case=DentalCase(normalize_record(reader[row["source_index"]]))
            ids=case.base_vertex_ids
            if len(ids):
                ids=np.sort(rng.choice(ids,min(1024,len(ids)),replace=False))
                with np.load(row["path"],allow_pickle=False) as z:
                    transform,center=z["world_to_local"],z["center"]
                normals=np.asarray(SindreMesh([case.vertices,case.faces]).vertex_normals,np.float32)[ids]
                prep=np.column_stack((transform_points(case.vertices[ids],transform)-center,
                     normals@transform[:3,:3].T)).astype(np.float32)
        except (ValueError,RuntimeError,TypeError,KeyError):
            rejected["preparation_error"]+=1
        seen=set()
        for mode in AUG_MODES:
            line=original["margin"].copy()
            if mode.startswith("line_"):
                points=np.empty((0,6),np.float32)
                if mode=="line_sparse": line=resample_margin(line[::4])
                if mode=="line_noise": line=resample_margin(line+rng.normal(0,.02,line.shape))
            elif mode=="preparation_only":
                if prep is None or not len(prep):
                    rejected["preparation_unavailable"]+=1
                    continue
                points=prep.copy()
            elif not len(scan):
                rejected["empty_source_scan"]+=1
                continue
            elif mode=="full": points=scan.copy()
            elif mode=="md_positive": points=scan[xyz[:,0]>=-1.]
            elif mode=="md_negative": points=scan[xyz[:,0]<=1.]
            elif mode=="bl_positive": points=scan[xyz[:,1]>=-1.]
            elif mode=="bl_negative": points=scan[xyz[:,1]<=1.]
            elif mode.startswith("radius_"): points=scan[radius<=float(mode.split("_")[1])]
            elif mode=="missing_neighbor":
                x=xyz[:,0]*rng.choice((-1.,1.))
                points=scan[~((x>2.)&(x<12.))]
            elif mode=="sector_missing":
                theta=rng.uniform(-np.pi,np.pi)
                points=scan[xyz[:,:2]@np.array([np.cos(theta),np.sin(theta)])<=2.]
            else:
                n={"random_half":len(scan)//2,"sparse_128":128,"sparse_32":32,
                   "noise_dropout":len(scan)//3}[mode]
                points=scan[np.sort(rng.choice(len(scan),max(1,min(n,len(scan))),replace=False))].copy()
                if mode=="noise_dropout":
                    points[:,:3]+=np.clip(rng.normal(0,.05,points[:,:3].shape),-.15,.15)
                    points[:,3:]+=rng.normal(0,.05,points[:,3:].shape)
                    points[:,3:]/=np.maximum(np.linalg.norm(points[:,3:],axis=1,keepdims=True),1e-8)
            if not len(points) and not mode.startswith("line_"):
                rejected["empty_crop"]+=1
                continue
            points=np.asarray(points,np.float32)
            ordered=points[np.lexsort(points.T[::-1])] if len(points) else points
            digest=hashlib.sha256(line.tobytes()+ordered.tobytes()).hexdigest()
            if digest in seen:
                rejected["duplicate_condition"]+=1
                continue
            seen.add(digest)
            prior=priors[row["fdi"]]
            payload={"scan":points,"margin":line}
            if mode in ("line_sparse","line_noise"):
                base,taper,local=prior.adapt(line,points)
                payload.update(base=base,taper=taper)
            else:
                base,taper=original["base"],original["taper"]
                if len(points):
                    distance,index=cKDTree(points[:,:3]).query(base)
                    local=np.column_stack((np.clip(points[index,:3]-base,-10.,10.)/10.,
                             np.minimum(distance,10.)/10.,np.ones(len(base)))).astype(np.float32)
                else:
                    local=np.zeros((len(base),5),np.float32)
            payload["local"]=local
            if not all(np.isfinite(x).all() for x in payload.values()) or np.any(taper[prior.ring]!=0):
                raise ValueError("invalid augmented condition")
            arc_parameter(base[prior.ring])
            path=root/f"{i:03d}_{mode}.npz"
            np.savez(path,**payload)
            result.append({**row,"mode":mode,"condition_digest":digest,"original_adapted":row["adapted"],"adapted":str(path),"scan_count":len(points)})
            counts[(row["split"],mode)]+=1
    return i,result,counts,rejected


def augmentation_worker_count():
    """根据CPU亲和性与可用内存选择进程数，避免影响同机其他任务。"""
    try:
        cpus=len(os.sched_getaffinity(0))
    except AttributeError:
        cpus=os.cpu_count() or 1
    available=4*2**30
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                available=int(line.split()[1])*1024
                break
    except (OSError,ValueError,IndexError):
        pass
    # WSL/cgroup环境若存在额外限制，也按限制计算余量。
    try:
        limit=Path("/sys/fs/cgroup/memory.max").read_text().strip()
        if limit!="max":
            available=min(available,max(0,int(limit)-int(Path("/sys/fs/cgroup/memory.current").read_text())))
    except (OSError,ValueError):
        pass
    memory_workers=max(1,int((available-max(2*2**30,available*.2))/(1536*2**20)))
    workers=max(1,min(12,cpus-2,memory_workers,220))
    return workers,cpus,available


def augment_conditions(records,priors,source,out):
    """并行构造退化输入；主进程汇总并保留固定顺序和组隔离门禁。"""
    from concurrent.futures import ProcessPoolExecutor, as_completed
    import multiprocessing as mp
    root=out/"conditions"
    root.mkdir()
    counts=Counter()
    rejected=Counter()
    result=[]
    start=perf_counter()
    workers,cpus,available=augmentation_worker_count()
    # spawn隔离父进程CUDA上下文；原生库线程限制避免进程×线程过量竞争。
    variables=("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","VTK_SMP_MAX_THREADS","TBB_NUM_THREADS","CUDA_VISIBLE_DEVICES")
    old={key:os.environ.get(key) for key in variables}
    for key in variables:
        os.environ[key]="" if key=="CUDA_VISIBLE_DEVICES" else "1"
    emit(event="augmentation_parallel_started",workers=workers,cpu_affinity=cpus,
         available_memory_mib=round(available/2**20,1),cases=len(records),device="cpu")
    completed={}
    try:
        with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context("spawn"),
                                 initializer=init_augmentation_worker,initargs=(str(out),)) as pool:
            futures=[pool.submit(augment_one_case,(i,row,str(source),root)) for i,row in enumerate(records)]
            for future in as_completed(futures):
                i,rows,c,r=future.result()
                completed[i]=rows
                counts.update(c)
                rejected.update(r)
                if len(completed)%20==0 or len(completed)==len(records):
                    emit(event="augmentation_progress",originals=len(completed),conditions=sum(map(len,completed.values())),
                         workers=workers,seconds=round(perf_counter()-start,2))
    finally:
        for key,value in old.items():
            if value is None:
                os.environ.pop(key,None)
            else:
                os.environ[key]=value
    for i in range(len(records)):
        result.extend(completed[i])
    train=[r for r in result if r["split"]=="train"]
    val=[r for r in result if r["split"]=="val"]
    a,b={r["group"] for r in train},{r["group"] for r in val}
    if len(a)!=200 or len(b)!=20 or a&b or len({(r["group"],r["condition_digest"]) for r in train})!=len(train):
        raise ValueError("augmentation group/dedup gate")
    save_json(out/"augmented_manifest.json",result)
    emit(event="augmentation_complete",train_conditions=len(train),val_conditions=len(val),
         original_train_groups=len(a),original_val_groups=len(b),group_overlap=0,
         modes={split:{m:counts[(split,m)] for m in AUG_MODES} for split in ("train","val")},
         rejected=dict(rejected),seconds=round(perf_counter()-start,2))
    if len(train)<2000 or counts[("train","line_only")]!=200 or counts[("val","line_only")]!=20:
        raise ValueError("at least 2000 unique conditions and all line-only cases required")
    return train,val


@torch.no_grad()
def infer_line(fdi,margin_line,model_dir,*,scan_points=None,local_frame=None,device="cuda"):
    """FDI+线即可调用，无需Mesh。无方向时假设输入为标准牙科坐标，不能保证任意世界朝向。"""
    from src.views import transform_points,get_world_to_local_transform
    if fdi not in FDIS: raise ValueError("unsupported FDI")
    world=resample_margin(margin_line)
    frame=np.eye(3,dtype=np.float32) if local_frame is None else np.asarray(local_frame,np.float32)
    transform=get_world_to_local_transform(world.mean(0),frame)
    line=transform_points(world,transform).astype(np.float32)
    scan=np.empty((0,6),np.float32) if scan_points is None else np.asarray(scan_points,np.float32).copy()
    if scan.ndim!=2 or scan.shape[1]!=6 or not np.isfinite(scan).all(): raise ValueError("invalid scan")
    if len(scan):
        scan[:,:3]=transform_points(scan[:,:3],transform)
        scan[:,3:]=scan[:,3:]@frame
    root=Path(model_dir)
    with np.load(root/f"prior_{fdi}.npz",allow_pickle=False) as z:
        prior=Prior(z["vertices"],z["faces"],z["margin"])
    base,taper,local=prior.adapt(line,scan)
    model=Molar6Model().to(device)
    model.load_state_dict(torch.load(root/"best.pt",map_location=device,weights_only=True)["model"],strict=True)
    model.eval()
    args=[torch.as_tensor(x,device=device,dtype=torch.float32) for x in (base,taper,local,line,scan)]
    pred,_=model(*args,torch.tensor(FDIS.index(fdi),device=device))
    v=pred.cpu().numpy()
    CrownFDG.get_mesh_quality(v,prior.f)
    error=float(max(line_distance(sample_line(line,np.arange(512)/512.),v[prior.ring]).max(),
                 line_distance(sample_line(v[prior.ring],np.arange(512)/512.),line).max()))
    if error>.25: raise ValueError("margin gate")
    return {"vertices":transform_points(v,np.linalg.inv(transform)),"faces":prior.f,"fdi":fdi,
            "margin_max_mm":error,"orientation_verified":False,"frame_supplied":local_frame is not None,
            "research_only":True}


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.set_float32_matmul_precision("high")
    source=Path("/mnt/c/Users/sindre/Downloads/网格生成_邻牙已分割_冠复原_5631.db")
    out=Path(os.environ["TF_RESULTS"])/"molar6"
    out.mkdir(parents=True,exist_ok=False)
    if not source.exists():
        raise FileNotFoundError("existing 5631-case source unavailable")
    free,total=torch.cuda.mem_get_info()
    budget=free-max(512*2**20,int(.05*total))
    if budget<2**30:
        raise RuntimeError("GPU free-memory gate")
    torch.cuda.set_per_process_memory_fraction(budget/total)
    emit(event="gpu",gpu=torch.cuda.get_device_name(0),budget_mib=round(budget/2**20,1))
    converter=CrownFDG(FDGConfig(resolution=128))
    records,priors=reuse_prepared(out,converter)
    train,all_val=augment_conditions(records,priors,source,out)
    val=[r for r in all_val if r["mode"] in MONITOR]
    model=Molar6Model().cuda()
    runs=Path(os.environ["TF_PROJECT"])/"outputs/regression/runs"
    previous=runs/CONTINUATION_RUN
    complete=[]
    previous_log=previous/"molar6.log"
    if previous_log.is_file():
        for line in previous_log.read_text(encoding="utf-8",errors="replace").splitlines():
            if line.startswith("MOLAR6 {"):
                event=json.loads(line[7:])
                if event.get("event")=="complete": complete.append(event)
    # 旧续训若未成功完成，显式回退前一轮已完成的最佳权重。
    prior_seconds=233.18+sum(float(x["seconds"]) for x in complete)
    if not complete and previous_log.is_file():
        prior_seconds+=5400. # 保守计入未确认续训的全部上限
    remaining=min(TRAIN_SECONDS,36000-prior_seconds-60.)
    if remaining<=0: raise RuntimeError("training budget exhausted")
    previous_root=(previous if complete else runs/REUSE_RUN)/"molar6"
    historical_best=torch.load(previous_root/"best.pt",map_location="cpu",weights_only=True)
    if tuple(historical_best["fdi"])!=FDIS: raise ValueError("wrong prior checkpoint")
    model.load_state_dict(historical_best["model"],strict=True)
    emit(event="resume_verified",source_step=historical_best["step"],source_run=CONTINUATION_RUN if complete else REUSE_RUN,
         optimizer_restored=False,prior_seconds=prior_seconds)
    baseline=evaluate(model,val,priors,out,"initial_robust")
    resumed=baseline
    torch.save({"model":model.state_dict(),"step":0,"fdi":FDIS,"val_chamfer_rms_mm":baseline,
                "source_step":historical_best["step"]},out/"best.pt")
    trainer=BatchTrainer(model,train,priors,budget)
    trainer.tune()
    emit(event="training_started",initial_step=INITIAL_STEP,steps=STEPS,additional_steps=STEPS-INITIAL_STEP,seconds_limit=remaining,
         train_conditions=len(train),val_conditions=len(all_val),monitor_conditions=len(val),
         batch_sizes={str(k):v for k,v in trainer.batch_sizes.items()},**gpu_utilization())
    optim=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
    rng=np.random.default_rng(SEED+INITIAL_STEP)
    started=perf_counter()
    best=baseline
    best_step=0
    losses=[]
    pending=[]
    seen=0
    torch.cuda.reset_peak_memory_stats()
    for step in range(INITIAL_STEP+1,STEPS+1):
        if not pending:
            pending=trainer.epoch(rng)
        rows=pending.pop()
        model.train()
        optim.zero_grad(set_to_none=True)
        loss=trainer.batch(rows,rng)
        seen+=len(rows)
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optim.step()
        losses.append(float(loss.detach()))
        if step==INITIAL_STEP+1 or step%100==0:
            elapsed=perf_counter()-started
            emit(event="training",step=step,loss=float(np.mean(losses)),seconds=round(elapsed,2),
                 cases_seen=seen,cases_per_second=round(seen/max(elapsed,1e-6),2),
                 peak_allocated_mib=round(torch.cuda.max_memory_allocated()/2**20,1),
                 **gpu_utilization())
            losses.clear()
        timed_out=perf_counter()-started>=remaining
        if step==INITIAL_STEP+1 or step%2000==0 or timed_out or step==STEPS:
            score=evaluate(model,val,priors,out,f"step_{step}")
            checkpoint={"model":model.state_dict(),"step":step,"fdi":FDIS,"method":"template_deformation_v1",
                        "val_chamfer_rms_mm":score,"optimizer":optim.state_dict()}
            torch.save(checkpoint,out/"last.pt")
            if score<best:
                best,best_step=score,step
                torch.save(checkpoint,out/"best.pt")
        if timed_out:
            break
    model.load_state_dict(torch.load(out/"best.pt",map_location="cuda",weights_only=True)["model"],strict=True)
    training_seconds=perf_counter()-started
    evaluate(model,val,priors,out,"best",strict=True)
    # 真正无Mesh的仅线入口验收；不借用目标冠或邻牙。
    infer_ok=Counter()
    for row in val:
        if row["mode"]!="line_only": continue
        with np.load(row["adapted"],allow_pickle=False) as z:
            line=z["margin"]
        try:
            prediction=infer_line(row["fdi"],line,out)
            SindreMesh([prediction["vertices"],prediction["faces"]]).save(str(out/f"line_only_{row['fdi']}_{infer_ok[row['fdi']]:02d}.ply"))
            infer_ok[row["fdi"]]+=1
        except (ValueError,RuntimeError,TypeError,KeyError):
            pass
    emit(event="line_only_inference",passed=sum(infer_ok.values()),tested=20,
         by_fdi={str(f):infer_ok[f] for f in FDIS},orientation="canonical_frame_only")
    emit(event="complete",train_cases=200,val_cases=20,train_conditions=len(train),val_conditions=len(all_val),steps=step,best_step=best_step,
         cases_seen=seen,initial_step=INITIAL_STEP,additional_steps=step-INITIAL_STEP,
         batch_sizes={str(k):v for k,v in trainer.batch_sizes.items()},
         resumed_chamfer_rms_mm=resumed,prior_chamfer_rms_mm=baseline,best_chamfer_rms_mm=best,seconds=round(training_seconds,2),
         cumulative_training_seconds=round(prior_seconds+training_seconds,2),
         research_only=True,output=str(out))


if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        # 可供远程定位的最小错误信息；完整 traceback 仅在主机。
        frames=[{"file":Path(x.filename).name,"line":x.lineno,"function":x.name}
                for x in traceback.extract_tb(exc.__traceback__) if Path(x.filename).name=="run_molar6.py"]
        emit(event="failed",exception_type=type(exc).__name__,frames=frames)
        raise
