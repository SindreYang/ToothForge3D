"""复用固定第一磨牙专项病例及增强条件，预生成 WideFDG 监督。"""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json
import random
import numpy as np
import torch

FDIS = (16,26,36,46)
AUG_RUN = "46397310169-2"
ORIGINAL_RUN = "46387404988-1"
SOURCE = "/mnt/c/Users/sindre/Downloads/网格生成_邻牙已分割_冠复原_5631.db"


def save_atomic(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj,tmp)
    tmp.replace(path)


def repair_source_crown(exp, v, f, line):
    """仅修复失败病例的局部自交，严格保留开放边界和曲面形态。"""
    from sindre.utils3d.sindremesh import SindreMesh
    from scipy.spatial import cKDTree
    try:
        exp.converter.get_mesh_quality(v,f)
        return v,f,None
    except ValueError as exc:
        if "自相交" not in str(exc):
            raise
    def boundary(vv,ff):
        edges,counts=np.unique(np.sort(np.concatenate((ff[:,[0,1]],ff[:,[1,2]],ff[:,[2,0]])),axis=1),axis=0,return_counts=True)
        return vv[np.unique(edges[counts==1])]
    original=SindreMesh([v.copy(),f.copy()])
    ring=boundary(v,f)
    def verify(vv,ff):
        vv=np.asarray(vv,np.float32)
        ff=np.asarray(ff,np.int64)
        exp.converter.get_mesh_quality(vv,ff)
        new_ring=boundary(vv,ff)
        if len(new_ring)!=len(ring) or max(cKDTree(ring).query(new_ring)[0].max(),cKDTree(new_ring).query(ring)[0].max())>1e-5:
            raise ValueError("repair changed original margin boundary")
        candidate=SindreMesh([vv,ff])
        distances=[]
        for mesh,points in ((original,vv),(candidate,v)):
            _,d=mesh.get_closest_point(points,method="meshlib",return_distance=True)
            distances.append(np.asarray(d))
        maximum=float(max(d.max() for d in distances))
        p95=float(max(np.quantile(d,.95) for d in distances))
        if not np.isfinite(maximum) or maximum>.10 or p95>.02:
            raise ValueError("repair exceeded surface deviation gate")
        return vv,ff,{"max_mm":maximum,"p95_mm":p95}
    for method in ("basic","auto","meshlab","aggressive"):
        try:
            mesh=SindreMesh([v.copy(),f.copy()]).fix_mesh(method=method)
            vv,ff,metrics=verify(mesh.vertices,mesh.faces)
            return vv,ff,{"method":method,**metrics}
        except (ValueError,RuntimeError,ImportError,TypeError):
            continue
    # MeshLib 原生自交修复：局部松弛、局部切除重填，最终仍执行原几何门禁。
    from meshlib import mrmeshpy as mr, mrmeshnumpy as mn
    api = getattr(mr, "SelfIntersections", None)
    if api is not None and hasattr(api, "fix"):
        for method in ("Relax","CutAndFill"):
            for edge in (.05,.10,.20):
                try:
                    native=mn.meshFromFacesVerts(f.astype(np.int32),v.astype(np.float32))
                    settings=api.Settings()
                    settings.method=getattr(api.Settings.Method,method)
                    if hasattr(settings,"subdivideEdgeLen"):
                        settings.subdivideEdgeLen=edge
                    if hasattr(settings,"relaxIterations"):
                        settings.relaxIterations=20
                    if hasattr(settings,"maxExpand"):
                        settings.maxExpand=3
                    api.fix(native,settings)
                    native.pack()
                    vv,ff,metrics=verify(mn.getNumpyVerts(native),mn.getNumpyFaces(native.topology))
                    return vv,ff,{"method":"meshlib_"+method,"edge_mm":edge,**metrics}
                except (ValueError,RuntimeError,TypeError,AttributeError,ImportError):
                    continue
    # 局部平滑仅作用于自交三角形内部顶点，边界完全固定。
    normalized=(v-v.mean(0))/float(np.ptp(v,axis=0).max())
    pairs=np.asarray(SindreMesh([normalized.astype(np.float32),f.astype(np.int32)]).get_self_intersections(method="meshlib"))
    if pairs.size and np.issubdtype(pairs.dtype,np.integer) and pairs.min()>=0 and pairs.max()<len(f):
        affected=np.unique(f[pairs.reshape(-1)])
        fixed=cKDTree(ring).query(v)[0]<1e-6
        affected=affected[~fixed[affected]]
        adj=original.get_vertex_adj_list
        vv=v.copy()
        for iteration in range(1,21):
            new=vv.copy()
            for i in affected:
                if adj[i]:
                    delta=.2*(vv[adj[i]].mean(0)-vv[i])
                    displacement=vv[i]+delta-v[i]
                    new[i]=v[i]+displacement*min(1.,.10/max(float(np.linalg.norm(displacement)),1e-12))
            vv=new
            try:
                rv,rf,metrics=verify(vv,f)
                return rv,rf,{"method":"local_smoothing","iterations":iteration,**metrics}
            except ValueError:
                continue
    raise ValueError("bounded source self-intersection repair failed; original preserved")


def prepare_molar6(exp):
    from sindre.lmdb import Reader
    from sindre.ai.vision2d.dinov3_utils import DINOv3Encoder
    from process import DentalCase
    from process.process import normalize_record

    runs = exp.project/"outputs/regression/runs"
    root = runs/AUG_RUN/"molar6"
    original_root = runs/ORIGINAL_RUN/"molar6/cases"
    manifest_path = root/"augmented_manifest.json"
    records = json.loads(manifest_path.read_text(encoding="utf-8"))
    groups = defaultdict(list)
    for row in records:
        groups[row["group"]].append(row)
    counts = Counter((rs[0]["split"],rs[0]["fdi"]) for rs in groups.values())
    if len(records)!=4005 or len(groups)!=220 or any(counts[("train",f)]!=50 or counts[("val",f)]!=5 for f in FDIS):
        raise ValueError("fixed molar source inventory mismatch")
    if Counter(r["split"] for r in records)!=Counter(train=3640,val=365):
        raise ValueError("fixed augmentation counts mismatch")
    if len({(r["group"],r["condition_digest"]) for r in records})!=len(records):
        raise ValueError("duplicate augmented conditions")
    if len({rs[0]["mesh_digest"] for rs in groups.values()})!=220:
        raise ValueError("duplicate source mesh")
    for rs in groups.values():
        a=rs[0]
        if any(any(r[k]!=a[k] for k in ("split","fdi","source_index","path","mesh_digest")) for r in rs):
            raise ValueError("source group inconsistency")
        if sum(r["mode"]=="line_only" for r in rs)!=1:
            raise ValueError("missing unique line-only condition")
        for r in rs:
            if not Path(r["path"]).resolve().is_relative_to(original_root.resolve()):
                raise ValueError("original case path mismatch")
            if not Path(r["adapted"]).resolve().is_relative_to((root/"conditions").resolve()):
                raise ValueError("augmentation path mismatch")

    # 每个病例先转换其真实目标冠；同颈缘共享 FDG，噪声颈缘按实际输入框重新编码。
    cache_root=exp.project/"outputs/training/molar6_wide_fdg_cache_v2"
    cache_root.mkdir(parents=True,exist_ok=True)
    manifest_hash=hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    cases,bank,held=[],[],[]
    counters=Counter()
    blocked=[]
    source_path=Path(SOURCE)
    with Reader(str(source_path)) as reader, DINOv3Encoder() as encoder:
        for gi,(group,rows) in enumerate(sorted(groups.items())):
            first=rows[0]
            case_dir=cache_root/f"{manifest_hash[:16]}_{gi:03d}"
            case_dir.mkdir(exist_ok=True)
            complete=case_dir/"complete.pt"
            if complete.exists():
                payload=torch.load(complete,map_location="cpu",weights_only=True)
                base=payload["base"]
                entries=payload["entries"]
                if len(entries)!=len(rows) or any(not Path(e["file"]).is_file() for e in entries):
                    raise ValueError("incomplete prepared case cache")
            else:
                raw=normalize_record(reader[int(first["source_index"])])
                order=hashlib.sha256(str(raw.get("order_name","")).strip().encode()).hexdigest()
                digest=hashlib.sha256()
                for k,dtype in (("vertices","<f4"),("faces","<i8")):
                    x=np.ascontiguousarray(raw["design_mesh"][k],dtype=dtype)
                    digest.update(np.asarray(x.shape,dtype="<i8").tobytes())
                    digest.update(x.tobytes())
                if order!=group or digest.hexdigest()!=first["mesh_digest"]:
                    raise ValueError("source LMDB content changed")
                dental=DentalCase(raw)
                if dental.target_fdi!=first["fdi"]:
                    raise ValueError("source FDI mismatch")
                with np.load(first["path"],allow_pickle=False) as original:
                    v=np.asarray(original["vertices"],np.float32)
                    f=np.asarray(original["faces"],np.int64)
                    line=np.asarray(original["margin"],np.float32)
                    center=original["center"].copy()
                    transform=original["world_to_local"].copy()
                try:
                    v,f,repair=repair_source_crown(exp,v,f,line)
                except (ValueError,RuntimeError) as exc:
                    blocked.append({"case_slot":gi,"fdi":int(first["fdi"]),"split":first["split"],"error_type":type(exc).__name__})
                    exp.emit({"event":"molar6_source_repair_blocked",**blocked[-1]})
                    continue
                if repair is not None:
                    exp.emit({"event":"molar6_source_repaired","fdi":int(first["fdi"]),**repair})
                    np.savez(case_dir/"repaired_source.npz",vertices=v,faces=f)
                full=dental.get_condition(num_points=4096,crop_mode="full",tooth_dropout=0.,
                    rng=random.Random(1024+gi),image_encoder=encoder,image_size=256)
                if not np.allclose(full["world_to_local_transform"],transform,atol=1e-5,rtol=0) or not np.allclose(full["margin_line"]-center,line,atol=1e-4,rtol=0):
                    raise ValueError("original frame changed")
                views=torch.as_tensor(full["view_features"],dtype=torch.float32)
                if views.ndim!=3 or views.shape[0]!=3 or not torch.isfinite(views).all():
                    raise ValueError("invalid full scan view features")
                zero_views=torch.zeros_like(views)
                save_atomic(views,case_dir/"full_views.pt")
                size=torch.tensor([np.ptp(v[:,0]),np.ptp(v[:,1]),v[:,2].max()-line[:,2].mean()],dtype=torch.float32)
                if not torch.isfinite(size).all() or not (size>0).all():
                    raise ValueError("invalid source crown size")
                targets={}
                entries=[]
                base=None
                for j,row in enumerate(rows):
                    with np.load(row["adapted"],allow_pickle=False) as a:
                        margin=np.asarray(a["margin"],np.float32)
                        scan=np.asarray(a["scan"],np.float32)
                    if margin.shape!=(128,3) or scan.ndim!=2 or scan.shape[1]!=6 or not np.isfinite(margin).all() or not np.isfinite(scan).all():
                        raise ValueError("invalid cached condition")
                    ordered=scan[np.lexsort(scan.T[::-1])] if len(scan) else scan
                    if hashlib.sha256(margin.tobytes()+ordered.tobytes()).hexdigest()!=row["condition_digest"]:
                        raise ValueError("cached condition digest mismatch")
                    key=hashlib.sha256(margin.tobytes()).hexdigest()
                    target_path=case_dir/("target_"+key+".pt")
                    if key not in targets:
                        if target_path.exists() and repair is None:
                            target=torch.load(target_path,map_location="cpu",weights_only=True)
                        else:
                            fdg=exp.converter.get_fdg(v,f,margin,cut_closed=False)
                            coords=torch.as_tensor(fdg["coords"],dtype=torch.long)
                            c=exp.mc.coarse_resolution
                            parents=coords//(exp.mc.resolution//c)
                            coarse=torch.zeros((c,c,c),dtype=torch.float32)
                            coarse[parents[:,0],parents[:,1],parents[:,2]]=1
                            target={"margin_line":torch.from_numpy(margin.copy()),
                                "fdg_coords":coords,"fdg_offsets":torch.as_tensor(fdg["dual_offsets"],dtype=torch.float32),
                                "fdg_intersected":torch.as_tensor(fdg["intersected"],dtype=torch.float32),
                                "fdg_center_mm":torch.as_tensor(fdg["center_mm"],dtype=torch.float32),
                                "fdg_scale_mm":torch.tensor(fdg["scale_mm"],dtype=torch.float32),"coarse_target":coarse}
                            # 几何梯度使用真实 FDG 连通面，预计算后 CPU 缓存。
                            stub={"sample":{**target,"jaw":torch.tensor(dental.jaw),"target_position":torch.tensor(dental.target_position),
                                "size":size,"size_known":torch.tensor(False),"jaw_points":torch.zeros((4096,6)),
                                "jaw_labels":torch.zeros(4096,dtype=torch.long),"jaw_present":torch.tensor(False),
                                "view_features":zero_views,"view_mask":torch.zeros(3,dtype=torch.bool),
                                "view_scale_mm":torch.zeros(3)},"vertices":v,"faces":f}
                            exp.prepare_case(stub)
                            target["geometry"]=stub["geometry"]
                            save_atomic(target,target_path)
                        targets[key]=target_path
                    # 原增强点云保持不变（只重复采样到 4096）；未知牙位用 17。
                    rng=np.random.default_rng(1024+gi*7919+j)
                    if len(scan):
                        ids=rng.choice(len(scan),4096,replace=len(scan)<4096)
                        points=torch.from_numpy(scan[ids].copy())
                        labels=torch.full((4096,),17,dtype=torch.long)
                    else:
                        points=torch.zeros((4096,6))
                        labels=torch.zeros(4096,dtype=torch.long)
                    vf,vm,vs=zero_views,torch.zeros(3,dtype=torch.bool),torch.zeros(3)
                    view_file=None
                    # 只在与真实扫描相符的完整/预备体模式使用离线图像；不将完整视图泄漏给缺损输入。
                    if row["mode"]=="full":
                        vf=views
                        view_file=str(case_dir/"full_views.pt")
                        vm=torch.as_tensor(full["view_mask"],dtype=torch.bool)
                        vs=torch.as_tensor(full["view_scale_mm"],dtype=torch.float32)
                    elif row["mode"]=="preparation_only":
                        prep=dental.get_condition(num_points=4096,crop_mode="full",tooth_dropout=0.,
                            rng=random.Random(1024+gi),scan_mode="preparation",include_opposite=False,
                            image_encoder=encoder,image_size=256)
                        vf=torch.as_tensor(prep["view_features"],dtype=torch.float32)
                        save_atomic(vf,case_dir/"prep_views.pt")
                        view_file=str(case_dir/"prep_views.pt")
                        vm=torch.as_tensor(prep["view_mask"],dtype=torch.bool)
                        vs=torch.as_tensor(prep["view_scale_mm"],dtype=torch.float32)
                    condition={"jaw":torch.tensor(dental.jaw),"target_position":torch.tensor(dental.target_position),
                        "size":size,"size_known":torch.tensor(False),"jaw_points":points,"jaw_labels":labels,
                        "jaw_present":torch.tensor(bool(len(scan))),"view_shape":list(vf.shape),"view_file":view_file,"view_mask":vm,"view_scale_mm":vs}
                    path=case_dir/f"condition_{j:02d}.pt"
                    save_atomic(condition,path)
                    entry={"file":str(path),"target":str(target_path),"mode":row["mode"],"slot":j,
                           "group_index":gi,"original_path":first["path"],"split":"train" if row["split"]=="train" else "holdout","fdi":int(row["fdi"])}
                    entries.append(entry)
                    if row["mode"]=="full":
                        base=entry
                if base is None:
                    raise ValueError("missing complete scan condition")
                save_atomic({"base":base,"entries":entries},complete)
            cases.append(base)
            (bank if first["split"]=="train" else held).extend(entries)
            counters.update((e["split"],e["mode"]) for e in entries)
            if (gi+1)%10==0:
                exp.emit({"event":"molar6_fdg_preparation","originals":gi+1,"train_conditions":len(bank),"val_conditions":len(held)})
    if blocked:
        (exp.output/"blocked_molar6_cases.json").write_text(json.dumps(blocked,indent=2),encoding="utf-8")
        exp.emit({"event":"molar6_preparation_blocked","blocked_cases":len(blocked),"prepared_groups":len(cases),"train_conditions":len(bank),"holdout_conditions":len(held)})
        raise ValueError("fixed source dataset has unresolved mesh repair failures; no training started")
    if (len(bank),len(held))!=(3640,365):
        raise ValueError("FDG augmentation gate failed")
    exp.emit({"event":"molar6_fdg_augmentation_complete","train_groups":200,"holdout_groups":20,
        "train_conditions":len(bank),"holdout_conditions":len(held),"group_overlap":0,
        "modes":{s+"_"+m:n for (s,m),n in counters.items()}})
    return cases,bank,held


def load_molar6_case(exp,entry,*,evaluation=False):
    target=torch.load(entry["target"],map_location="cpu",weights_only=True)
    geometry=target.pop("geometry")
    condition=torch.load(entry["file"],map_location="cpu",weights_only=True)
    shape=condition.pop("view_shape")
    view_file=condition.pop("view_file")
    condition["view_features"]=torch.load(view_file,map_location="cpu",weights_only=True) if view_file else torch.zeros(shape,dtype=torch.float32)
    vertices,faces=None,None
    if evaluation:
        with np.load(entry["original_path"],allow_pickle=False) as z:
            vertices,faces=z["vertices"].copy(),z["faces"].copy()
    return {"sample":{**target,**condition},"geometry":geometry,"vertices":vertices,"faces":faces,
        "split":entry["split"],"fdi":entry["fdi"],"slot":entry["group_index"]*100+entry["slot"],"mode":entry["mode"]}
