"""Rebuild 3640+365 conditions in the validated canonical frame.

No training; preserve original 220-case targets and weights. Each condition has
an actual preparation and margin. Only sampling/crop/point dropout and cyclic
margin start change; the underlying FDG geometry remains identical. No stale
DINO features. Preparation-only variants assume the already established frame;
they do not validate the missing-neighbor roll inference problem.
"""
import hashlib
import json
import os
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import torch
from scipy.spatial import cKDTree
from sindre.lmdb import Reader
from sindre.utils3d.sindremesh import SindreMesh
from tests.audit_ai_conditions import get_geometry
from tests.molar6_fdg_data import save_atomic
from tests.canonical_data_paths import get_manifest_path, get_source_index_map, resolve_db_index, resolve_project_path
from tests.prepare_canonical_full import POLICY,FDIS
from tests.train_canonical_full_originals import FullOriginals

AUG_POLICY="canonical_aug_v1_required_preparation_fixed_frame"
MODES=("resample","near_crop","one_side_left","one_side_right","context_dropout",
       "preparation_only","near_crop","context_dropout","resample","preparation_only",
       "one_side_left","one_side_right","near_crop","context_dropout","resample",
       "preparation_only","near_crop","context_dropout")

def digest_condition(p,l,m):
    combined=np.ascontiguousarray(np.column_stack((p,l)).astype("<f4"))
    order=np.lexsort(combined.T[::-1])
    h=hashlib.sha256()
    h.update(combined[order].tobytes());h.update(np.ascontiguousarray(m,dtype="<f4").tobytes())
    return h.hexdigest()

def select_points(rng,prep,context,labels,target,mode,slot):
    if mode=="preparation_only":
        nprep=4096;pool=np.empty(0,np.int64)
    else:
        nprep=(1024,1536,2048)[slot%3]
        pool=np.arange(len(context))
        if mode=="near_crop":
            distance=np.linalg.norm(context[:,:3],axis=1)
            pool=pool[distance<=np.quantile(distance,.25+.1*(slot%3))]
        elif mode.startswith("one_side"):
            sign=-1 if mode.endswith("left") else 1
            keep=sign*context[:,0]>=0
            pool=pool[keep]
        elif mode=="context_dropout":
            keep=rng.random(len(context))<(.2+.15*(slot%3));pool=pool[keep]
        if not len(pool):nprep=4096
    ip=rng.choice(len(prep),nprep,replace=len(prep)<nprep)
    p=prep[ip];l=np.full(nprep,target,np.int64)
    if nprep<4096:
        nc=4096-nprep
        ic=rng.choice(pool,nc,replace=len(pool)<nc)
        p=np.concatenate((p,context[ic]));l=np.concatenate((l,labels[ic]))
    order=rng.permutation(4096)
    return p[order].astype(np.float32),l[order],nprep

class PrepareAugmentations(FullOriginals):
    def run(self):
        manifest=get_manifest_path(self.project)
        raw=manifest.read_bytes();sha=hashlib.sha256(raw).hexdigest()
        groups=defaultdict(list)
        for row in json.loads(raw):groups[row["group"]].append(row)
        base_root=self.project/"outputs/training/molar6_canonical_original_cache_v1"/sha[:16]
        inv=json.loads((base_root/"inventory.json").read_text())
        assert inv["complete"] and not inv["errors"] and inv["policy"]==POLICY and inv["manifest_sha256"]==sha
        base_by_id={e["group_index"]:e for e in inv["entries"]}
        assert len(base_by_id)==len(groups)==220
        root=self.project/"outputs/training/molar6_canonical_aug_cache_v1"/sha[:16]
        root.mkdir(parents=True,exist_ok=True)
        self.report.update(experiment=AUG_POLICY,training=False,stage3_authorized=False,cache_root=str(root),errors=[],counts={})
        inventory=[];counts=Counter();modes=Counter()
        source_map=get_source_index_map(self.source)
        with Reader(str(self.source)) as reader:
            for gi,(_,rows) in enumerate(sorted(groups.items())):
                full,=[r for r in rows if r["mode"]=="full"]
                case_path=resolve_project_path(self.project,full["path"])
                e=base_by_id[gi];assert Path(e["original_path"]).resolve()==case_path.resolve() and e["source_index"]==full["source_index"]
                dest=root/f"{gi:03d}";dest.mkdir(exist_ok=True)
                complete=dest/"complete.json"
                base=torch.load(e["file"],map_location="cpu",weights_only=True)
                assert base["entry"]==e and base["policy"]==POLICY and base["manifest_sha256"]==sha
                s=base["sample"];m=s["margin_line"].numpy();points=s["jaw_points"].numpy();labels=s["jaw_labels"].numpy()
                target=int(s["target_position"]);assert bool(s["jaw_present"]) and not bool(s["view_mask"].any())
                _,g=get_geometry(reader[resolve_db_index(full["source_index"],source_map)],{**full,"path":str(case_path)})
                frame=np.asarray(base["frame"]["frame"]);origin=np.asarray(base["frame"]["origin"])
                assert np.allclose(frame,g["frame"],atol=1e-8)
                prep_mask=g["labels"]==2000+e["fdi"]
                assert int(prep_mask.sum())>=20
                normals=np.asarray(SindreMesh([g["vertices"].astype(np.float32),g["faces"].astype(np.int32)]).vertex_normals,np.float64)
                prep=np.column_stack(((g["points"][prep_mask]-origin)@frame,
                                     normals[prep_mask]@g["transform"][:3,:3].T@frame)).astype(np.float32)
                assert np.isfinite(prep).all()
                distance=cKDTree(prep[:,:3]).query(points[:,:3])[0]
                is_prep=(labels==target)&(distance<1e-4)
                assert int(is_prep.sum())>=1024
                context=points[~is_prep];clabel=labels[~is_prep]
                assert len(context)>0
                expected=len(rows)
                entries=[];seen=set()
                for j in range(expected):
                    mode="full" if j==0 else MODES[(j-1)%len(MODES)]
                    file=dest/f"{j:02d}.pt"
                    rng=np.random.default_rng(20261204+gi*1009+j)
                    if j==0:p,l,line,np_count=points.copy(),labels.copy(),m.copy(),int(is_prep.sum())
                    else:
                        p,l,np_count=select_points(rng,prep,context,clabel,target,mode,j)
                        shift=int(rng.integers(0,len(m)))
                        line=np.roll(m,shift,axis=0).copy()
                    # Reuse the same target only for cyclic reorderings of an
                    # identical closed line. The scale/center must be unchanged.
                    center,scale=self.converter.get_condition_frame(line)
                    assert np.allclose(center,s["fdg_center_mm"].numpy(),atol=1e-5,rtol=0)
                    assert abs(scale-float(s["fdg_scale_mm"]))<1e-4
                    assert p.shape==(4096,6) and l.shape==(4096,) and line.shape==m.shape
                    assert np.isfinite(p).all() and np_count>=1024
                    dd=cKDTree(prep[:,:3]).query(p[l==target,:3])[0]
                    assert int((dd<1e-4).sum())>=np_count
                    d=digest_condition(p,l,line)
                    if d in seen:raise ValueError(f"duplicate augmentation {gi}/{j}")
                    seen.add(d)
                    item={"group_index":gi,"slot":j,"split":e["split"],"fdi":e["fdi"],"mode":mode,
                          "base_file":e["file"],"file":str(file),"condition_sha256":d,"preparation_points":np_count}
                    if file.exists():
                        old=torch.load(file,map_location="cpu",weights_only=True)
                        assert old["entry"]==item and old["policy"]==AUG_POLICY
                        assert digest_condition(old["jaw_points"].numpy(),old["jaw_labels"].numpy(),old["margin_line"].numpy())==d
                    else:
                        save_atomic({"entry":item,"policy":AUG_POLICY,"jaw_points":torch.from_numpy(p),
                                     "jaw_labels":torch.from_numpy(l),"margin_line":torch.from_numpy(line)},file)
                    entries.append(item)
                tmp=complete.with_suffix(".tmp");tmp.write_text(json.dumps(entries));tmp.replace(complete)
                inventory.extend(entries);counts.update([e["split"]]*len(entries));modes.update((r["split"],r["mode"]) for r in entries)
                self.emit({"event":"canonical_augmentation_progress","groups":gi+1,"total_groups":220,"train_conditions":counts["train"],"holdout_conditions":counts["holdout"]})
                self.report["counts"]=dict(counts);self.save()
        assert counts==Counter(train=3640,holdout=365)
        assert not ({e["group_index"] for e in inventory if e["split"]=="train"}&{e["group_index"] for e in inventory if e["split"]=="holdout"})
        result={"complete":True,"policy":AUG_POLICY,"base_policy":POLICY,"manifest_sha256":sha,
                "train_conditions":3640,"holdout_conditions":365,"train_groups":200,"holdout_groups":20,
                "modes":{s+"_"+m:n for (s,m),n in modes.items()},"entries":inventory,
                "views_enabled":False,"training":False,"stage3_authorized":False,
                "preparation_only_frame_assumed":True}
        tmp=root/"inventory.tmp";tmp.write_text(json.dumps(result,indent=2));tmp.replace(root/"inventory.json")
        self.report.update(complete=True,summary={k:v for k,v in result.items() if k!="entries"})
        self.emit({"event":"canonical_augmentation_complete","directory":str(root),**self.report["summary"]})

def main():
    exp=PrepareAugmentations(Path(os.environ["TF_PROJECT"]),Path(os.environ["TF_DB"]),Path(os.environ["TF_RESULTS"])/"canonical_augmentation_preparation")
    try:exp.run()
    finally:exp.save()

if __name__=="__main__":main()
