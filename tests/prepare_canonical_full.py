"""Prepare all original 200+20 cases in the exact validated pilot coordinate frame.

This is a preprocessing-only step. Preserve the prior cache and checkpoints.
The larger augmentation bank is intentionally a separate step: every augmented
condition must retain a real preparation, and old view features cannot be reused
in a different frame.
"""
import hashlib
import json
import os
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
import torch
from sindre.lmdb import Reader
from tests.finetune_canonical_pilot import CanonicalPilot
from tests.molar6_fdg_data import SOURCE,AUG_RUN,save_atomic

POLICY="canonical_v1_pilot_plane_median_prep_neighbor_axis"
FDIS=(16,26,36,46)

class FullPreparation(CanonicalPilot):
    def run(self):
        path=self.project/"outputs/regression/runs"/AUG_RUN/"molar6/augmented_manifest.json"
        data=path.read_bytes();digest=hashlib.sha256(data).hexdigest()
        groups=defaultdict(list)
        for row in json.loads(data):groups[row["group"]].append(row)
        assert len(groups)==220
        assert Counter(r["split"] for rs in groups.values() for r in rs)==Counter(train=3640,val=365)
        assert Counter((rs[0]["split"],rs[0]["fdi"]) for rs in groups.values())==Counter({(split,fdi):n for split,n in (("train",50),("val",5)) for fdi in FDIS})
        root=self.project/"outputs/training/molar6_canonical_original_cache_v1"/digest[:16]
        root.mkdir(parents=True,exist_ok=True)
        self.report.update(experiment="prepare_canonical_full_originals",training=False,stage2_authorized=False,
                           source_manifest_sha256=digest,policy=POLICY,cache_root=str(root),cases=[],errors=[])
        inventory=[]
        with Reader(str(SOURCE)) as reader:
            for gi,(_,rs) in enumerate(sorted(groups.items())):
                full,=[r for r in rs if r["mode"]=="full"]
                assert all(r["path"]==full["path"] and r["source_index"]==full["source_index"] and r["split"]==full["split"] for r in rs)
                old_dir=self.project/"outputs/training/molar6_wide_fdg_cache_v2"/f"{digest[:16]}_{gi:03d}"
                if (old_dir/"repaired_source.npz").exists():old_dir=old_dir.with_name(old_dir.name+"_original")
                e=torch.load(old_dir/"complete.pt",map_location="cpu",weights_only=True)["base"]
                assert e["group_index"]==gi and e["original_path"]==full["path"] and e["mode"]=="full"
                assert e["split"]==("train" if full["split"]=="train" else "holdout") and e["fdi"]==full["fdi"]
                dest=root/f"{gi:03d}.pt"
                item={"group_index":gi,"fdi":e["fdi"],"split":e["split"],"original_path":e["original_path"],
                      "source_index":full["source_index"],"file":str(dest)}
                try:
                    if dest.exists():
                        saved=torch.load(dest,map_location="cpu",weights_only=True)
                        assert saved["policy"]==POLICY and saved["manifest_sha256"]==digest and saved["entry"]==item
                        assert saved["sample"]["jaw_points"].shape==(4096,6)
                    else:
                        _,case,frame=self.prepare_pair(e,reader[int(full["source_index"])],full)
                        # Tensor-only data, compatible with torch.load(weights_only=True).
                        saved={"policy":POLICY,"manifest_sha256":digest,"entry":item,
                               "sample":case["sample"],"geometry":case["geometry"],
                               "vertices":torch.as_tensor(case["vertices"]).clone(),
                               "faces":torch.as_tensor(case["faces"]).clone(),"frame":frame}
                        save_atomic(saved,dest)
                    assert not bool(saved["sample"]["size_known"]) and bool(saved["sample"]["jaw_present"])
                    assert not bool(saved["sample"]["view_mask"].any())
                    assert int((saved["sample"]["jaw_labels"]==saved["sample"]["target_position"]).sum())>=1024
                    inventory.append(item)
                    self.report["cases"].append(item)
                    self.emit({"event":"full_original_prepared",**item,"prepared":len(inventory),"total":220,
                               "fdg_cells":len(saved["sample"]["fdg_coords"])})
                    del saved
                except (ValueError,RuntimeError,AssertionError) as exc:
                    if isinstance(exc,torch.cuda.OutOfMemoryError):raise
                    self.report["errors"].append({**item,"error":str(exc)})
                    self.emit({"event":"full_original_error",**item,"error":str(exc)})
                self.save()
        counts=Counter(r["split"] for r in inventory)
        complete=counts==Counter(train=200,holdout=20) and not self.report["errors"]
        result={"policy":POLICY,"manifest_sha256":digest,"complete":complete,"training":False,
                "train_groups":counts["train"],"holdout_groups":counts["holdout"],"entries":inventory,
                "errors":self.report["errors"],"augmented_cache_prepared":False,"stage2_authorized":False}
        tmp=root/"inventory.tmp";tmp.write_text(json.dumps(result,indent=2));tmp.replace(root/"inventory.json")
        self.report.update(complete=complete,summary={k:v for k,v in result.items() if k not in ("entries","errors")})
        self.emit({"event":"full_original_preparation_complete","directory":str(root),"complete":complete,
                   "train_groups":counts["train"],"holdout_groups":counts["holdout"],"errors":len(self.report["errors"]),
                   "augmented_cache_prepared":False,"training":False,"stage2_authorized":False})
        if not complete:raise RuntimeError("full original preprocessing gate failed")

def main():
    exp=FullPreparation(Path(os.environ["TF_PROJECT"]),Path(os.environ["TF_DB"]),Path(os.environ["TF_RESULTS"])/"canonical_full_preparation")
    try:exp.run()
    finally:exp.save()

if __name__=="__main__":main()
