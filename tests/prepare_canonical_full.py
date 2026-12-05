"""Prepare the 220 canonical cases directly from the transferred compact LMDB and adapted NPZs.

This path intentionally does not require the old 5631-row source database or the
missing 4005 condition NPZs. It regenerates the canonical 200/20 base cache from
the 220-case bundle; augmentation generation is a separate subsequent stage.
"""
import hashlib
import json
import os
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import torch
from sindre.lmdb import Reader
from process import DentalCase

from tests.finetune_canonical_pilot import CanonicalPilot
from tests.molar6_fdg_data import ORIGINAL_RUN, save_atomic
from tests.canonical_data_paths import (
    get_manifest_path, get_source_index_map, resolve_db_index,
    resolve_project_path, get_adapted_case_path,
)

POLICY = "canonical_v1_pilot_plane_median_prep_neighbor_axis"
FDIS = (16, 26, 36, 46)


class FullPreparation(CanonicalPilot):
    def run(self):
        manifest_path = get_manifest_path(self.project)
        manifest_bytes = manifest_path.read_bytes()
        digest = hashlib.sha256(manifest_bytes).hexdigest()
        groups = defaultdict(list)
        for row in json.loads(manifest_bytes):
            groups[row["group"]].append(row)
        assert len(groups) == 220
        assert Counter(r["split"] for rs in groups.values() for r in rs) == Counter(train=3640, val=365)
        assert Counter((rs[0]["split"], rs[0]["fdi"]) for rs in groups.values()) == Counter(
            {(split, fdi): n for split, n in (("train", 50), ("val", 5)) for fdi in FDIS}
        )

        sidecar = self.source.with_suffix(".json")
        if sidecar.is_file():
            metadata = json.loads(sidecar.read_text(encoding="utf-8"))
            if metadata.get("manifest_sha256") != digest:
                raise ValueError("Transferred DB sidecar manifest hash does not match augmented_manifest.json")

        root = self.project / "outputs/training/molar6_canonical_original_cache_v1" / digest[:16]
        root.mkdir(parents=True, exist_ok=True)
        self.report.update(
            experiment="prepare_canonical_full_originals",
            training=False,
            stage2_authorized=False,
            source_manifest_sha256=digest,
            source_db=str(self.source),
            policy=POLICY,
            cache_root=str(root),
            cases=[],
            errors=[],
        )

        checkpoint_path = self.project / "datasets" / "best.pt"
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state = checkpoint["model"]
        view_weights = [v for k, v in state.items() if "view_projection" in k and k.endswith("weight") and v.ndim == 2]
        if not view_weights:
            raise RuntimeError("Cannot infer view feature dimension from datasets/best.pt")
        image_dim = int(view_weights[0].shape[1])
        del checkpoint, state

        source_map = get_source_index_map(self.source)
        inventory = []
        limit = int(os.environ.get("TF_LIMIT_CASES", "0"))
        with Reader(str(self.source)) as reader:
            for gi, (group, rows) in enumerate(sorted(groups.items())):
                if limit and gi >= limit:
                    break
                full, = [r for r in rows if r["mode"] == "full"]
                assert all(
                    r["path"] == full["path"]
                    and r["source_index"] == full["source_index"]
                    and r["split"] == full["split"]
                    for r in rows
                )
                case_path = resolve_project_path(self.project, full["path"])
                adapted_path = get_adapted_case_path(self.project, full, source_map)
                db_index = resolve_db_index(full["source_index"], source_map)
                dest = root / f"{gi:03d}.pt"
                item = {
                    "group_index": gi,
                    "fdi": int(full["fdi"]),
                    "split": "train" if full["split"] == "train" else "holdout",
                    "original_path": str(case_path),
                    "source_index": int(full["source_index"]),
                    "file": str(dest),
                }
                try:
                    if not case_path.is_file():
                        raise FileNotFoundError(case_path)
                    if dest.exists():
                        saved = torch.load(dest, map_location="cpu", weights_only=True)
                        assert saved["policy"] == POLICY and saved["manifest_sha256"] == digest
                        assert saved["entry"] == item
                    else:
                        raw = reader[db_index]
                        dental = DentalCase(raw)
                        if int(dental.target_fdi) != int(full["fdi"]):
                            raise ValueError(f"source FDI mismatch: {dental.target_fdi} != {full['fdi']}")
                        with np.load(case_path, allow_pickle=False) as z:
                            vertices = np.asarray(z["vertices"], np.float32)
                            faces = np.asarray(z["faces"], np.int64)
                        with np.load(adapted_path, allow_pickle=False) as z:
                            margin = np.asarray(z["margin"], np.float32)
                            scan = np.asarray(z["scan"], np.float32)
                        if margin.shape != (128, 3) or scan.ndim != 2 or scan.shape[1] != 6 or not len(scan):
                            raise ValueError("invalid transferred adapted input")
                        rng = np.random.default_rng(1024 + gi)
                        ids = rng.choice(len(scan), 4096, replace=len(scan) < 4096)
                        scan = scan[ids].copy()
                        fdg = self.converter.get_fdg(vertices, faces, margin, cut_closed=False)
                        coords = torch.as_tensor(fdg["coords"], dtype=torch.long)
                        if not len(coords):
                            raise ValueError("empty original FDG target")
                        coarse_resolution = self.mc.coarse_resolution
                        stride = self.mc.resolution // coarse_resolution
                        parent = coords // stride
                        coarse = torch.zeros((coarse_resolution,) * 3, dtype=torch.float32)
                        coarse[parent[:, 0], parent[:, 1], parent[:, 2]] = 1.0
                        sample = {
                            "jaw": torch.tensor(int(dental.jaw), dtype=torch.long),
                            "target_position": torch.tensor(int(dental.target_position), dtype=torch.long),
                            "size": torch.zeros(3, dtype=torch.float32),
                            "size_known": torch.tensor(False),
                            "jaw_points": torch.from_numpy(scan.astype(np.float32)),
                            "jaw_labels": torch.full((4096,), 17, dtype=torch.long),
                            "jaw_present": torch.tensor(True),
                            "view_features": torch.zeros((3, 4, image_dim), dtype=torch.float32),
                            "view_mask": torch.zeros(3, dtype=torch.bool),
                            "view_scale_mm": torch.zeros(3, dtype=torch.float32),
                            "margin_line": torch.from_numpy(margin.copy()),
                            "fdg_coords": coords,
                            "fdg_offsets": torch.as_tensor(fdg["dual_offsets"], dtype=torch.float32),
                            "fdg_intersected": torch.as_tensor(fdg["intersected"], dtype=torch.float32),
                            "fdg_center_mm": torch.as_tensor(fdg["center_mm"], dtype=torch.float32),
                            "fdg_scale_mm": torch.tensor(float(fdg["scale_mm"]), dtype=torch.float32),
                            "coarse_target": coarse,
                        }
                        original = {
                            "sample": sample,
                            "vertices": vertices,
                            "faces": faces,
                            "split": item["split"],
                            "fdi": item["fdi"],
                            "group_index": gi,
                            "slot": gi,
                            "mode": "full",
                            "original_path": str(case_path),
                            "source_index": int(full["source_index"]),
                        }
                        _, case, frame = self.prepare_pair(original, raw, {**full, "path": str(case_path)})
                        saved = {
                            "policy": POLICY,
                            "manifest_sha256": digest,
                            "entry": item,
                            "sample": case["sample"],
                            "geometry": case["geometry"],
                            "vertices": torch.as_tensor(case["vertices"]).clone(),
                            "faces": torch.as_tensor(case["faces"]).clone(),
                            "frame": frame,
                        }
                        save_atomic(saved, dest)

                    assert not bool(saved["sample"]["size_known"])
                    assert not bool(saved["sample"]["view_mask"].any())
                    assert bool(saved["sample"]["jaw_present"])
                    assert int((saved["sample"]["jaw_labels"] == saved["sample"]["target_position"]).sum()) >= 1024
                    assert saved["sample"]["jaw_points"].shape == (4096, 6)
                    inventory.append(item)
                    self.report["cases"].append(item)
                    self.emit({
                        "event": "canonical_full_case_prepared",
                        **item,
                        "prepared": len(inventory),
                        "total": 220,
                        "fdg_cells": len(saved["sample"]["fdg_coords"]),
                        "adapted_path": str(adapted_path),
                    })
                    del saved
                except (ValueError, RuntimeError, AssertionError, FileNotFoundError) as exc:
                    if isinstance(exc, torch.cuda.OutOfMemoryError):
                        raise
                    self.report["errors"].append({**item, "error": str(exc)})
                    self.emit({"event": "canonical_full_case_error", **item, "error": str(exc)})
                self.save()

        counts = Counter(r["split"] for r in inventory)
        complete = (not limit) and counts == Counter(train=200, holdout=20) and not self.report["errors"]
        result = {
            "policy": POLICY,
            "manifest_sha256": digest,
            "complete": complete,
            "training": False,
            "train_groups": counts["train"],
            "holdout_groups": counts["holdout"],
            "entries": inventory,
            "errors": self.report["errors"],
            "augmented_cache_prepared": False,
            "stage2_authorized": False,
            "source_db": str(self.source),
            "adapted_source": f"outputs/regression/runs/{ORIGINAL_RUN}/molar6/adapted",
            "views_enabled": False,
        }
        tmp = root / "inventory.tmp"
        tmp.write_text(json.dumps(result, indent=2))
        tmp.replace(root / "inventory.json")
        self.report.update(complete=complete, summary={k: v for k, v in result.items() if k not in ("entries", "errors")})
        self.emit({
            "event": "canonical_full_preparation_complete",
            "directory": str(self.output),
            "complete": complete,
            "train_groups": counts["train"],
            "holdout_groups": counts["holdout"],
            "errors": len(self.report["errors"]),
            "augmented_cache_prepared": False,
            "training": False,
            "stage2_authorized": False,
        })
        if limit:
            self.emit({"event": "canonical_full_smoke_limited", "prepared": len(inventory), "limit": limit, "complete": False})
            return
        if not complete:
            raise RuntimeError("canonical full original preprocessing gate failed")


def main():
    exp = FullPreparation(
        Path(os.environ["TF_PROJECT"]),
        Path(os.environ["TF_DB"]),
        Path(os.environ["TF_RESULTS"]) / "canonical_full_preparation",
    )
    try:
        exp.run()
    finally:
        exp.save()


if __name__ == "__main__":
    main()
