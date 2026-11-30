"""Audit and curate the first-molar FDG records on the local WSL2 host.

The report contains aggregate counts only. The manifest contains local LMDB indices
and source-group identifiers; neither is uploaded as a workflow artifact.
"""
from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from src.datasets import FDGDataset
from tests.run_model_regression import ModelRegression


FDI_CODES = (16, 26, 36, 46)
FDI_FRAME = {
    16: (0, 6),  # upper, right
    26: (0, 11), # upper, left
    36: (1, 6),  # lower, left
    46: (1, 11), # lower, right
}
TARGET_RECORDS = 200
SEED = 2026


def _validate_record(row: dict, fdi: int) -> list[str]:
    """Validate stored target geometry and FDG labels without modifying them."""
    errors = []
    vertices = np.asarray(row["target_vertices"], dtype=np.float64)
    faces = np.asarray(row["target_faces"], dtype=np.int64)
    margin = np.asarray(row["margin_line"], dtype=np.float64)
    size = np.asarray(row["size"], dtype=np.float64)
    coords = np.asarray(row["fdg_coords"], dtype=np.int64)
    offsets = np.asarray(row["fdg_dual_offsets"], dtype=np.float64)
    intersects = np.asarray(row["fdg_intersected"])
    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 4:
        errors.append("vertices_shape")
    elif not np.isfinite(vertices).all():
        errors.append("vertices_nonfinite")
    if faces.ndim != 2 or faces.shape[1] != 3 or len(faces) < 4:
        errors.append("faces_shape")
    elif len(vertices) and ((faces < 0).any() or (faces >= len(vertices)).any()):
        errors.append("faces_index")
    if margin.ndim != 2 or margin.shape[1] != 3 or len(margin) < 16:
        errors.append("margin_shape")
    elif not np.isfinite(margin).all():
        errors.append("margin_nonfinite")
    if size.shape != (3,) or not np.isfinite(size).all() or (size <= 0).any():
        errors.append("size_invalid")
    if coords.ndim != 2 or coords.shape[1] != 3 or len(coords) < 1:
        errors.append("fdg_coords_shape")
    elif (coords < 0).any() or (coords >= 128).any():
        errors.append("fdg_coords_range")
    if offsets.shape != coords.shape or not np.isfinite(offsets).all():
        errors.append("fdg_offsets_invalid")
    if intersects.shape != coords.shape or not np.isin(intersects, (0, 1)).all():
        errors.append("fdg_intersections_invalid")
    if int(row["source_fdi"]) != fdi:
        errors.append("fdi_mismatch")
    expected_jaw, expected_position = FDI_FRAME[fdi]
    if (int(row["jaw"]), int(row["target_position"])) != (expected_jaw, expected_position):
        errors.append("canonical_fdi_mapping")
    return errors


def _balanced_records(rows_by_fdi: dict[int, list[dict]], limit: int) -> list[dict]:
    """Round-robin by tooth and source group; take originals before variants."""
    ordered = {}
    for fdi, rows in rows_by_fdi.items():
        by_group = defaultdict(list)
        for row in rows:
            by_group[row["source_group"]].append(row)
        groups = sorted(by_group)
        rng = np.random.default_rng(SEED + fdi)
        rng.shuffle(groups)
        for group in groups:
            by_group[group].sort(key=lambda item: (item["variant_index"], item["record_index"]))
        queue = []
        max_count = max((len(by_group[group]) for group in groups), default=0)
        for variant_rank in range(max_count):
            for group in groups:
                if variant_rank < len(by_group[group]):
                    queue.append(by_group[group][variant_rank])
        ordered[fdi] = queue

    selected = []
    cursors = {fdi: 0 for fdi in FDI_CODES}
    while len(selected) < limit:
        progressed = False
        for fdi in FDI_CODES:
            index = cursors[fdi]
            if index < len(ordered.get(fdi, [])) and len(selected) < limit:
                selected.append(ordered[fdi][index])
                cursors[fdi] += 1
                progressed = True
        if not progressed:
            break
    return selected


def main() -> dict:
    project = Path(os.environ["TF_PROJECT"])
    output = Path(os.environ["TF_RESULTS"])
    gate = ModelRegression(project, Path(os.environ["TF_DB"]), output)
    original_indices = set(gate.check_data())
    database = gate.database
    dataset = FDGDataset(
        database, query_count=8, jaw_points=128, augment=False,
        size_dropout=1.0, seed=SEED,
    )
    try:
        groups = dataset.get_source_groups()
        rows_by_fdi: dict[int, list[dict]] = {fdi: [] for fdi in FDI_CODES}
        original_by_fdi: dict[int, list[dict]] = {fdi: [] for fdi in FDI_CODES}
        errors = Counter()
        group_fdi = {}
        group_variants = defaultdict(set)
        original_condition_checks = 0
        jaw_present_count = 0
        view_valid_count = 0
        scan_condition_count = Counter()
        frame_mappings = defaultdict(Counter)

        for index in range(len(dataset)):
            row = dataset.reader[index]
            fdi = int(row["source_fdi"])
            if fdi not in FDI_CODES:
                continue
            group = int(groups[index])
            variant = int(row["variant_index"])
            source_case = int(row["source_case_index"])
            frame_mappings[fdi][f"{int(row['jaw'])}:{int(row['target_position'])}"] += 1
            previous = group_fdi.setdefault(group, fdi)
            if previous != fdi:
                errors["group_fdi_inconsistent"] += 1
            if variant in group_variants[group]:
                errors["duplicate_variant_index"] += 1
            group_variants[group].add(variant)
            item_errors = _validate_record(row, fdi)
            errors.update(item_errors)
            item = {
                "record_index": index,
                "source_group": group,
                "source_case_index": source_case,
                "fdi": fdi,
                "variant_index": variant,
            }
            rows_by_fdi[fdi].append(item)
            if variant == 0:
                scan_keys = [str(key) for key in np.asarray(row.get("scan_keys", [])).reshape(-1) if str(key)]
                scan_condition_count[fdi] += len(scan_keys)
                if index not in original_indices:
                    errors["original_not_in_accepted_manifest"] += 1
                original_by_fdi[fdi].append(item)
                # Exercise the actual cached condition loader once per original.
                sample = dataset[index]
                if (sample["view_features"].ndim != 3
                        or sample["view_features"].shape[0] != 3
                        or not torch_finite(sample["view_features"])
                        or sample["view_mask"].shape != (3,)
                        or not bool(sample["view_mask"].any())
                        or sample["jaw_points"].shape != (128, 6)
                        or sample["margin_line"].shape[-1] != 3):
                    errors["condition_cache_invalid"] += 1
                else:
                    original_condition_checks += 1
                    jaw_present_count += int(bool(sample["jaw_present"]))
                    view_valid_count += int(bool(sample["view_mask"].all()))

        # Split by original source group, stratified by FDI. All size variants
        # remain with their source group and are excluded from held-out groups.
        rng = np.random.default_rng(SEED)
        train_groups = set()
        validation_groups = set()
        group_counts = {}
        for fdi in FDI_CODES:
            available = sorted({item["source_group"] for item in original_by_fdi[fdi]})
            rng.shuffle(available)
            group_counts[str(fdi)] = len(available)
            if len(available) >= 2:
                validation_count = max(1, min(len(available) - 1, round(len(available) * .2)))
                validation_groups.update(available[:validation_count])
                train_groups.update(available[validation_count:])
            else:
                train_groups.update(available)

        train_candidates = {
            fdi: [item for item in rows_by_fdi[fdi]
                  if item["source_group"] in train_groups]
            for fdi in FDI_CODES
        }
        validation = [
            item for fdi in FDI_CODES for item in original_by_fdi[fdi]
            if item["source_group"] in validation_groups
        ]
        selected_train = _balanced_records(train_candidates, TARGET_RECORDS)
        selected_groups = {item["source_group"] for item in selected_train}
        validation_groups_selected = {item["source_group"] for item in validation}
        overlap = selected_groups & validation_groups_selected
        if overlap:
            errors["train_validation_group_overlap"] += len(overlap)

        per_fdi = {}
        for fdi in FDI_CODES:
            per_fdi[str(fdi)] = {
                "records_total": len(rows_by_fdi[fdi]),
                "original_records": len(original_by_fdi[fdi]),
                "variant_records": len(rows_by_fdi[fdi]) - len(original_by_fdi[fdi]),
                "unique_original_groups": group_counts[str(fdi)],
                "selected_train_records": sum(x["fdi"] == fdi for x in selected_train),
                "selected_train_originals": sum(
                    x["fdi"] == fdi and x["variant_index"] == 0 for x in selected_train
                ),
                "held_out_originals": sum(x["fdi"] == fdi for x in validation),
                "scan_conditions": int(scan_condition_count[fdi]),
                "frame_mappings": dict(frame_mappings[fdi]),
            }

        ready = (
            len(selected_train) == TARGET_RECORDS
            and all(group_counts[str(fdi)] >= 2 for fdi in FDI_CODES)
            and original_condition_checks == sum(len(v) for v in original_by_fdi.values())
            and not errors
            and len(validation) >= len(FDI_CODES)
            and not overlap
        )
        run_id = os.environ.get("GITHUB_RUN_ID", "local")
        manifest_dir = project / "outputs" / "training" / "tooth6" / f"data-audit-{run_id}"
        manifest_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            "schema": "toothforge3d_tooth6_manifest_v1",
            "baseline_sha": "3b8a78bae16796cf290e85972a2d19dba6039b32",
            "experiment_sha": os.environ.get("GITHUB_SHA", ""),
            "seed": SEED,
            "target_fdi": list(FDI_CODES),
            "target_training_records": TARGET_RECORDS,
            "train": selected_train,
            "validation": validation,
            "group_split": {
                "train_groups": sorted(train_groups),
                "validation_groups": sorted(validation_groups),
            },
            "audit": {
                "ready_for_training": ready,
                "quality_errors": dict(errors),
                "per_fdi": per_fdi,
                "scan_conditions": int(sum(scan_condition_count.values())),
            },
        }
        manifest_path = manifest_dir / "manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        # Keep every historical manifest; only the small pointer is refreshed.
        pointer = manifest_dir.parent / "current_manifest_path.txt"
        temporary_pointer = pointer.with_suffix(".tmp")
        temporary_pointer.write_text(str(manifest_path) + "\\n", encoding="utf-8")
        temporary_pointer.replace(pointer)
        report = {
            "stage": "tooth6_data_audit",
            "status": "ready" if ready else "insufficient_or_invalid_data",
            "baseline_sha": manifest["baseline_sha"],
            "accepted_original_records_all_teeth": len(original_indices),
            "all_database_records": len(dataset),
            "target_fdi": list(FDI_CODES),
            "target_training_records": TARGET_RECORDS,
            "selected_training_records": len(selected_train),
            "selected_training_original_records": sum(
                item["variant_index"] == 0 for item in selected_train
            ),
            "selected_training_variant_records": sum(
                item["variant_index"] != 0 for item in selected_train
            ),
            "selected_training_unique_source_groups": len(selected_groups),
            "scan_condition_records": int(sum(scan_condition_count.values())),
            "fdi_frame_mappings": {str(k): dict(v) for k, v in frame_mappings.items()},
            "held_out_original_records": len(validation),
            "train_source_groups": len(selected_groups),
            "validation_source_groups": len(validation_groups_selected),
            "train_validation_group_overlap": len(overlap),
            "condition_cache_checked_originals": original_condition_checks,
            "checked_originals_with_same_arch_scan": jaw_present_count,
            "checked_originals_with_all_three_views": view_valid_count,
            "per_fdi": per_fdi,
            "quality_errors": dict(errors),
            "ready_for_training": ready,
            "local_manifest": str(manifest_path),
            "patient_meshes_and_weights_uploaded": False,
        }
        output.mkdir(parents=True, exist_ok=True)
        (output / "tooth6_audit_aggregate.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), flush=True)
        return report
    finally:
        dataset.close()


def torch_finite(value) -> bool:
    """Avoid importing Torch in the report-building helpers."""
    import torch
    return bool(torch.isfinite(value).all())


if __name__ == "__main__":
    main()
