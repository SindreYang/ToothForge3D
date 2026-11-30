"""Select high-quality original first-molar designs from the local raw LMDB.

Only aggregate statistics are printed to Actions. Raw records, selected LMDB,
manifest, and meshes remain on the user's WSL2 host.
"""
from __future__ import annotations

import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from process.process import DentalCase, normalize_record
from src.losses import CrownFDGLoss
from src.utils import CrownFDG, FDGConfig, _validate_training_frame
from sindre.lmdb import Reader, Writer


FDI_CODES = (16, 26, 36, 46)
TARGET_PER_FDI = 65
TARGET_TRAIN_RECORDS = 200
SEED = 2026
DEFAULT_SOURCE = Path(
    "/mnt/c/Users/sindre/Downloads/网格生成_邻牙已分割_冠复原_5631.db"
)


def get_fdi(record: dict) -> int | None:
    """Read the real target FDI from the raw record."""
    value = record.get("target_fdi")
    design = record.get("design_mesh")
    if value is None and isinstance(design, dict):
        value = design.get("fdi")
    if value is None or isinstance(value, (bool, np.bool_)):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def get_source_group(record: dict, index: int) -> int | None:
    """Match FDGPreprocessor's order-based grouping without exposing order names."""
    order = normalize_record(record.get("order_name"))
    if order is None or not str(order).strip():
        return None
    digest = hashlib.sha256(str(order).encode("utf-8")).hexdigest()
    return -1 - int(digest[:15], 16)


def mesh_digest(vertices: np.ndarray, faces: np.ndarray) -> str:
    """Hash geometry arrays to remove exact duplicate target crowns."""
    digest = hashlib.sha256()
    for value in (vertices, faces):
        array = np.ascontiguousarray(value)
        digest.update(array.dtype.str.encode())
        digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
        digest.update(array.tobytes())
    return digest.hexdigest()


def validate_candidate(record: dict, fdi: int, converter: CrownFDG) -> dict:
    """Run the same scan-frame, open-crown, topology and margin gates as training."""
    case = DentalCase(record)
    if case.target_fdi != fdi:
        raise ValueError("target_fdi_mismatch")
    if case.margin_line is None or len(case.margin_line) < 16:
        raise ValueError("missing_margin_line")
    if case.size is None or not np.isfinite(case.size).all() or (case.size <= 0).any():
        raise ValueError("missing_or_invalid_size")
    if not case.frame_verified:
        raise ValueError("scan_frame_unverified")
    try:
        _validate_training_frame(case.frame_source)
    except ValueError as exc:
        raise ValueError("frame_not_from_scan") from exc

    vertices, faces = converter.get_verified_open_crown(
        case.design_vertices, case.design_faces, case.margin_line,
    )
    # get_verified_open_crown already ran the strict topology/self-intersection gate.
    topology = {"boundary_loops": 1, "self_intersections": 0}
    margin = CrownFDGLoss().get_margin_loss(
        torch.as_tensor(vertices, dtype=torch.float32),
        torch.as_tensor(faces, dtype=torch.long),
        torch.as_tensor(case.margin_line, dtype=torch.float32),
    )
    max_margin = float(margin["max_distance_mm"])
    if not np.isfinite(max_margin) or max_margin > .25:
        raise ValueError("margin_error_over_0_25mm")
    return {
        "fdi": fdi,
        "jaw": int(case.jaw),
        "target_position": int(case.target_position),
        "source_group": None,
        "frame_source": str(case.frame_source),
        "frame_confidence": (
            None if case.frame_confidence is None else float(case.frame_confidence)
        ),
        "labels_known": bool(case.labels_known),
        "same_arch_context_points": int(len(case.context_vertex_ids)),
        "preparation_points": int(len(case.base_vertex_ids)),
        "opposite_scan_present": bool(case.opposite_vertices is not None),
        "margin_points": int(len(case.margin_line)),
        "margin_max_distance_mm": max_margin,
        "vertices": int(len(vertices)),
        "faces": int(len(faces)),
        "boundary_loops": int(topology["boundary_loops"]),
        "self_intersections": int(topology["self_intersections"]),
        "geometry_hash": mesh_digest(vertices, faces),
    }


def choose_balanced(rows_by_fdi: dict[int, list[dict]], limit: int) -> list[dict]:
    """Round-robin selected original cases across the four FDI positions."""
    queues = {}
    for fdi, rows in rows_by_fdi.items():
        queues[fdi] = sorted(
            rows, key=lambda item: (item["source_group"], item["raw_index"])
        )
    cursors = {fdi: 0 for fdi in FDI_CODES}
    result = []
    while len(result) < limit:
        progressed = False
        for fdi in FDI_CODES:
            index = cursors[fdi]
            if index < len(queues.get(fdi, [])) and len(result) < limit:
                result.append(queues[fdi][index])
                cursors[fdi] += 1
                progressed = True
        if not progressed:
            break
    return result


def main() -> dict:
    source = Path(os.environ.get("TOOTH6_SOURCE_DB", str(DEFAULT_SOURCE)))
    project = Path(os.environ["TF_PROJECT"])
    output = Path(os.environ["TF_RESULTS"])
    if not source.is_file():
        report = {
            "stage": "tooth6_raw_source_audit",
            "status": "source_database_missing",
            "source_database_available": False,
            "expected_record_count": 5414,
            "target_fdi": list(FDI_CODES),
            "ready_for_training": False,
            "patient_data_uploaded": False,
        }
        (output / "tooth6_raw_audit_aggregate.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8",
        )
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        return report

    converter = CrownFDG(FDGConfig(resolution=128))
    rejection = Counter()
    candidates_by_fdi: dict[int, dict[int, list[tuple[int, int]]]] = {
        fdi: defaultdict(list) for fdi in FDI_CODES
    }
    raw_fdi_counts = Counter()
    missing_order = 0
    malformed_fdi = 0
    source_count = 0

    with Reader(str(source)) as reader:
        source_count = len(reader)
        schema = reader.get_meta("schema_version")
        for index in range(source_count):
            record = reader[index]
            fdi = get_fdi(record)
            if fdi is None:
                malformed_fdi += 1
                continue
            if fdi not in FDI_CODES:
                continue
            raw_fdi_counts[fdi] += 1
            group = get_source_group(record, index)
            if group is None:
                missing_order += 1
                rejection["missing_order_name"] += 1
                continue
            design = record.get("design_mesh")
            faces = np.asarray(design.get("faces", [])) if isinstance(design, dict) else np.empty((0, 3))
            candidates_by_fdi[fdi][group].append((index, int(len(faces))))

        # Quality-check candidates in a reproducible group order. Keep one
        # design per (order, FDI), and stop at 65 accepted originals per FDI.
        accepted_by_fdi: dict[int, list[dict]] = {fdi: [] for fdi in FDI_CODES}
        accepted_geometry = {fdi: set() for fdi in FDI_CODES}
        rng = np.random.default_rng(SEED)
        checked_by_fdi = Counter()
        for fdi in FDI_CODES:
            groups = list(candidates_by_fdi[fdi])
            rng.shuffle(groups)
            for group in groups:
                if len(accepted_by_fdi[fdi]) >= TARGET_PER_FDI:
                    break
                choices = sorted(
                    candidates_by_fdi[fdi][group],
                    key=lambda item: (-item[1], item[0]),
                )
                for raw_index, _ in choices:
                    if len(accepted_by_fdi[fdi]) >= TARGET_PER_FDI:
                        break
                    checked_by_fdi[fdi] += 1
                    try:
                        record = reader[raw_index]
                        metrics = validate_candidate(record, fdi, converter)
                        metrics["source_group"] = int(group)
                        metrics["raw_index"] = int(raw_index)
                        if metrics["geometry_hash"] in accepted_geometry[fdi]:
                            rejection["duplicate_geometry"] += 1
                            continue
                        accepted_geometry[fdi].add(metrics["geometry_hash"])
                        accepted_by_fdi[fdi].append(metrics)
                        break
                    except (ValueError, RuntimeError, TypeError, KeyError, IndexError) as exc:
                        reason = str(exc) if str(exc) in {
                            "target_fdi_mismatch", "missing_margin_line",
                            "missing_or_invalid_size", "scan_frame_unverified",
                            "frame_not_from_scan", "margin_error_over_0_25mm",
                        } else type(exc).__name__
                        rejection[reason] += 1

        selected_counts = {fdi: len(accepted_by_fdi[fdi]) for fdi in FDI_CODES}
        selected_all = [item for fdi in FDI_CODES for item in accepted_by_fdi[fdi]]

        # Split by order group, not by row. All teeth from one order stay together.
        val_groups = set()
        split_rng = np.random.default_rng(SEED + 1)
        for fdi in FDI_CODES:
            groups = sorted({item["source_group"] for item in accepted_by_fdi[fdi]})
            split_rng.shuffle(groups)
            if len(groups) >= 2:
                count = max(1, min(len(groups) - 1, round(len(groups) * .20)))
                val_groups.update(groups[:count])

        train_candidates = {
            fdi: [item for item in accepted_by_fdi[fdi]
                  if item["source_group"] not in val_groups]
            for fdi in FDI_CODES
        }
        val_candidates = [
            item for item in selected_all if item["source_group"] in val_groups
        ]
        train_selected = choose_balanced(train_candidates, TARGET_TRAIN_RECORDS)
        train_groups = {item["source_group"] for item in train_selected}
        val_selected_groups = {item["source_group"] for item in val_candidates}
        overlap = train_groups & val_selected_groups

        # Store only selected original cases in a new local LMDB. The original
        # 5,414-record source database is read-only and never modified.
        chosen = sorted(
            {item["raw_index"] for item in train_selected + val_candidates}
        )
        run_id = os.environ.get("GITHUB_RUN_ID", "local")
        run_dir = project / "outputs" / "training" / "tooth6" / f"raw-audit-{run_id}"
        run_dir.mkdir(parents=True, exist_ok=True)
        selected_db = run_dir / "tooth6_selected_raw.db"
        if selected_db.exists():
            raise FileExistsError(f"refusing to overwrite {selected_db}")
        subset_index = {raw_index: i for i, raw_index in enumerate(chosen)}
        manifest_by_index = {
            item["raw_index"]: {
                **item, "subset_index": subset_index[item["raw_index"]],
                "split": "train" if item in train_selected else "validation",
            }
            for item in train_selected + val_candidates
        }
        writer = Writer(str(selected_db), map_size_limit=8192)
        try:
            if schema is not None:
                writer.put_meta("schema_version", schema)
            writer.put_meta("source_count", source_count)
            writer.put_meta("filtered_count", len(chosen))
            writer.put_meta("filter_fdi", list(FDI_CODES))
            writer.put_meta("selection_method", "scan_frame_open_crown_margin_quality_v1")
            for raw_index in chosen:
                writer.put_sample(reader[raw_index])
        finally:
            writer.close()

    train_per_fdi = {
        str(fdi): sum(item["fdi"] == fdi for item in train_selected)
        for fdi in FDI_CODES
    }
    val_per_fdi = {
        str(fdi): sum(item["fdi"] == fdi for item in val_candidates)
        for fdi in FDI_CODES
    }
    mapping = defaultdict(Counter)
    for item in train_selected + val_candidates:
        mapping[item["fdi"]][f"{item['jaw']}:{item['target_position']}"] += 1

    ready = (
        len(train_selected) == TARGET_TRAIN_RECORDS
        and all(selected_counts[fdi] >= 2 for fdi in FDI_CODES)
        and all(train_per_fdi[str(fdi)] > 0 and val_per_fdi[str(fdi)] > 0 for fdi in FDI_CODES)
        and not overlap
    )
    manifest = {
        "schema": "tooth6_raw_selection_v1",
        "seed": SEED,
        "target_fdi": list(FDI_CODES),
        "source_database": str(source),
        "source_count": source_count,
        "selected_raw_database": str(selected_db),
        "train": [manifest_by_index[item["raw_index"]] for item in train_selected],
        "validation": [manifest_by_index[item["raw_index"]] for item in val_candidates],
        "train_groups": sorted(train_groups),
        "validation_groups": sorted(val_selected_groups),
        "ready_for_training": ready,
    }
    manifest_path = run_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    pointer = run_dir.parent / "current_raw_manifest_path.txt"
    temp_pointer = pointer.with_suffix(".tmp")
    temp_pointer.write_text(str(manifest_path) + "\n", encoding="utf-8")
    temp_pointer.replace(pointer)

    report = {
        "stage": "tooth6_raw_source_audit",
        "status": "ready" if ready else "insufficient_qualified_cases",
        "source_database_available": True,
        "source_records": source_count,
        "target_fdi": list(FDI_CODES),
        "raw_target_records": {str(k): int(raw_fdi_counts[k]) for k in FDI_CODES},
        "candidate_order_groups": {
            str(fdi): len(candidates_by_fdi[fdi]) for fdi in FDI_CODES
        },
        "quality_checked_records": {str(k): int(checked_by_fdi[k]) for k in FDI_CODES},
        "qualified_original_records": {str(k): int(selected_counts[k]) for k in FDI_CODES},
        "selected_training_records": len(train_selected),
        "training_records_per_fdi": train_per_fdi,
        "held_out_original_records": len(val_candidates),
        "validation_records_per_fdi": val_per_fdi,
        "training_source_groups": len(train_groups),
        "validation_source_groups": len(val_selected_groups),
        "train_validation_group_overlap": len(overlap),
        "fdi_frame_mappings": {str(k): dict(v) for k, v in mapping.items()},
        "rejections": dict(rejection),
        "malformed_fdi_records": malformed_fdi,
        "missing_order_name_records": missing_order,
        "ready_for_training": ready,
        "selected_raw_database": str(selected_db),
        "local_manifest": str(manifest_path),
        "patient_meshes_and_weights_uploaded": False,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "tooth6_raw_audit_aggregate.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), flush=True)
    return report


if __name__ == "__main__":
    main()
