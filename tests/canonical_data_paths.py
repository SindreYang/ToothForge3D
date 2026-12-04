"""Resolve the transferred 220-case bundle without depending on source-machine paths."""
from pathlib import Path
import json

from tests.molar6_fdg_data import AUG_RUN, ORIGINAL_RUN


def get_manifest_path(project):
    project = Path(project)
    candidates = (
        project / "datasets" / "augmented_manifest.json",
        project / "outputs" / "regression" / "runs" / AUG_RUN / "molar6" / "augmented_manifest.json",
    )
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError("Missing augmented_manifest.json in datasets or original run directory")


def get_source_index_map(source):
    """Map original 5631-database indices to the compact transferred 220-row LMDB."""
    source = Path(source)
    sidecar = source.with_suffix(".json")
    if not sidecar.is_file():
        return {}
    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    rows = payload.get("records", [])
    mapping = {int(row["source_index"]): int(row["index"]) for row in rows}
    if len(mapping) != len(rows) or len(set(mapping.values())) != len(rows):
        raise ValueError(f"Invalid source-index map in {sidecar}")
    expected = payload.get("selected_count")
    if expected is not None and len(mapping) != int(expected):
        raise ValueError(f"Source-index map count mismatch: {len(mapping)} != {expected}")
    return mapping


def resolve_db_index(source_index, mapping):
    source_index = int(source_index)
    if not mapping:
        return source_index
    try:
        return mapping[source_index]
    except KeyError as exc:
        raise KeyError(f"Source index {source_index} is absent from the transferred LMDB map") from exc


def resolve_project_path(project, value):
    project = Path(project)
    path = Path(value)
    if path.is_file():
        return path
    text = str(path)
    for prefix in (
        "/home/sindre/project/ToothForge3D/",
        "/home/yx/code/ToothForge3D/",
    ):
        if text.startswith(prefix):
            candidate = project / text[len(prefix):]
            if candidate.is_file():
                return candidate
    return path


def get_adapted_case_path(project, row, mapping):
    """Prefer the row-specific condition if present; otherwise use the transferred 220 adapted inputs."""
    candidate = resolve_project_path(project, row.get("adapted", ""))
    if candidate.is_file():
        return candidate
    from tests.molar6_fdg_data import ORIGINAL_RUN
    index = resolve_db_index(row["source_index"], mapping)
    fallback = Path(project) / "outputs" / "regression" / "runs" / ORIGINAL_RUN / "molar6" / "adapted" / f"{index:03d}.npz"
    if not fallback.is_file():
        raise FileNotFoundError(f"Missing adapted input for source index {row['source_index']}: {fallback}")
    return fallback
