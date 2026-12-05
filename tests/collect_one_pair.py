"""Collect one matched raw output pair and twenty original crowns, locally only."""
import json
import os
import shutil
from pathlib import Path


def main():
    project = Path(os.environ["TF_PROJECT"])
    source = project / "outputs/regression/runs/47042744299-1/last_best_compare"
    report = json.loads((source / "comparison.json").read_text(encoding="utf-8"))
    assert report["complete"] and len(report["cases"]) == 20
    selected = next(r for r in report["cases"] if r["directory"] == "26_211")
    assert selected["last"]["exported"] and selected["best"]["exported"]
    target = Path(os.environ["TF_RESULTS"]) / "one_pair_20_references"
    target.mkdir(parents=True, exist_ok=False)
    for row in report["cases"]:
        src = source / row["directory"]
        shutil.copy2(src / "reference.stl", target / ("reference_" + row["directory"] + ".stl"))
    for file in ("last.stl", "best.stl", "input_scan.ply", "input_margin.ply", "input_margin.csv", "input_preparation.ply", "input_sampled_4096.ply", "coordinate_frame.npz", "model_input.pt"):
        src = source / selected["directory"] / file
        if src.is_file():
            shutil.copy2(src, target / file)
        elif file != "input_preparation.ply":
            raise FileNotFoundError(src)
    assert len(list(target.glob("reference_*.stl"))) == 20
    assert len(list(target.glob("*.stl"))) == 22
    manifest = {"complete": True, "directory": str(target), "selected": selected, "checkpoints": report["checkpoints"], "reference_count": 20, "last_count": 1, "best_count": 1, "source": str(source), "files": sorted(p.name for p in target.iterdir())}
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"event": "one_pair_complete", **manifest}, ensure_ascii=False), flush=True)
