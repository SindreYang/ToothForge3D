"""Local-only raw mesh comparison using fixed holdout caches; never train."""
import hashlib
import json
import math
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from tests.molar6_fdg_data import AUG_RUN, load_molar6_case
from tests.run_wide_fdg_500 import MultiCaseExperiment, WideFDGModel, create_light_fdg_model

RUN = "46544530418"
BANK = 3640
FINAL = BANK * 500


def write_ply(path, points, faces=None):
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] not in (3, 6) or not np.isfinite(points).all():
        raise ValueError("invalid points")
    with path.open("w", encoding="ascii") as stream:
        stream.write("ply\nformat ascii 1.0\n")
        stream.write(f"element vertex {len(points)}\nproperty float x\nproperty float y\nproperty float z\n")
        if points.shape[1] == 6:
            stream.write("property float nx\nproperty float ny\nproperty float nz\n")
        if faces is not None:
            stream.write(f"element face {len(faces)}\nproperty list uchar int vertex_indices\n")
        stream.write("end_header\n")
        np.savetxt(stream, points, fmt="%.9g")
        if faces is not None:
            np.savetxt(stream, np.column_stack((np.full(len(faces), 3), faces)), fmt="%d")


def write_mesh(directory, name, vertices, faces):
    v, f = np.asarray(vertices, np.float32), np.asarray(faces, np.int64)
    if not len(v) or not len(f) or f.ndim != 2 or f.shape[1] != 3 or f.min() < 0 or f.max() >= len(v):
        raise ValueError("empty or invalid triangles")
    write_ply(directory / (name + ".ply"), v, f)
    # Raw PLY preserves topology; binary STL is for ordinary CAD viewers.
    tri = v[f]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)
    rec = np.zeros(len(f), dtype=[("normal", "<f4", (3,)), ("triangle", "<f4", (3, 3)), ("attr", "<u2")])
    rec["normal"], rec["triangle"] = n, tri
    with (directory / (name + ".stl")).open("wb") as stream:
        stream.write(b"ToothForge3D raw mesh".ljust(80, b" "))
        stream.write(np.asarray(len(f), dtype="<u4").tobytes())
        stream.write(rec.tobytes())


def read_checkpoint(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    step = int(state.get("step", state.get("curr_iter", -1)))
    weights = state.get("model", state.get("state_dict"))
    if not 0 < step <= FINAL or step % BANK or not isinstance(weights, dict):
        raise ValueError(f"invalid checkpoint: {path}")
    return step, weights


def main():
    project = Path(os.environ["TF_PROJECT"])
    runs = project / "outputs/regression/runs"
    history = sorted(runs.glob(RUN + "-*"))
    training = project / "outputs/training" / ("molar6-wide-fdg-aug500-" + RUN)
    out = Path(os.environ["TF_RESULTS"]) / "last_best_compare"
    out.mkdir(parents=True, exist_ok=False)
    exp = MultiCaseExperiment(project, Path(os.environ["TF_DB"]), out)
    report = {"complete": False, "training_run": RUN, "cases": [], "checkpoints": {}}
    def save():
        p = out / "comparison.json"
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        tmp.replace(p)
    try:
        candidates, scores = {}, {}
        for directory in history:
            for p in directory.glob("joint_*.pt"):
                step = int(p.stem.split("_")[-1])
                if 0 < step <= FINAL and step % BANK == 0:
                    candidates[step] = p
            p = directory / "single_case.json"
            if not p.is_file():
                continue
            for row in json.loads(p.read_text(encoding="utf-8")).get("results", []):
                if row.get("event") == "molar6_holdout_summary" and row.get("mode") == "full" and row.get("cases") == 20:
                    err = row.get("surface_p95_mm")
                    if err is not None and math.isfinite(float(err)):
                        scores[int(row["step"])] = (int(row["topology_pass_count"]), float(row["mean_iou"]), -float(err))
        last = training / "resume.pt"
        if not last.is_file():
            last = candidates.get(FINAL)
        if last is None:
            raise FileNotFoundError("final checkpoint not found")
        last_step, weights = read_checkpoint(last)
        del weights
        if last_step != FINAL:
            raise ValueError("last checkpoint is not epoch 500")
        candidates[FINAL] = last
        explicit = [d / "best.pt" for d in [training, *history] if (d / "best.pt").is_file()]
        if explicit:
            if len(explicit) != 1:
                raise ValueError("ambiguous best.pt provenance")
            best = explicit[0]
            best_step, weights = read_checkpoint(best)
            del weights
            policy = "explicit best.pt"
        else:
            eligible = set(candidates) & set(scores)
            if not eligible:
                raise RuntimeError("no scored historical checkpoints")
            best_step = max(eligible, key=lambda s: (*scores[s], s))
            best = candidates[best_step]
            policy = "available full-holdout checkpoint: max topology, max IoU, min P95"
        report["best_policy"] = policy
        report["scored_checkpoints"] = [{"step": s, "epoch": s // BANK, "topology": scores[s][0], "iou": scores[s][1], "p95_mm": -scores[s][2]} for s in sorted(set(candidates) & set(scores))]
        report["checkpoints"] = {k: {"path": str(p), "step": s, "epoch": s // BANK} for k, p, s in [("last", last, last_step), ("best", best, best_step)]}
        save()
        print(json.dumps({"event": "checkpoints_selected", **report["checkpoints"], "best_policy": policy}), flush=True)
        manifest = runs / AUG_RUN / "molar6/augmented_manifest.json"
        groups = defaultdict(list)
        for row in json.loads(manifest.read_text(encoding="utf-8")):
            groups[row["group"]].append(row)
        digest = hashlib.sha256(manifest.read_bytes()).hexdigest()[:16]
        entries = []
        for gi, (_, rows) in enumerate(sorted(groups.items())):
            if rows[0]["split"] != "val":
                continue
            full, = [r for r in rows if r["mode"] == "full"]
            cache = project / "outputs/training/molar6_wide_fdg_cache_v2" / f"{digest}_{gi:03d}"
            if (cache / "repaired_source.npz").exists():
                cache = cache.with_name(cache.name + "_original")
            entry = torch.load(cache / "complete.pt", map_location="cpu", weights_only=True)["base"]
            if entry["mode"] != "full" or entry["split"] != "holdout" or entry["fdi"] != full["fdi"] or entry["original_path"] != full["path"]:
                raise ValueError("cache mismatch")
            entries.append((entry, full, rows))
        if len(entries) != 20 or any(sum(e[0]["fdi"] == f for e in entries) != 5 for f in (16, 26, 36, 46)):
            raise ValueError("unexpected holdout split")
        sample = load_molar6_case(exp, entries[0][0])["sample"]
        base = create_light_fdg_model(image_dim=sample["view_features"].shape[-1], margin_points=sample["margin_line"].shape[0], config=exp.mc)
        model = WideFDGModel(base.condition_encoder, exp.mc).cuda().eval()
        del base
        for entry, full, rows in entries:
            case = load_molar6_case(exp, entry, evaluation=True)
            d = out / f"{entry['fdi']}_{entry['group_index']:03d}"
            d.mkdir()
            with np.load(full["adapted"], allow_pickle=False) as a:
                scan, margin = a["scan"].copy(), a["margin"].copy()
            if not np.array_equal(margin, case["sample"]["margin_line"].numpy()):
                raise ValueError("margin cache mismatch")
            write_ply(d / "input_scan.ply", scan)
            write_ply(d / "input_margin.ply", margin)
            np.savetxt(d / "input_margin.csv", margin, delimiter=",", header="x,y,z", comments="")
            write_ply(d / "input_sampled_4096.ply", case["sample"]["jaw_points"].numpy())
            for prep in (r for r in rows if r["mode"] == "preparation_only"):
                with np.load(prep["adapted"], allow_pickle=False) as a:
                    if len(a["scan"]):
                        write_ply(d / "input_preparation.ply", a["scan"])
            with np.load(entry["original_path"], allow_pickle=False) as a:
                np.savez_compressed(d / "coordinate_frame.npz", center=a["center"], world_to_local=a["world_to_local"])
            write_mesh(d, "reference", case["vertices"], case["faces"])
            exp.activate(case)
            torch.save({k:v.detach().cpu() for k,v in exp.condition.items()}, d / "model_input.pt")
            report["cases"].append({"fdi": entry["fdi"], "group_index": entry["group_index"], "directory": d.name})
        save()
        for name, path, expected in [("last", last, last_step), ("best", best, best_step)]:
            step, weights = read_checkpoint(path)
            if step != expected:
                raise ValueError("checkpoint step mismatch")
            model.load_state_dict(weights, strict=True)
            del weights
            model.eval()
            for (entry, _, _), row in zip(entries, report["cases"]):
                d = out / row["directory"]
                try:
                    with torch.inference_mode():
                        case = load_molar6_case(exp, entry, evaluation=True)
                        exp.activate(case)
                        pred = model.predict(exp.condition)[0]
                        if not pred["valid"]:
                            raise ValueError("no predicted cells")
                        center, scale = exp.converter.get_condition_frame(case["sample"]["margin_line"].numpy())
                        v, f = exp.converter.get_mesh({"coords": pred["coords"], "center_mm": center, "scale_mm": scale, "resolution": exp.mc.resolution}, dual_offsets=pred["dual_offsets"], intersected_logits=pred["intersected_logits"])
                        v, f = torch.as_tensor(v).cpu().numpy(), torch.as_tensor(f).cpu().numpy()
                        write_mesh(d, name, v, f)
                        hits = int((exp.lookup[exp.ids(pred["coords"])] >= 0).sum())
                        row[name] = {"vertices": len(v), "faces": len(f), "iou": hits / max(len(exp.gt) + len(pred["coords"]) - hits, 1), "epoch": step // BANK, "exported": True}
                except (ValueError, RuntimeError) as exc:
                    if isinstance(exc, torch.cuda.OutOfMemoryError):
                        raise
                    row[name] = {"exported": False, "error": str(exc)}
                save()
                print(json.dumps({"event": "compare_case", "fdi": row["fdi"], "group_index": row["group_index"], "checkpoint": name, **row[name]}), flush=True)
        report["complete"] = all(row.get(name, {}).get("exported") for row in report["cases"] for name in ("last", "best"))
        print(json.dumps({"event": "compare_complete", "path": str(out), "complete": report["complete"], "last": sum(r.get("last", {}).get("exported", False) for r in report["cases"]), "best": sum(r.get("best", {}).get("exported", False) for r in report["cases"])}), flush=True)
        if not report["complete"]:
            raise RuntimeError("raw mesh exports failed")
    finally:
        save()


if __name__ == "__main__":
    main()
