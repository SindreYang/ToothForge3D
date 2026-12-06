"""Read-only comparison of B4-B best and final weights on fixed cases."""
import gc
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from tests.fit_v4_b3_guided import (
    get_paths, save_json, LatentGenerator, RESOLUTION,
    load_official_shape_model, DECODER_NAME, OfficialShapeVAE,
    patch_frozen_flex_gemm, get_batch, write_ply, metrics, evaluate, free_topology,
)
from tests.train_v4_bc50 import get_dataset


def summarize(items, expected):
    def avg(key):
        return float(np.mean([x[key] for x in items])) if items else None

    def recall(key):
        return float(np.mean([x["topology"][key]["recall"] for x in items])) if items else None

    return {
        "expected": expected,
        "cases": len(items),
        "continuous_cases": sum(x["largest_area_fraction"] >= .99 for x in items),
        "single_component": sum(x["components"] == 1 for x in items),
        "qualified_cases": sum(
            x["largest_area_fraction"] >= .99 and x["surface_p95_mm"] <= .15
            and x["margin_to_surface_max_mm"] <= .3
            and x["topology"]["128"]["recall"] >= .95
            and x["topology"]["256"]["recall"] >= .9
            and x["topology"]["quads"]["recall"] >= .85 for x in items
        ),
        "mean_largest_area_fraction": avg("largest_area_fraction"),
        "mean_surface_p95_mm": avg("surface_p95_mm"),
        "mean_margin_max_mm": avg("margin_to_surface_max_mm"),
        "mean_nonmanifold_edges": avg("nonmanifold_edges"),
        "mean_boundary_edges": avg("boundary_edges"),
        "mean_support_iou": avg("support_iou"),
        "mean_latent_normalized_mae": avg("latent_normalized_mae"),
        "recall_128": recall("128"),
        "recall_256": recall("256"),
        "recall_quads": recall("quads"),
        "mean_inference_ms": avg("inference_ms"),
    }


@torch.no_grad()
def main():
    assert torch.cuda.device_count() == 1 and "RTX 4090" in torch.cuda.get_device_name(0)
    torch.set_float32_matmul_precision("high")
    root, digest, rows, unique = get_paths()
    assert digest == "58647014ce10d0fa33fb1486cea7933b05b471996c126fc639345d27cfba2126"
    source = Path(os.environ["TF_PROJECT"]) / "outputs/regression/runs/v4-b4-multi-late-47542003802"
    out = Path(os.environ["TF_RESULTS"])
    out.mkdir(parents=True, exist_ok=True)
    original = json.loads((source / "report.json").read_text())
    assert original["complete"] and original["history"][-1]["epoch"] == 50
    held = [i for i, r in enumerate(rows) if r["split"] == "val" and r["slot"] == 0]
    train = [i for i, r in enumerate(rows) if r["split"] == "train" and r["slot"] == 0]
    assert len(held) == 20 and len(train) == 200
    # Fixed stratified sample of seen cases, never mix it with held-out results.
    rng = np.random.default_rng(20261206)
    seen = []
    for fdi in (16, 26, 36, 46):
        candidates = [i for i in train if int(rows[i]["fdi"]) == fdi]
        assert len(candidates) == 50
        seen.extend(int(i) for i in rng.choice(candidates, 5, replace=False))
    assert len(seen) == 20
    # Load only the selected conditions and required target cache entries.
    indices = held + seen
    selected = [rows[i] for i in indices]
    targets, conditions = get_dataset(root, selected, {r["cache_key"]: r for r in selected})
    stats = json.loads((root / "statistics.json").read_text())
    model = LatentGenerator().cuda().eval()
    point = model.condition_encoder.point_encoder
    original_forward = point.forward
    def fp32_points(x, p):
        with torch.autocast(device_type="cuda", enabled=False):
            return original_forward(x.float(), p.float())
    point.forward = fp32_points
    decoder = load_official_shape_model(DECODER_NAME, cache_dir=os.environ.get("HF_HOME")).cuda().eval().requires_grad_(False)
    decoder.set_resolution(RESOLUTION)
    # The compatibility helper includes a CUDA gradient self-test.
    with torch.enable_grad():
        patch_frozen_flex_gemm()
    vae = OfficialShapeVAE(torch.nn.Identity(), decoder)
    report = {"complete": False, "manifest_sha256": digest, "weights": {}, "errors": []}
    save_json(out / "summary.json", report)
    for name in ("best", "last"):
        path = source / (name + ".pt")
        state = torch.load(path, map_location="cpu", weights_only=False)
        contract = state["contract"]
        assert contract["arm"] == "late" and contract["manifest_sha256"] == digest
        assert contract["commit"] == "1e943f53ae3ad8f6f950840ecb5741334b5aacb8"
        assert contract["epochs"] == 50
        epoch = int(state["epoch"])
        if name == "last":
            assert epoch == 51 and state["next_step"] == 0
            epoch = 50
        mean = state["latent_mean"].cuda().float()
        std = state["latent_std"].cuda().float()
        assert torch.equal(mean.cpu(), torch.tensor(stats["mean"], dtype=torch.float32))
        assert torch.equal(std.cpu(), torch.tensor(stats["std"], dtype=torch.float32))
        model.load_state_dict(state["model"], strict=True)
        decoder.load_state_dict(state["decoder"], strict=True)
        del state
        gc.collect()
        torch.cuda.empty_cache()
        with path.open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        result = {"epoch": epoch, "sha256": sha}
        report["weights"][name] = result
        print("B4B_TEST_WEIGHT", name, epoch, sha, flush=True)
        for group, positions in (("held", range(20)), ("seen", range(20, 40))):
            items, errors = [], []
            torch.cuda.reset_peak_memory_stats()
            for pos in positions:
                row = selected[pos]
                folder = out / group / f"case_{pos % 20 + 1:02d}_FDI{row['fdi']}"
                folder.mkdir(parents=True, exist_ok=True)
                try:
                    batch, support, target, ts = get_batch(selected, conditions, targets, [pos])
                    t = ts[0]
                    torch.cuda.synchronize()
                    started = time.perf_counter()
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        logits, pred = model(batch)
                    c, z = model.get_sparse(logits, pred, mean, std)
                    dv, df = vae.decode_latent(c, z, resolution=RESOLUTION, center_mm=t["center_mm"], scale_mm=t["scale_mm"])
                    torch.cuda.synchronize()
                    inference_ms = (time.perf_counter() - started) * 1000
                    with np.load(row["target"], allow_pickle=False) as a:
                        v, f, margin = a["vertices"], a["faces"], a["margin_line"]
                        geom = evaluate(v, f, margin, dv, df)
                    topo = free_topology(model, decoder, logits, pred, mean, std, t)
                    item = {**geom, "topology": topo, **metrics(logits, pred, support, target, mean, std),
                            "fdi": int(row["fdi"]), "inference_ms": inference_ms}
                    write_ply(folder / (name + ".ply"), dv.cpu().numpy(), df.cpu().numpy())
                    if name == "best":
                        write_ply(folder / "reference.ply", v, f)
                        np.save(folder / "margin.npy", margin)
                    save_json(folder / (name + ".json"), item)
                    items.append(item)
                except Exception as e:
                    errors.append({"case": pos % 20 + 1, "type": type(e).__name__})
                    if isinstance(e, torch.cuda.OutOfMemoryError):
                        torch.cuda.empty_cache()
                print("B4B_TEST_PROGRESS", name, group, pos % 20 + 1, len(items), len(errors), flush=True)
            result[group] = {**summarize(items, 20), "errors": errors,
                             "peak_mib": torch.cuda.max_memory_allocated() / 2**20}
            report["errors"].extend(errors)
            save_json(out / "summary.json", report)
            print("B4B_TEST_RESULT", name, group, json.dumps(result[group], allow_nan=False), flush=True)
    report["complete"] = not report["errors"] and all(
        r[g]["cases"] == 20 for r in report["weights"].values() for g in ("held", "seen"))
    save_json(out / "summary.json", report)
    assert report["complete"], "inference audit incomplete"


if __name__ == "__main__":
    main()
