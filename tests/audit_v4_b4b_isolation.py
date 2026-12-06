"""Read-only factorial isolation of support, latent and decoder on the same held-out crowns."""
import gc
import json
import os
import time
from pathlib import Path
import numpy as np
import torch
from tests.eval_v4_b4b_weights import summarize
from tests.fit_v4_b3_guided import (
    get_paths, save_json, LatentGenerator, RESOLUTION, load_official_shape_model,
    DECODER_NAME, OfficialShapeVAE, get_batch, write_ply, metrics, evaluate, free_topology,
)
from tests.train_v4_bc50 import get_dataset

@torch.no_grad()
def main():
    assert torch.cuda.device_count() == 1 and "RTX 4090" in torch.cuda.get_device_name(0)
    torch.set_float32_matmul_precision("high")
    root, digest, rows, unique = get_paths()
    assert digest == "58647014ce10d0fa33fb1486cea7933b05b471996c126fc639345d27cfba2126"
    project = Path(os.environ["TF_PROJECT"])
    source = project / "outputs/regression/runs/v4-b4-multi-late-47542003802"
    out = Path(os.environ["TF_RESULTS"])
    out.mkdir(parents=True, exist_ok=True)
    selected = [r for r in rows if r["split"] == "val" and r["slot"] == 0]
    assert len(selected) == 20
    targets, conditions = get_dataset(root, selected, {r["cache_key"]: r for r in selected})
    stats = json.loads((root / "statistics.json").read_text())
    model = LatentGenerator().cuda().eval()
    point = model.condition_encoder.point_encoder
    original = point.forward
    def fp32_points(x, p):
        with torch.autocast(device_type="cuda", enabled=False):
            return original(x.float(), p.float())
    point.forward = fp32_points
    decoder = load_official_shape_model(DECODER_NAME, cache_dir=os.environ.get("HF_HOME")).cuda().eval().requires_grad_(False)
    decoder.set_resolution(RESOLUTION)
    vae = OfficialShapeVAE(torch.nn.Identity(), decoder)
    mean = torch.tensor(stats["mean"], device="cuda", dtype=torch.float32)
    std = torch.tensor(stats["std"], device="cuda", dtype=torch.float32)
    report = {"complete": False, "manifest_sha256": digest, "results": {},
              "D3_policy": "GT raw latent on matched predicted sites; generator latent on false-positive sites. D3_tp removes false-positive sites."}
    save_json(out / "summary.json", report)
    def run(label, mode):
        items, errors = [], []
        for pos, row in enumerate(selected):
            folder = out / f"case_{pos+1:02d}_FDI{row['fdi']}"
            folder.mkdir(parents=True, exist_ok=True)
            try:
                batch, support, target, ts = get_batch(selected, conditions, targets, [pos])
                t = ts[0]
                gt_logits = torch.where(support, 20., -20.)
                gt_latent = (target - mean) / std
                if mode == "oracle":
                    logits, pred = gt_logits, gt_latent
                else:
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        logits, pred = model(batch)
                    if mode == "gt_support":
                        logits = gt_logits
                    elif mode in ("hybrid", "tp_only"):
                        pred = torch.where(support.unsqueeze(-1), gt_latent, pred.float())
                        if mode == "tp_only":
                            logits = torch.where((logits > 0) & support, 20., -20.)
                torch.cuda.synchronize()
                start = time.perf_counter()
                c, z = model.get_sparse(logits, pred, mean, std)
                dv, df = vae.decode_latent(c, z, resolution=RESOLUTION, center_mm=t["center_mm"], scale_mm=t["scale_mm"])
                torch.cuda.synchronize()
                ms = (time.perf_counter() - start) * 1000
                with np.load(row["target"], allow_pickle=False) as a:
                    v, f, margin = a["vertices"], a["faces"], a["margin_line"]
                    geom = evaluate(v, f, margin, dv, df)
                topology = free_topology(model, decoder, logits, pred, mean, std, t)
                item = {**geom, "topology": topology, **metrics(logits, pred, support, target, mean, std), "inference_ms": ms}
                write_ply(folder / (label + ".ply"), dv.cpu().numpy(), df.cpu().numpy())
                if label == "D0_official":
                    write_ply(folder / "reference.ply", v, f)
                save_json(folder / (label + ".json"), item)
                items.append(item)
            except Exception as e:
                errors.append({"case": pos+1, "type": type(e).__name__})
                if isinstance(e, torch.cuda.OutOfMemoryError):
                    torch.cuda.empty_cache()
        result = {**summarize(items, 20), "errors": errors}
        report["results"][label] = result
        save_json(out / "summary.json", report)
        print("B4_ISOLATE", label, json.dumps(result, allow_nan=False), flush=True)
    # Official pretrained decoder provides the reference reconstruction ceiling.
    run("D0_official", "oracle")
    for weight in ("best", "last"):
        state = torch.load(source / (weight + ".pt"), map_location="cpu", weights_only=False)
        contract = state["contract"]
        assert contract["arm"] == "late" and contract["manifest_sha256"] == digest
        assert contract["commit"] == "1e943f53ae3ad8f6f950840ecb5741334b5aacb8"
        assert torch.equal(state["latent_mean"], mean.cpu()) and torch.equal(state["latent_std"], std.cpu())
        epoch = int(state["epoch"])
        if weight == "last":
            assert epoch == 51 and state["next_step"] == 0
            epoch = 50
        model.load_state_dict(state["model"], strict=True)
        decoder.load_state_dict(state["decoder"], strict=True)
        del state
        gc.collect()
        torch.cuda.empty_cache()
        print("B4_ISOLATE_WEIGHT", weight, epoch, flush=True)
        for label, mode in (("D1_gt_both", "oracle"), ("D2_gt_support", "gt_support"),
                            ("D3_hybrid", "hybrid"), ("D3_tp_only", "tp_only"), ("D4_free", "free")):
            run(weight + "_" + label, mode)
    report["complete"] = len(report["results"]) == 11 and all(v["cases"] == 20 and not v["errors"] for v in report["results"].values())
    save_json(out / "summary.json", report)
    assert report["complete"], "incomplete isolation audit"

if __name__ == "__main__":
    main()
