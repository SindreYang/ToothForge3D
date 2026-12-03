"""Isolate FDG encode/decode, coordinates, offsets and intersection flags; no training."""
import hashlib
import json
import os
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from tests.compare_wide_fdg_checkpoints import write_mesh, read_checkpoint
from tests.molar6_fdg_data import AUG_RUN, load_molar6_case
from tests.run_wide_fdg_500 import MultiCaseExperiment, WideFDGModel, create_light_fdg_model


def main():
    project = Path(os.environ["TF_PROJECT"])
    runs = project / "outputs/regression/runs"
    source = runs / "47042744299-1/last_best_compare"
    comparison = json.loads((source / "comparison.json").read_text())
    assert comparison["complete"]
    out = Path(os.environ["TF_RESULTS"]) / "fdg_component_diagnosis"
    out.mkdir(parents=True, exist_ok=False)
    exp = MultiCaseExperiment(project, Path(os.environ["TF_DB"]), out)
    report = {"complete": False, "checkpoints": comparison["checkpoints"], "cases": []}
    def save():
        p = out / "diagnosis.json"
        t = p.with_suffix(".tmp")
        t.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
        t.replace(p)

    def scores(pred, truth):
        pred, truth = pred.bool(), truth.bool()
        tp = int((pred & truth).sum())
        return {"precision": tp / max(int(pred.sum()), 1),
                "recall": tp / max(int(truth.sum()), 1),
                "iou": tp / max(int((pred | truth).sum()), 1)}

    def decode(directory, name, record, offsets=None, logits=None):
        result = {}
        try:
            v, f = exp.converter.get_mesh(record, dual_offsets=offsets, intersected_logits=logits)
            v, f = torch.as_tensor(v).cuda(), torch.as_tensor(f).long().cuda()
            vn, fn = v.cpu().numpy(), f.cpu().numpy()
            write_mesh(directory, name, vn, fn)
            edges, counts = np.unique(np.sort(np.concatenate((fn[:, [0,1]], fn[:, [1,2]], fn[:, [2,0]])), axis=1), axis=0, return_counts=True)
            graph = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(len(vn), len(vn))).tocsr()
            components, labels = connected_components(graph, directed=False)
            boundary = edges[counts == 1]
            off_margin = 0
            if len(boundary):
                ep = v[torch.as_tensor(boundary, device=v.device)]
                pts = torch.cat((ep[:,0], ep[:,1], ep.mean(1)))
                margin = exp.batch["margin_line"][0].float()
                delta = margin.roll(-1,0) - margin
                norm = delta.square().sum(-1).clamp_min(1e-12)
                dist = []
                for part in pts.split(512):
                    diff = part[:,None] - margin[None]
                    t = ((diff * delta[None]).sum(-1) / norm[None]).clamp(0,1)
                    dist.append((diff-t[...,None]*delta[None]).square().sum(-1).amin(1).sqrt())
                off_margin = int((torch.cat(dist).reshape(3,-1).amax(0) > .3).sum())
            result.update(exported=True, vertices=len(vn), faces=len(fn), components=int(components),
                          largest_component_fraction=float(np.bincount(labels).max()/len(vn)),
                          boundary_edges=int(len(boundary)), nonmanifold_edges=int((counts>2).sum()),
                          off_margin_boundary_edges=off_margin)
            try:
                result.update(exp.converter.get_roundtrip_geometry(exp.ref_v, exp.ref_f, exp.sample["margin_line"].numpy(), v, f))
            except (ValueError, RuntimeError) as exc:
                if isinstance(exc, torch.cuda.OutOfMemoryError):
                    raise
                result["geometry_error"] = str(exc)
        except (ValueError, RuntimeError) as exc:
            if isinstance(exc, torch.cuda.OutOfMemoryError):
                raise
            result["error"] = str(exc)
            result.setdefault("exported", False)
        return result

    try:
        manifest = runs / AUG_RUN / "molar6/augmented_manifest.json"
        groups = defaultdict(list)
        for row in json.loads(manifest.read_text()):
            groups[row["group"]].append(row)
        digest = hashlib.sha256(manifest.read_bytes()).hexdigest()[:16]
        entries = []
        for gi, (_, rows) in enumerate(sorted(groups.items())):
            if rows[0]["split"] != "val":
                continue
            cache = project / "outputs/training/molar6_wide_fdg_cache_v2" / f"{digest}_{gi:03d}"
            if (cache / "repaired_source.npz").exists():
                cache = cache.with_name(cache.name + "_original")
            entry = torch.load(cache / "complete.pt", map_location="cpu", weights_only=True)["base"]
            full, = [r for r in rows if r["mode"] == "full"]
            assert entry["mode"] == "full" and entry["split"] == "holdout" and entry["fdi"] == full["fdi"] and entry["original_path"] == full["path"]
            entries.append(entry)
        assert len(entries) == 20
        sample = load_molar6_case(exp, entries[0])["sample"]
        base = create_light_fdg_model(image_dim=sample["view_features"].shape[-1], margin_points=sample["margin_line"].shape[0], config=exp.mc)
        model = WideFDGModel(base.condition_encoder, exp.mc).cuda().eval()
        del base
        # A: cached GT and independently re-encoded real crown; both use their original frame.
        with torch.no_grad():
            for entry in entries:
                name = f"{entry['fdi']}_{entry['group_index']:03d}"
                d = out / name
                d.mkdir()
                for p in (source / name).iterdir():
                    if p.name.startswith(("input_", "reference.", "coordinate_frame")):
                        shutil.copy2(p, d / p.name)
                case = load_molar6_case(exp, entry, evaluation=True)
                exp.activate(case)
                s = case["sample"]
                center, scale = exp.converter.get_condition_frame(s["margin_line"].numpy())
                frame = {"center_mm": center, "scale_mm": scale, "resolution": exp.mc.resolution}
                gt = {**frame, "coords": exp.gt, "dual_offsets": exp.offsets, "intersected": exp.flags}
                fresh = exp.converter.get_fdg(case["vertices"], case["faces"], s["margin_line"].numpy(), cut_closed=False)
                ids = exp.ids(torch.as_tensor(fresh["coords"], device="cuda").long())
                idx = exp.lookup[ids]
                common = idx >= 0
                hit = int(common.sum())
                frame_error = float(np.max(np.abs(np.asarray(center)-s["fdg_center_mm"].numpy())))
                row = {"directory": name, "fdi": entry["fdi"], "gt_cells": len(exp.gt),
                       "frame_center_max_error_mm": frame_error, "frame_scale_error_mm": abs(float(scale)-float(s["fdg_scale_mm"])),
                       "gt_offset_min": float(exp.offsets.min()), "gt_offset_max": float(exp.offsets.max()),
                       "gt_offsets_outside_model_range": int(((exp.offsets<-.5)|(exp.offsets>1.5)).sum()),
                       "fresh_cells": len(ids), "cache_fresh_coord_iou": hit/max(len(ids)+len(exp.gt)-hit,1)}
                if hit:
                    row["cache_fresh_offset_mae"] = float((torch.as_tensor(fresh["dual_offsets"],device="cuda")[common]-exp.offsets[idx[common]]).abs().mean())
                    row["cache_fresh_flag_agreement"] = float((torch.as_tensor(fresh["intersected"],device="cuda")[common].bool()==exp.flags[idx[common]].bool()).float().mean())
                row["A_cached"] = decode(d, "A_cached_GT", gt)
                row["A_fresh"] = decode(d, "A_fresh_GT", fresh)
                report["cases"].append(row)
                save()
                print(json.dumps({"event":"fdg_oracle", **row}, ensure_ascii=False), flush=True)

        for checkpoint in ("last", "best"):
            ck = comparison["checkpoints"][checkpoint]
            step, weights = read_checkpoint(Path(ck["path"]))
            assert step == ck["step"]
            model.load_state_dict(weights, strict=True)
            del weights
            model.eval()
            with torch.no_grad():
                for entry, row in zip(entries, report["cases"]):
                    d = out / row["directory"]
                    case = load_molar6_case(exp, entry, evaluation=True)
                    exp.activate(case)
                    center, scale = exp.converter.get_condition_frame(case["sample"]["margin_line"].numpy())
                    frame = {"center_mm": center, "scale_mm": scale, "resolution": exp.mc.resolution}
                    gt = {**frame, "coords": exp.gt, "dual_offsets": exp.offsets, "intersected": exp.flags}
                    cache = model.encode(exp.condition)
                    parts = [model.predict_at_coords(cache, part[None]) for part in exp.gt.split(8192)]
                    offset = torch.cat([p["dual_offsets"][0] for p in parts])
                    flags = torch.cat([p["intersected_logits"][0] for p in parts])
                    fine = torch.cat([p["fine_logits"][0] for p in parts])
                    coarse = cache["coarse_logits"][0].reshape(-1)
                    stride = exp.mc.resolution // exp.mc.coarse_resolution
                    pc = exp.gt // stride
                    n = exp.mc.coarse_resolution
                    coarse_idx = pc[:,0]*n*n+pc[:,1]*n+pc[:,2]
                    rec = {"epoch":ck["epoch"], "gt_coarse_recall":float((coarse[coarse_idx]>=0).float().mean()),
                           "gt_fine_recall":float((fine>=0).float().mean()), "gt_joint_recall":float(((coarse[coarse_idx]>=0)&(fine>=0)).float().mean()),
                           "gt_offset_mae_voxel":float((offset-exp.offsets).abs().mean()), "gt_offset_mae_mm":float((offset-exp.offsets).abs().mean())*float(scale)/exp.mc.resolution,
                           "gt_flag_scores":scores(flags>0,exp.flags)}
                    rec["B_offsets"] = decode(d, checkpoint+"_B_AI_offsets", gt, offsets=offset)
                    rec["C_flags"] = decode(d, checkpoint+"_C_AI_flags", gt, logits=flags)
                    rec["D_offsets_flags"] = decode(d, checkpoint+"_D_AI_offsets_flags", gt, offsets=offset, logits=flags)
                    pred = model.predict(exp.condition)[0]
                    if pred["valid"]:
                        hits = int((exp.lookup[exp.ids(pred["coords"])]>=0).sum())
                        count = len(pred["coords"])
                        rec["coords"] = {"precision":hits/max(count,1),"recall":hits/len(exp.gt),"iou":hits/max(len(exp.gt)+count-hits,1),"pred_cells":count}
                        rec["E_full"] = decode(d, checkpoint+"_E_full_AI", {**frame,"coords":pred["coords"]}, offsets=pred["dual_offsets"], logits=pred["intersected_logits"])
                    else:
                        rec["E_full"] = {"exported":False,"error":"no cells"}
                    # One-factor threshold sweep, preserving normal decoder and model caps.
                    sweeps = {}
                    for c,f in ((.3,.5),(.7,.5),(.5,.3),(.5,.7),(.3,.3)):
                        key = f"c{c}_f{f}"
                        try:
                            model.config.structure_threshold, model.config.fine_threshold = c,f
                            pp = model.predict(exp.condition)[0]
                            if not pp["valid"]:
                                sweeps[key] = {"exported":False,"error":"no cells"}
                                continue
                            hits = int((exp.lookup[exp.ids(pp["coords"])]>=0).sum())
                            count = len(pp["coords"])
                            sweeps[key] = {"iou":hits/max(len(exp.gt)+count-hits,1),"recall":hits/len(exp.gt),
                                           **decode(d, checkpoint+"_threshold_"+key, {**frame,"coords":pp["coords"]},offsets=pp["dual_offsets"],logits=pp["intersected_logits"])}
                        except (RuntimeError, ValueError) as exc:
                            if isinstance(exc,torch.cuda.OutOfMemoryError):
                                raise
                            sweeps[key] = {"exported":False,"error":str(exc)}
                        finally:
                            model.config.structure_threshold, model.config.fine_threshold = .5,.5
                    for threshold in (.3,.7):
                        # Shift logits so existing decoder's 0.5 cutoff implements requested flag cutoff.
                        if pred["valid"]:
                            shift = float(np.log(threshold/(1-threshold)))
                            sweeps[f"flag{threshold}"] = decode(d, checkpoint+f"_threshold_flag{threshold}", {**frame,"coords":pred["coords"]},
                                offsets=pred["dual_offsets"],logits=pred["intersected_logits"]-shift)
                    rec["thresholds"] = sweeps
                    row[checkpoint] = rec
                    save()
                    print(json.dumps({"event":"fdg_component_case","directory":row["directory"],"checkpoint":checkpoint,**rec},ensure_ascii=False),flush=True)

        def aggregate(items):
            result = {"cases":len(items),"exported":sum(bool(x.get("exported")) for x in items),
                      "topology_pass":sum(bool(x.get("topology_pass")) for x in items)}
            for k in ("components","nonmanifold_edges","boundary_edges","off_margin_boundary_edges","surface_p95_mm","margin_to_surface_max_mm","largest_component_fraction","iou","recall"):
                values = [x[k] for x in items if k in x]
                if values:
                    result[k+"_mean"] = float(np.mean(values))
                    result[k+"_n"] = len(values)
            return result
        summary = {k:aggregate([r[k] for r in report["cases"]]) for k in ("A_cached","A_fresh")}
        for ck in ("last","best"):
            rows = [r[ck] for r in report["cases"]]
            summary[ck] = {k:aggregate([r[k] for r in rows]) for k in ("B_offsets","C_flags","D_offsets_flags","E_full")}
            summary[ck]["prediction"] = {k:float(np.mean([r[k] for r in rows])) for k in ("gt_coarse_recall","gt_fine_recall","gt_joint_recall","gt_offset_mae_voxel","gt_offset_mae_mm")}
            summary[ck]["prediction"]["flag_scores"] = {k:float(np.mean([r["gt_flag_scores"][k] for r in rows])) for k in ("precision","recall","iou")}
            summary[ck]["prediction"]["coords"] = {k:float(np.mean([r["coords"][k] for r in rows if "coords" in r])) for k in ("precision","recall","iou")} if any("coords" in r for r in rows) else {}
            summary[ck]["thresholds"] = {k:aggregate([r["thresholds"][k] for r in rows if k in r["thresholds"]]) for k in rows[0]["thresholds"]}
        report["summary"] = summary
        report["complete"] = True
        save()
        print(json.dumps({"event":"fdg_diagnosis_complete","path":str(out),"summary":summary},ensure_ascii=False),flush=True)
    finally:
        save()


if __name__ == "__main__":
    main()
