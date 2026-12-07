"""Native TRELLIS.2 shape SC-VAE from-scratch training.

Use the upstream trainer and renderer without reimplementing its losses.
This is a stage-A reconstruction gate, NOT conditional crown generation.
"""
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from tests.prepare_v4_full50_cache import get_paths

REVISION = "75fbf0183001ed9876c8dbb35de6b68552ee08bd"
EXPECTED_LOSSES = {
    "loss", "direct/intersected", "direct/vertice",
    "bce_sub0", "bce_sub1", "bce_sub2", "bce_sub3",
    "render/mask", "render/depth", "render/normal/l1",
    "render/normal/ssim", "render/normal/lpips", "kl",
}


class CrownNativeDataset(Dataset):
    """Adapt existing open crown FDG cache to the upstream dataset protocol."""
    def __init__(self, root, rows):
        from trellis2.datasets.flexi_dual_grid import FlexiDualGridDataset
        self.root = root
        self.rows = rows
        self.value_range = (0, 1)
        self.collate_fn = FlexiDualGridDataset.collate_fn
        counts = {}
        for row in rows:
            key = row["cache_key"]
            if key not in counts:
                with np.load(root / (key + ".npz"), allow_pickle=False) as data:
                    counts[key] = len(data["coords"])
        self.loads = [counts[r["cache_key"]] for r in rows]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        from trellis2.modules.sparse import SparseTensor
        from trellis2.representations import Mesh
        row = self.rows[index]
        with np.load(self.root / (row["cache_key"] + ".npz"), allow_pickle=False) as data:
            xyz = torch.as_tensor(data["coords"], dtype=torch.int32)
            offsets = torch.as_tensor(data["dual_offsets"], dtype=torch.float32)
            flags = torch.as_tensor(data["intersected"], dtype=torch.bool)
            center = torch.as_tensor(data["center_mm"], dtype=torch.float32)
            scale = float(data["scale_mm"])
        assert len(xyz) and xyz.shape == offsets.shape == flags.shape
        assert torch.isfinite(offsets).all() and ((xyz >= 0) & (xyz < 256)).all()
        assert scale > 0
        with np.load(row["target"], allow_pickle=False) as data:
            v = (torch.as_tensor(data["vertices"], dtype=torch.float32) - center) / scale
            f = torch.as_tensor(data["faces"], dtype=torch.long)
        assert torch.isfinite(v).all() and v.abs().max() <= .5001
        assert len(f) and int(f.min()) >= 0 and int(f.max()) < len(v)
        sparse = SparseTensor(offsets.contiguous(), torch.cat((torch.zeros_like(xyz[:, :1]), xyz), 1).contiguous())
        return {"vertices": sparse, "intersected": sparse.replace(flags.contiguous()),
                "mesh": [Mesh(vertices=v, faces=f)]}


def main():
    from trellis2.trainers.vae.shape_vae import ShapeVaeTrainer
    from trellis2.utils.data_utils import recursive_to_device
    from trellis2.modules.sparse import SparseTensor

    assert torch.cuda.device_count() == 1 and "RTX 4090" in torch.cuda.get_device_name(0)
    random.seed(20261206)
    np.random.seed(20261206)
    torch.manual_seed(20261206)
    torch.cuda.manual_seed_all(20261206)
    root, digest, rows, _ = get_paths()
    inventory = json.loads((root / "inventory.json").read_text())
    assert inventory["complete"] and not inventory["errors"] and inventory["manifest_sha256"] == digest
    assert inventory["resolution"] == 256
    train = CrownNativeDataset(root, [r for r in rows if r["split"] == "train"])
    held = CrownNativeDataset(root, [r for r in rows if r["split"] == "val" and r["slot"] == 0])
    assert len(train) == 3640 and len(held) == 20
    output = Path(os.environ["TF_RESULTS"])
    output.mkdir(parents=True, exist_ok=True)
    resume_step = int(os.environ.get("TF_RESUME_STEP", "0"))
    previous_report = None
    if resume_step:
        report_path = output / "report.json"
        previous_report = json.loads(report_path.read_text())
        assert previous_report["revision"] == REVISION
        assert previous_report["manifest_sha256"] == digest
        assert previous_report["initialization"] == "random"
        assert previous_report["epochs"] == 50 and previous_report["steps_per_epoch"] == 455
        assert previous_report["batch"] == 8 and previous_report["batch_split"] == 8
        assert previous_report["optimizer_memory"] == "fused AdamW; CPU moment offload between updates"
        assert previous_report["step"] >= resume_step
        # A complete native checkpoint contains both models, both EMA models and misc.
        suffix = f"step{resume_step:07d}.pt"
        required = [f"{name}_{suffix}" for name in ("encoder", "decoder", "encoder_ema0.9999", "decoder_ema0.9999", "misc")]
        for name in required:
            p = output / "ckpts" / name
            assert p.is_file() and p.stat().st_size > 0, f"Missing checkpoint: {name}"
        backup = output / f"report_before_resume_{os.environ.get('GITHUB_RUN_ID', 'local')}_{os.environ.get('GITHUB_RUN_ATTEMPT', '1')}.json"
        assert not backup.exists()
        backup.write_text(report_path.read_text())
    else:
        assert not (output / "report.json").exists(), "Existing run: explicit resume required"
    config = json.loads((Path(os.environ["TF_OFFICIAL_ROOT"]) / "configs/scvae/shape_vae_next_dc_f16c32_fp16.json").read_text())
    assert config["trainer"]["name"] == "ShapeVaeTrainer"
    from trellis2 import models as native_models
    models = {
        name: getattr(native_models, spec["name"])(**spec["args"]).cuda().train()
        for name, spec in config["models"].items()
    }
    models["decoder"].set_resolution(256)
    for model in models.values():
        for block in model.modules():
            if hasattr(block, "use_checkpoint"):
                block.use_checkpoint = True
    assert all(p.requires_grad for model in models.values() for p in model.parameters())
    args = dict(config["trainer"]["args"])
    # Effective batch 8, microbatch 1: memory-only preflight adjustment.
    # Do NOT change upstream objective weights, camera or 1024 render resolution.
    args.update(max_steps=50 * 455, batch_size_per_gpu=8, batch_split=8, prefetch_data=False)
    # Fused AdamW avoids the full-size foreach sqrt allocation.
    args["optimizer"]["args"].update(fused=True, foreach=False)
    if resume_step:
        assert previous_report["loss_weights"] == {k: v for k, v in args.items() if k.startswith("lambda_")}
        assert previous_report["trainable"] == {name: sum(p.numel() for p in model.parameters()) for name, model in models.items()}
    trainer = ShapeVaeTrainer(models, train, output_dir=str(output),
                              load_dir=str(output) if resume_step else None,
                              step=resume_step if resume_step else None, **args)
    assert trainer.step == resume_step
    # Offload FP32 Adam moments between updates; preserve native AdamW math.
    def restore_moments(optimizer, _args, _kwargs):
        for param, state in optimizer.state.items():
            for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                value = state.get(key)
                if value is not None and value.device != param.device:
                    state[key] = value.to(param.device)
    def offload_moments(optimizer, _args, _kwargs):
        for state in optimizer.state.values():
            for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                value = state.get(key)
                if value is not None and value.is_cuda:
                    state[key] = value.cpu()
    # Native load_state_dict moves moments to GPU; offload before first forward.
    offload_moments(trainer.optimizer, (), {})
    trainer.optimizer.register_step_pre_hook(restore_moments)
    trainer.optimizer.register_step_post_hook(offload_moments)
    heads = {f"{name}.{key}": p for name, model in models.items()
             for key, p in model.named_parameters()
             if (name == "encoder" and key == "to_latent.weight")
             or (name == "decoder" and key.endswith("to_subdiv.weight"))}
    assert len(heads) == 5, tuple(heads)
    report = {"revision": REVISION, "manifest_sha256": digest, "phase": "training", "initialization": "random", "epochs": 50, "steps_per_epoch": 455,
              "train_conditions": len(train), "validation_cases": len(held),
              "trainable": {name: sum(p.numel() for p in model.parameters()) for name, model in models.items()},
              "batch": 8, "batch_split": 8, "render_resolution": 1024,
              "optimizer_memory": "fused AdamW; CPU moment offload between updates",
              "loss_weights": {k: v for k, v in args.items() if k.startswith("lambda_")}}
    if resume_step:
        assert trainer.optimizer.state, "Missing AdamW optimizer state"
        assert all("exp_avg" in state and "exp_avg_sq" in state
                   for state in trainer.optimizer.state.values())
        sampler = trainer.data_sampler.state_dict()
        assert sampler["epoch"] * len(train) + sampler["idx"] == resume_step * 8, sampler
        report.update(resume_from_step=resume_step, step=resume_step,
                      epoch=(resume_step-1)//455+1, previous_observed_step=previous_report["step"],
                      sampler=sampler, rng_restored=False)
        rng_file = output / "ckpts" / f"rng_step{resume_step:07d}.pt"
        if rng_file.is_file():
            rng = torch.load(rng_file, map_location="cpu", weights_only=False)
            random.setstate(rng["python"])
            np.random.set_state(rng["numpy"])
            torch.set_rng_state(rng["torch"])
            torch.cuda.set_rng_state(rng["cuda"])
            report["rng_restored"] = True
        print("NATIVE_RESUME_OK", json.dumps(report), flush=True)
    def save():
        tmp = output / "report.json.tmp"
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False))
        tmp.replace(output / "report.json")
    save()
    print("NATIVE_SETUP", json.dumps(report), flush=True)
    # 使用官方训练器、采样器、优化器及完整损失；只自定义运行日志与验收。
    import time
    started = time.monotonic()
    before = {name: p.detach().clone() for name, p in heads.items()}
    updated = set()
    for step in range(resume_step + 1, args["max_steps"] + 1):
        batch = trainer.load_data()
        log = trainer.run_step(batch)
        del batch
        trainer.step = step
        losses = {k: float(v) for k, v in log["loss"].items()}
        assert EXPECTED_LOSSES <= losses.keys(), losses.keys()
        if not all(np.isfinite(v) for v in losses.values()):
            raise RuntimeError("Nonfinite native training loss")
        if len(updated) < len(heads):
            updated.update(k for k, p in heads.items()
                           if bool((p.detach() != before[k]).any()))
            if len(updated) == len(heads):
                print("NATIVE_PARAMETER_UPDATE_OK", sorted(updated), flush=True)
                before.clear()
            elif step >= resume_step + 32:
                raise RuntimeError("Not all monitored heads updated: " + str(sorted(updated)))
        if step == resume_step + 1 or step % 20 == 0:
            report.update(step=step, epoch=(step-1)//455+1, losses=losses,
                          updated_heads=sorted(updated),
                          peak_mib=torch.cuda.max_memory_allocated()/1024**2,
                          elapsed_seconds=time.monotonic()-started)
            save()
            print("NATIVE_PROGRESS", json.dumps(report), flush=True)
        if step == 1 or step % 455 == 0:
            trainer.save(non_blocking=False)
            rng_path = output / "ckpts" / f"rng_step{step:07d}.pt"
            rng_tmp = rng_path.with_suffix(".tmp")
            torch.save(dict(python=random.getstate(), numpy=np.random.get_state(),
                            torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state()), rng_tmp)
            rng_tmp.replace(rng_path)
            print("NATIVE_CHECKPOINT", step, flush=True)
        if step % (5*455) == 0 or step == args["max_steps"]:
            results = []
            with torch.no_grad():
                for model in models.values():
                    model.eval()
                for i in range(len(held)):
                    try:
                        item = recursive_to_device(held[i], "cuda")
                        z = models["encoder"](item["vertices"], item["intersected"])
                        mesh = models["decoder"](SparseTensor(z.feats.contiguous(), z.coords.contiguous()))[0]
                        results.append({"case": i+1, "vertices": len(mesh.vertices),
                                        "faces": len(mesh.faces),
                                        "finite": bool(torch.isfinite(mesh.vertices).all())})
                    except (RuntimeError, ValueError, IndexError) as exc:
                        results.append({"case": i+1, "error": type(exc).__name__})
                for model in models.values():
                    model.train()
            report["reconstruction_validation"] = results
            save()
            print("NATIVE_VALIDATION", step, json.dumps(results), flush=True)
    report["phase"] = "training_complete"
    save()
    print("NATIVE_TRAINING_COMPLETE", json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
