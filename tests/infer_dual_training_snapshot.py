"""只读推理：相同20个独立病例，分别导出条件生成和原生VAE自由重建。
使用L40S剩余显存，逐例、逐模型推理，不修改训练文件。
"""
import gc
import json
import os
from pathlib import Path
import numpy as np
import torch

from tests.prepare_v4_full50_cache import get_paths, save_json
from tests.train_v4_bc50 import get_dataset, get_batch
from tests.audit_trellis_shape_vae import write_ply
from src.v4_latent import LatentGenerator, RESOLUTION
from src.trellis_shape_vae import OfficialShapeVAE
from trellis2 import models as native_models
from trellis2.modules.sparse import SparseTensor


def main():
    assert torch.cuda.device_count() == 1 and "L40S" in torch.cuda.get_device_name(0)
    # 限制本进程显存；任何异常立即退出，禁止占满训练显卡。
    torch.cuda.set_per_process_memory_fraction(0.15, 0)
    def guard():
        free, total = torch.cuda.mem_get_info()
        assert free >= 8 * 1024**3, "Insufficient remaining GPU memory; do not disturb training"
    guard()
    root, digest, rows, _ = get_paths()
    held = [r for r in rows if r["split"] == "val" and r["slot"] == 0]
    assert len(held) == 20
    base = Path(os.environ["TF_PROJECT"]) / "outputs/regression/runs"
    out = Path(os.environ["TF_RESULTS"])
    out.mkdir(parents=True, exist_ok=False)
    config = json.loads((Path(os.environ["TF_OFFICIAL_ROOT"]) / "configs/scvae/shape_vae_next_dc_f16c32_fp16.json").read_text())
    def build(name, weights):
        spec = config["models"][name]
        model = getattr(native_models, spec["name"])(**spec["args"])
        model.load_state_dict(weights, strict=True)
        return model.cuda().eval()
    def load(path):
        return torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    report = {"manifest_sha256": digest, "cases": 20, "complete": False, "models": {}, "errors": []}
    def save():
        save_json(out / "summary.json", report)
    for row in held:
        folder = out / f'case_{int(row["source_index"])}_FDI{row["fdi"]}'
        folder.mkdir()
        with np.load(row["target"], allow_pickle=False) as a:
            write_ply(folder/"reference.ply", a["vertices"], a["faces"])
            np.save(folder/"margin.npy", a["margin_line"])
    save()
    # B4-C：原子替换的last.pt，读取本地训练权重，不下载微软权重。
    state = load(base/"v4-b4-full-vae50-47542104357"/"last.pt")
    assert state["contract"]["manifest_sha256"] == digest and state["contract"]["arm"] == "full_vae"
    report["models"]["B4-C"] = {"epoch":int(state["epoch"]), "next_step":int(state["next_step"]), "mode":"conditional_generation", "saved":0}
    model = LatentGenerator()
    model.load_state_dict(state["model"], strict=True)
    model = model.cuda().eval()
    point = model.condition_encoder.point_encoder
    original = point.forward
    def fp32_points(x,p):
        with torch.autocast(device_type="cuda",enabled=False):
            return original(x.float(),p.float())
    point.forward = fp32_points
    decoder = build("decoder", state["decoder"])
    mean, std = state["latent_mean"].cuda().float(), state["latent_std"].cuda().float()
    del state
    vae = OfficialShapeVAE(torch.nn.Identity(), decoder)
    targets, conditions = get_dataset(root, held, {r["cache_key"]:r for r in held})
    with torch.no_grad():
        for i,row in enumerate(held):
            guard()
            folder = out / f'case_{int(row["source_index"])}_FDI{row["fdi"]}'
            try:
                batch, _, _, ts = get_batch(held,conditions,targets,[i])
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits,pred = model(batch)
                c,z = model.get_sparse(logits,pred,mean,std)
                v,f = vae.decode_latent(c,z,resolution=RESOLUTION,center_mm=ts[0]["center_mm"],scale_mm=ts[0]["scale_mm"])
                write_ply(folder/"b4c.ply",v.cpu().numpy(),f.cpu().numpy())
                report["models"]["B4-C"]["saved"] += 1
            except torch.cuda.OutOfMemoryError:
                raise
            except Exception as e:
                report["errors"].append({"model":"B4-C","case":i+1,"error":type(e).__name__})
            save()
            print("DUAL_INFER_PROGRESS", "B4-C", i+1, report["models"]["B4-C"]["saved"],flush=True)
    del model,point,original,fp32_points,decoder,vae,mean,std,batch,ts,targets,conditions
    gc.collect()
    torch.cuda.empty_cache()
    guard()
    # Native：只选已完整保存的checkpoint。输入真实冠FDG而非用户条件。
    native = base/"native-shape-scratch-47649062767"
    prior = json.loads((native/"report.json").read_text())
    assert prior["manifest_sha256"] == digest and prior["initialization"] == "random"
    ckpts = native/"ckpts"
    steps = sorted((int(p.stem.split("step")[-1]) for p in ckpts.glob("misc_step*.pt")),reverse=True)
    step = next(s for s in steps if s <= int(prior["step"]) and all((ckpts/f"{name}_step{s:07d}.pt").is_file() and (ckpts/f"{name}_step{s:07d}.pt").stat().st_size>0 for name in ("encoder","decoder","encoder_ema0.9999","decoder_ema0.9999","misc")))
    enc = build("encoder",load(ckpts/f"encoder_step{step:07d}.pt"))
    dec = build("decoder",load(ckpts/f"decoder_step{step:07d}.pt"))
    vae = OfficialShapeVAE(torch.nn.Identity(),dec)
    report["models"]["Native"] = {"step":step,"mode":"ground_truth_encoder_free_decoder_reconstruction","saved":0}
    with torch.no_grad():
        for i,row in enumerate(held):
            guard()
            folder = out / f'case_{int(row["source_index"])}_FDI{row["fdi"]}'
            try:
                with np.load(root/(row["cache_key"]+".npz"),allow_pickle=False) as a:
                    xyz = torch.as_tensor(a["coords"],device="cuda",dtype=torch.int32)
                    vertices = torch.as_tensor(a["dual_offsets"],device="cuda",dtype=torch.float32)
                    flags = torch.as_tensor(a["intersected"],device="cuda",dtype=torch.bool)
                    center,scale = a["center_mm"],float(a["scale_mm"])
                sparse = SparseTensor(vertices.contiguous(),torch.cat((torch.zeros_like(xyz[:,:1]),xyz),dim=1).contiguous())
                z = enc(sparse,sparse.replace(flags.contiguous()),sample_posterior=False)
                v,f = vae.decode_latent(z.coords,z.feats,resolution=256,center_mm=center,scale_mm=scale)
                write_ply(folder/"native_vae.ply",v.cpu().numpy(),f.cpu().numpy())
                report["models"]["Native"]["saved"] += 1
            except torch.cuda.OutOfMemoryError:
                raise
            except Exception as e:
                report["errors"].append({"model":"Native","case":i+1,"error":type(e).__name__})
            save()
            print("DUAL_INFER_PROGRESS","Native",i+1,report["models"]["Native"]["saved"],flush=True)
    report["complete"] = not report["errors"] and all(v["saved"]==20 for v in report["models"].values())
    save()
    print("DUAL_INFER_COMPLETE",json.dumps(report),flush=True)
    assert report["complete"]


if __name__ == "__main__":
    main()
