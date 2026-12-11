"""双卡 Attention U-Net 3D 直接预测实验：保留原始 VAE 与训练划分。"""
import json
import os
import random
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from src.attention_unet3d import AttentionUNet3D
from tests.prepare_v4_full50_cache import get_paths, save_json
from tests.train_native_structure_flow import get_data, batch, SEED, REVISION
from tests.train_native_shape_flow import load_sources, sparse_batch, summarize, STEP
from tests.audit_native_joint_inference import overlap
from tests.audit_native_exported_geometry import audit
from tests.audit_trellis_shape_vae import write_ply
from trellis2.utils.grad_clip_utils import AdaptiveGradClipper

EPOCHS = 50
BS = 2


class DirectLatentTraining:
    """对两种 latent 使用同一空间 U-Net，不引入随机采样或几何损失。"""

    def __init__(self, stage, *, geometry=False):
        assert not geometry or stage == "structure"
        self.geometry = geometry
        self.stage = stage
        self.out = Path(os.environ["TF_RESULTS"])
        self.out.mkdir(parents=True, exist_ok=True)
        _, digest, self.rows, _ = get_paths()
        if stage == "structure":
            d, sha, self.z, self.occ, self.dec, self.data, self.index, self.train, self.held = get_data()
            self.dec.eval().requires_grad_(False)
            source = {"structure_vae": sha}
        elif stage == "shape":
            d, hashes, rows, self.cache, self.data, self.train, self.held, self.mean, self.std, self.vae = load_sources()
            assert [r["cache_key"] for r in rows] == [r["cache_key"] for r in self.rows]
            source = {"shape_vae": hashes, "shape_source_step": STEP, "normalization_mean": self.mean.tolist(),
                      "normalization_std": self.std.tolist()}
        else:
            raise ValueError(stage)
        assert d == digest and len(self.train) == 3640 and len(self.held) == 20
        self.train20 = []
        seen = set()
        for i in self.train:
            row = self.rows[i]
            if row["slot"] == 0 and row["group"] not in seen:
                self.train20.append(i)
                seen.add(row["group"])
            if len(self.train20) == 20:
                break
        assert len(self.train20) == 20
        torch.manual_seed(SEED)
        self.model = AttentionUNet3D(stage).cuda()
        self.params = list(self.model.parameters())
        assert all(p.requires_grad for p in self.params)
        self.opt = torch.optim.AdamW(self.params, lr=1e-4, weight_decay=.01, betas=(.9,.95), eps=1e-8, fused=True)
        self.clip = AdaptiveGradClipper(max_norm=1., clip_percentile=95)
        self.contract = {"experiment": "attention_unet3d_direct_latent_v1", "stage": stage,
                         "manifest_sha256": digest, "revision": REVISION, "source": source,
                         "initialization": "random", "epochs": EPOCHS, "batch": BS,
                         "train": len(self.train), "held": len(self.held),
                         "parameters": sum(p.numel() for p in self.params),
                         "widths": [32,64,128], "grid_resolution": 16,
                         "condition": "4 FDI one-hot; input-only FDG-aligned margin distance, jaw geometry and labels; no views or GT sizes",
                         "loss": "raw structure latent MSE or normalized active shape latent MSE; no geometry loss",
                         "support": "none for structure; true sparse support only for independent shape stage",
                         "inference": "single deterministic forward; no noise, no ODE, no CFG",
                         "optimizer": "AdamW 1e-4, betas .9/.95, wd .01, adaptive clipping, BF16 AMP; ordinary weights"}
        if geometry:
            self.contract.update(experiment="attention_unet3d_structure_geometry_v1",
                                 loss="latent MSE + 0.1 balanced BCE64 + 0.1 Dice64 + 0.1 Dice16",
                                 geometry_weights={"bce64":.1,"dice64":.1,"dice16":.1},
                                 decoder="fixed trained Structure VAE; differentiable latent input")
        self.history = []
        self.epoch = self.step = 0
        self.best = -1. if stage == "structure" else float("inf")
        self.path = self.out / "last.pt"
        if self.path.exists():
            ck = torch.load(self.path, map_location="cpu", mmap=True, weights_only=False)
            assert ck["contract"] == self.contract
            self.model.load_state_dict(ck["model"], strict=True)
            self.opt.load_state_dict(ck["optimizer"])
            self.clip.load_state_dict(ck["clip"])
            self.epoch, self.step, self.history, self.best = ck["epoch"], ck["step"], ck["history"], ck["best"]
            assert self.step == self.epoch * (len(self.train)//BS)
            torch.set_rng_state(ck["cpu_rng"]); torch.cuda.set_rng_state(ck["cuda_rng"])
            np.random.set_state(ck["numpy_rng"]); random.setstate(ck["python_rng"])
            del ck
            print("UNET_RESUME", stage, self.epoch, self.step, flush=True)

    def predict(self, ids):
        cond = batch(self.data, ids)
        if self.stage == "structure":
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = self.model(cond)
            target = self.z[self.index[ids]]
            assert pred.shape == target.shape
            return pred.float(), target, None
        sparse = sparse_batch(self.rows,self.cache,ids,self.mean,self.std)
        c = sparse.coords.long()
        support = torch.zeros(len(ids),1,16,16,16,device="cuda",dtype=torch.bool)
        support[c[:,0],0,c[:,1],c[:,2],c[:,3]] = True
        assert int(support.sum()) == len(c)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            dense = self.model(cond,support)
        pred = dense.permute(0,2,3,4,1)[c[:,0],c[:,1],c[:,2],c[:,3]].float()
        assert pred.shape == sparse.feats.shape
        return pred,sparse.feats,sparse.coords

    @torch.no_grad()
    def validate(self, ids, epoch, split):
        self.model.eval()
        folder = self.out / split / f"epoch_{epoch:03d}"
        folder.mkdir(parents=True,exist_ok=True)
        results = []
        for i in ids:
            pred,target,coords = self.predict([i])
            assert torch.isfinite(pred).all()
            rmse = float((pred-target).square().mean().sqrt())
            row = self.rows[i]
            if self.stage == "structure":
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    p = self.dec(pred)>0
                q = self.occ[self.index[[i]]].bool()
                item = {"row":i,"latent_rmse":rmse,"nonempty":bool(p.any()),"64":overlap(p,q),
                        "16":overlap(F.max_pool3d(p.float(),4,4)>0,F.max_pool3d(q.float(),4,4)>0)}
                np.savez_compressed(folder/f"{i}.npz",pred64=p[0,0].cpu().numpy(),gt64=q[0,0].cpu().numpy())
            else:
                _,_,center,scale = self.cache[row["cache_key"]]
                v,f = self.vae.decode_latent(coords,pred*self.std+self.mean,resolution=256,center_mm=center,scale_mm=scale)
                with np.load(row["target"],allow_pickle=False) as a:
                    gt,gf,margin = a["vertices"],a["faces"],a["margin_line"]
                vv,ff = v.cpu().numpy(),f.cpu().numpy()
                case = folder/f'case_{int(row["source_index"])}_FDI{row["fdi"]}'
                case.mkdir(exist_ok=True)
                write_ply(case/"reference.ply",gt,gf);write_ply(case/"attention_unet.ply",vv,ff)
                np.save(case/"margin.npy",margin)
                item = {"row":i,"latent_rmse":rmse,**audit(gt,gf,margin,vv,ff)}
            results.append(item)
        if self.stage == "structure":
            summary = {"cases":len(results),"finite":len(results),"nonempty":sum(r["nonempty"] for r in results)}
            for size in ("64","16"):
                summary[size] = {k:float(np.mean([r[size][k] for r in results])) for k in ("iou","precision","recall")}
        else:
            summary = summarize(results)
        summary["latent_rmse"] = float(np.mean([r["latent_rmse"] for r in results]))
        save_json(folder/"report.json",{"complete":True,"epoch":epoch,"split":split,"summary":summary,"cases":results})
        self.model.train()
        return summary

    def get_loss(self, ids, pred, target):
        """保持 latent 回归基线；可选通过固定解码器增加几何监督。"""
        mse = F.mse_loss(pred,target)
        if not self.geometry:
            return mse, {}
        with torch.autocast("cuda",dtype=torch.bfloat16):
            logits=self.dec(pred.contiguous())
        logits=logits.float()
        gt=self.occ[self.index[ids]].float()
        assert logits.shape==gt.shape and logits.requires_grad
        pos=gt.flatten(1).sum(1).clamp_min(1)
        neg=(1-gt).flatten(1).sum(1).clamp_min(1)
        bce=.5*((F.softplus(-logits)*gt).flatten(1).sum(1)/pos+(F.softplus(logits)*(1-gt)).flatten(1).sum(1)/neg).mean()
        dice64=1-((2*(logits.sigmoid()*gt).flatten(1).sum(1)+1)/(logits.sigmoid().flatten(1).sum(1)+gt.flatten(1).sum(1)+1)).mean()
        p16=F.max_pool3d(logits,4,4).sigmoid().flatten(1)
        q16=F.max_pool3d(gt,4,4).flatten(1)
        dice16=1-((2*(p16*q16).sum(1)+1)/(p16.sum(1)+q16.sum(1)+1)).mean()
        return mse+.1*(bce+dice64+dice16), {"latent_mse":mse.detach(),"bce64":bce.detach(),"dice64":dice64.detach(),"dice16":dice16.detach()}

    def report(self, progress=None):
        value = {**self.contract,"epoch":self.epoch,"step":self.step,"history":self.history,"complete":self.epoch==EPOCHS}
        if progress is not None:value["progress"]=progress
        save_json(self.out/"report.json",value)

    def run(self):
        self.report()
        print("UNET_START",json.dumps({**self.contract,"epoch":self.epoch,"step":self.step},allow_nan=False),flush=True)
        for epoch in range(self.epoch+1,EPOCHS+1):
            self.model.train()
            ids = np.random.default_rng(SEED+epoch).permutation(self.train)
            started = time.perf_counter()
            total = torch.zeros((),device="cuda")
            parts = {}
            seen = 0
            torch.cuda.reset_peak_memory_stats()
            for offset in range(0,len(ids),BS):
                ix = ids[offset:offset+BS].tolist()
                self.opt.zero_grad(set_to_none=True)
                pred,target,_ = self.predict(ix)
                loss, details = self.get_loss(ix,pred,target)
                assert torch.isfinite(loss)
                loss.backward()
                if self.step==0:
                    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in self.params)
                    if self.geometry:
                        assert all(p.grad is None for p in self.dec.parameters())
                    print("UNET_REAL_BATCH_OK",self.stage,tuple(pred.shape),float(loss),flush=True)
                self.clip(self.params,error_if_nonfinite=True,foreach=True)
                self.opt.step()
                total += loss.detach()*len(ix);seen += len(ix);self.step += 1
                for k,v in details.items():parts[k]=parts.get(k,torch.zeros((),device="cuda"))+v*len(ix)
                if self.step==1 or self.step%20==0 or seen==len(ids):
                    progress = {"epoch":epoch,"step":self.step,"seen":seen,"loss":float(loss),
                                "samples_per_second":seen/(time.perf_counter()-started),
                                "peak_mib":torch.cuda.max_memory_allocated()/2**20}
                    if details:progress["loss_parts"]={k:float(v) for k,v in details.items()}
                    self.report(progress)
                    print("UNET_PROGRESS",self.stage,json.dumps(progress,allow_nan=False),flush=True)
            rec = {"epoch":epoch,"step":self.step,"loss":float(total/seen),
                   "samples_per_second":seen/(time.perf_counter()-started),
                   "peak_mib":torch.cuda.max_memory_allocated()/2**20}
            if parts:rec["loss_parts"]={k:float(v/seen) for k,v in parts.items()}
            improved=False
            if epoch==1 or epoch%5==0:
                rec["validation"]=self.validate(self.held,epoch,"validation")
                rec["train_validation"]=self.validate(self.train20,epoch,"train_eval")
                score=rec["validation"]["16"]["iou"] if self.stage=="structure" else rec["validation"]["surface_mean_mm"]
                improved=score>self.best if self.stage=="structure" else score<self.best
                if improved:self.best=score
            self.history.append(rec);self.epoch=epoch
            ck={"contract":self.contract,"model":self.model.state_dict(),"optimizer":self.opt.state_dict(),"clip":self.clip.state_dict(),
                "epoch":epoch,"step":self.step,"history":self.history,"best":self.best,
                "cpu_rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state(),
                "numpy_rng":np.random.get_state(),"python_rng":random.getstate()}
            tmp=self.out/"last.tmp";torch.save(ck,tmp);tmp.replace(self.path)
            if improved:
                link=self.out/"best.tmp";link.unlink(missing_ok=True);os.link(self.path,link);link.replace(self.out/"best.pt")
            self.report()
            print("UNET_EPOCH",self.stage,json.dumps(rec,allow_nan=False),flush=True)
        print("UNET_COMPLETE",self.stage,json.dumps({"epoch":self.epoch,"step":self.step}),flush=True)


if __name__=="__main__":
    assert torch.cuda.device_count()==1
    stage=os.environ["TF_STAGE"]
    assert ("L40S" if stage=="structure" else "4090") in torch.cuda.get_device_name(0)
    torch.manual_seed(SEED);random.seed(SEED);np.random.seed(SEED)
    torch.set_float32_matmul_precision("high")
    DirectLatentTraining(stage,geometry=os.environ.get("TF_GEOMETRY")=="1").run()
