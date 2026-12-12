"""固定 Direct FDG/Structure U-Net 权重的逐级误差隔离与联合推理。"""
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from src.attention_unet3d import AttentionUNet3D
from tests.train_direct_fdg import DirectFDGTraining, RESOLUTIONS
from tests.train_native_structure_flow import batch, ARGS, SEED, REVISION
from tests.prepare_v4_full50_cache import save_json
from tests.train_native_shape_flow import summarize
from tests.audit_native_exported_geometry import audit
from tests.audit_trellis_shape_vae import write_ply
from trellis2.models import SparseStructureDecoder


class GeometryDiagnostic:
    """对相同20个独立病例进行自由推理及真实支撑诊断；不更新权重。"""

    def __init__(self):
        self.data=DirectFDGTraining()
        self.out=self.data.out
        self.model=self.data.model.eval().requires_grad_(False)
        self.root=Path(os.environ["TF_PROJECT"])/"outputs/regression/runs"
        self.digest=self.data.contract["manifest_sha256"]
        self.sources={}
        for name,folder in (("unet","attention-unet3d-structure-48815878858"),
                            ("geometry","unet-geometry-fdg-structure-48830084223")):
            path=self.root/folder/"best.pt"
            ck=self.load_checkpoint(path,"structure")
            model=AttentionUNet3D("structure")
            model.load_state_dict(ck["model"],strict=True)
            self.sources[name]=model.cuda().eval().requires_grad_(False)
            self.sources[name+"_epoch"]=ck["epoch"]
            self.sources[name+"_hash"]=self.sha(path)
            del ck
        path=self.root/"native-structure-vae-47820886943/last.pt"
        self.decoder_hash=self.sha(path)
        assert self.decoder_hash=="a7b5df6a73c4e8ae347981e33fe13d4715be2e49cafb660d0385d1ee3c02f3c5"
        ck=torch.load(path,map_location="cpu",weights_only=False,mmap=True)
        assert ck["epoch"]==50 and ck["contract"]["manifest_sha256"]==self.digest
        self.decoder=SparseStructureDecoder(out_channels=1,channels=[512,128,32],**ARGS)
        self.decoder.load_state_dict(ck["decoder"],strict=True)
        self.decoder.cuda().eval().requires_grad_(False)
        del ck
        self.report={"complete":False,"manifest_sha256":self.digest,"structure_decoder_sha256":self.decoder_hash,
                     "structure_sources":{k:v for k,v in self.sources.items() if not isinstance(v,torch.nn.Module)},
                     "protocol":"Same held20. Oracle support/offsets/flags are diagnostic only. Threshold comparisons are exploratory, not independent test. No repair, training or checkpoint modification.",
                     "weights":{},"cases":[]}

    @staticmethod
    def sha(path):
        with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

    def load_checkpoint(self,path,stage):
        ck=torch.load(path,map_location="cpu",weights_only=False,mmap=True)
        assert ck["contract"]["manifest_sha256"]==self.digest and ck["contract"]["revision"]==REVISION
        assert ck["contract"]["stage"]==stage and ck["epoch"]>0 and ck["step"]==ck["epoch"]*1820
        if stage=="shape":assert ck["contract"]==self.data.contract
        else:assert ck["contract"]["source"]["structure_vae"]=="a7b5df6a73c4e8ae347981e33fe13d4715be2e49cafb660d0385d1ee3c02f3c5"
        return ck

    @staticmethod
    def overlap(pred,target):
        p=pred.detach().cpu().numpy();q=target.detach().cpu().numpy()
        tp=len(np.intersect1d(p,q,assume_unique=True))
        return {"iou":tp/max(1,len(p)+len(q)-tp),"recall":tp/max(1,len(q)),
                "precision":tp/max(1,len(p)),"predicted":len(p),"target":len(q)}

    def predict(self,cond,keys16,threshold):
        """同一网络权重下独立调整逐级推理阈值，不使用目标支撑。"""
        coords=self.model.get_coords(keys16,16)
        support=torch.zeros(1,1,16,16,16,device="cuda",dtype=torch.bool)
        support[coords[:,0],0,coords[:,1],coords[:,2],coords[:,3]]=True
        with torch.autocast("cuda",dtype=torch.bfloat16):
            dense=self.model.backbone(cond,support)
            h=dense.permute(0,2,3,4,1)[coords[:,0],coords[:,1],coords[:,2],coords[:,3]]
            levels={16:keys16}
            for r,layer in zip(self.model.resolutions,self.model.subdivision):
                if not len(coords):break
                if len(coords)*8>2_000_000:raise RuntimeError("FDG candidate budget exceeded")
                c,f,logits=layer(coords,h,r)
                active=logits.sigmoid()>threshold
                coords,h=c[active],f[active]
                levels[r]=self.model.get_keys(coords,r)
            assert len(coords)>0 and 256 in levels,"empty predicted fine support"
            g=self.model.geometry(h).float()
        return levels,coords,g[:,:3]+.5,g[:,3:]>0

    def geometry(self,row,cond,coords,offsets,flags,reference,folder):
        """仅原生解码与原始网格评估，不修复或替换失败病例。"""
        center,scale=self.data.fdg.get_condition_frame(cond["margin_line"][0].cpu().numpy())
        assert torch.isfinite(offsets).all() and len(coords)>0
        raw={"coords":coords[:,1:].int(),"dual_offsets":offsets,"intersected":flags,
             "resolution":256,"center_mm":center,"scale_mm":scale}
        v,f=self.data.fdg.get_mesh(raw)
        assert len(f)>0 and torch.isfinite(v).all()
        vv,ff=v.cpu().numpy(),f.cpu().numpy()
        gt,gf,margin=reference
        metrics=audit(gt,gf,margin,vv,ff)
        if folder is not None:
            folder.mkdir(parents=True,exist_ok=True)
            write_ply(folder/"prediction.ply",vv,ff)
            write_ply(folder/"reference.ply",gt,gf)
            np.save(folder/"margin.npy",margin)
        return metrics

    @torch.no_grad()
    def run(self):
        for weight in ("best","last"):
            path=self.root/"unet-geometry-fdg-shape-48830084223"/(weight+".pt")
            ck=self.load_checkpoint(path,"shape")
            self.model.load_state_dict(ck["model"],strict=True)
            self.report["weights"][weight]={"epoch":ck["epoch"],"sha256":self.sha(path)}
            del ck
            for i in self.data.held:
                row=self.data.rows[i];cond=batch(self.data.data,[i])
                keys,off,flags=self.data.targets([i]);flags=flags.bool()
                with np.load(row["target"],allow_pickle=False) as a:
                    reference=(a["vertices"],a["faces"],a["margin_line"])
                modes=[("true16_p50",keys[16],.5)]
                if weight=="best":
                    modes.extend([("true16_p35",keys[16],.35),("true16_p25",keys[16],.25)])
                    for name in ("unet","geometry"):
                        with torch.autocast("cuda",dtype=torch.bfloat16):
                            logits=self.decoder(self.sources[name](cond).float())
                        mask=F.max_pool3d(logits,4,4)>0
                        coords=mask[0,0].nonzero()
                        pred=self.model.get_keys(torch.cat((torch.zeros_like(coords[:,:1]),coords),1),16)
                        modes.append(("joint_"+name,pred,.5))
                item={"weight":weight,"row":i,"fdi":int(row["fdi"]),"modes":{}}
                for name,support,threshold in modes:
                    result={"valid":False,"occupancy":{"16":self.overlap(support,keys[16])}}
                    try:
                        levels,c,p,f=self.predict(cond,support,threshold)
                        result["occupancy"].update({str(r):self.overlap(k,keys[r]) for r,k in levels.items()})
                        folder=self.out/weight/name/f'case_{int(row["source_index"])}' if name in ("true16_p50","joint_unet","joint_geometry") else None
                        result.update(valid=True,geometry=self.geometry(row,cond,c,p,f,reference,folder))
                    except torch.cuda.OutOfMemoryError:raise
                    except Exception as e:result["error"]=str(e);result["valid"]=False
                    item["modes"][name]=result
                # 真值各级支撑控制：只测试偏移及交线头本身，不冒充自由推理。
                if weight=="best":
                    with torch.autocast("cuda",dtype=torch.bfloat16):
                        _,c,p,f=self.model(cond,keys[16],keys)
                    k=self.model.get_keys(c,256)
                    loc=torch.searchsorted(keys[256],k)
                    assert torch.equal(keys[256][loc],k)
                    gt_off=off[loc];gt_flags=flags[loc]
                    item["head_diagnostics"]={"offset_l1_voxel":float((p-gt_off).abs().mean()),
                                             "flag_accuracy":float(((f>0)==gt_flags).float().mean()),
                                             "flag_precision":float(((f>0)&gt_flags).sum()/(f>0).sum().clamp_min(1)),
                                             "flag_recall":float(((f>0)&gt_flags).sum()/gt_flags.sum().clamp_min(1))}
                    for name,po,pf in (("oracle_support",p,f>0),("oracle_support_flags",p,gt_flags),
                                        ("oracle_support_offsets",gt_off,f>0),("oracle_all",gt_off,gt_flags)):
                        result={"valid":False}
                        try:result.update(valid=True,geometry=self.geometry(row,cond,c,po,pf,reference,None))
                        except torch.cuda.OutOfMemoryError:raise
                        except Exception as e:result.update(valid=False,error=str(e))
                        item["modes"][name]=result
                self.report["cases"].append(item)
                save_json(self.out/"report.json",self.report)
                print("GEOM_DIAG_CASE",weight,i,json.dumps({k:{"valid":v["valid"],"mean_mm":v.get("geometry",{}).get("surface_mean_mm"),"error":v.get("error")} for k,v in item["modes"].items()},allow_nan=False),flush=True)
        summary={}
        for weight in self.report["weights"]:
            items=[a for a in self.report["cases"] if a["weight"]==weight]
            assert len(items)==20
            summary[weight]={}
            for name in items[0]["modes"]:
                rs=[a["modes"][name] for a in items]
                valid=[a["geometry"] for a in rs if a["valid"]]
                s={"attempted":20,"valid":len(valid),"failed":20-len(valid)}
                if valid:s.update(summarize(valid))
                s["occupancy"]={}
                for r in RESOLUTIONS:
                    arr=[a["occupancy"][str(r)] for a in rs if str(r) in a.get("occupancy",{})]
                    if arr:s["occupancy"][str(r)]={"evaluated":len(arr),**{k:float(np.mean([x[k] for x in arr])) for k in arr[0]}}
                summary[weight][name]=s
            if weight=="best":
                summary[weight]["head_diagnostics"]={k:float(np.mean([a["head_diagnostics"][k] for a in items])) for k in items[0]["head_diagnostics"]}
        self.report.update(complete=True,summary=summary)
        save_json(self.out/"report.json",self.report)
        print("GEOM_DIAG_COMPLETE",json.dumps(summary,allow_nan=False),flush=True)


if __name__=="__main__":
    assert torch.cuda.device_count()==1 and "4090" in torch.cuda.get_device_name(0)
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    GeometryDiagnostic().run()
