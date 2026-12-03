"""Zero-initialized spatial residual experiment; old FDG parameters remain frozen."""
import os
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from tests.finetune_fdg_pilot import Pilot
from tests.run_wide_fdg_500 import WideFDGModel, create_light_fdg_model
from tests.molar6_fdg_data import load_molar6_case
from tests.compare_wide_fdg_checkpoints import read_checkpoint


class SpatialResidual(nn.Module):
    """Point-to-grid local geometry plus masked view-token attention."""
    def __init__(self, image_dim, channels=24):
        super().__init__()
        self.view_projection=nn.Linear(image_dim,16)
        self.view_query=nn.Linear(12+3,16)
        self.view_id=nn.Parameter(torch.zeros(3,1,16))
        self.stem=nn.Sequential(nn.Conv3d(12+16+3,channels,3,padding=1),
                                nn.GroupNorm(4,channels),nn.SiLU(),
                                nn.Conv3d(channels,channels,3,padding=1),
                                nn.GroupNorm(4,channels),nn.SiLU())
        self.coarse=nn.Conv3d(channels,1,1)
        self.fine=nn.Sequential(nn.Linear(channels+12+6+3,64),nn.SiLU(),
                                nn.Linear(64,64),nn.SiLU(),nn.Linear(64,7))
        for head in (self.coarse,self.fine[-1]):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    @staticmethod
    @torch.no_grad()
    def geometry(query,margin,points,present):
        # query and conditions are in the identical local millimetre frame.
        result=[]
        for q,m,p,valid in zip(query,margin,points,present):
            rows=[]
            for xyz in q.split(512):
                # Exact nearest segment, invariant to cyclic start of the closed curve.
                v=m.roll(-1,0)-m
                dif=xyz[:,None]-m[None]
                t=((dif*v[None]).sum(-1)/v.square().sum(-1).clamp_min(1e-12)[None]).clamp(0,1)
                delta=dif-t[...,None]*v[None]
                dis,idx=delta.square().sum(-1).min(1)
                md=-delta[torch.arange(len(xyz),device=xyz.device),idx]
                if bool(valid):
                    dist,j=torch.cdist(xyz[None].float(),p[None,:,:3].float())[0].min(1)
                    pd=p[j,:3]-xyz
                    norm=p[j,3:6]*torch.exp(-dist[:,None]/3)
                    geo=torch.cat((pd.clamp(-10,10)/10,dist[:,None].clamp(max=10)/10,norm,torch.ones_like(dist[:,None])),dim=-1)
                else:
                    geo=xyz.new_zeros(len(xyz),8)
                rows.append(torch.cat((md.clamp(-10,10)/10,dis.sqrt()[:,None].clamp(max=10)/10,geo),dim=-1))
            result.append(torch.cat(rows))
        return torch.stack(result)

    def encode(self,batch,cache,grid):
        b=grid.shape[0]
        xyz=grid.flatten(2).transpose(1,2).contiguous()
        center=batch["margin_line"].mean(1)
        world=xyz*cache["scale_mm"][:,None,None]*.5+center[:,None]
        geo=self.geometry(world,batch["margin_line"].float(),batch["jaw_points"].float(),batch["jaw_present"].bool())
        # Pool contiguous image tokens only; this is learned view attention, not calibrated projection.
        raw=batch["view_features"].float()
        tokens=F.adaptive_avg_pool1d(raw.flatten(0,1).transpose(1,2),4).transpose(1,2)
        tokens=F.layer_norm(tokens,(raw.shape[-1],))
        tokens=self.view_projection(tokens).reshape(b,3,4,16)+self.view_id[None]
        tokens=tokens.reshape(b,12,16)
        mask=batch["view_mask"].bool().repeat_interleave(4,dim=1)
        q=self.view_query(torch.cat((geo,xyz),dim=-1))
        logits=torch.matmul(q,tokens.transpose(1,2))/4
        weights=logits.masked_fill(~mask[:,None],-1e4).softmax(-1)*mask[:,None]
        weights=weights/weights.sum(-1,keepdim=True).clamp_min(1e-8)
        view=torch.matmul(weights,tokens)
        x=torch.cat((geo,view,xyz),dim=-1).transpose(1,2).reshape(b,31,*grid.shape[-3:])
        volume=self.stem(x)
        geo_volume=geo.transpose(1,2).reshape(b,12,*grid.shape[-3:])
        return volume,geo_volume,center

    def query(self,cache,coords,resolution):
        xyz=(coords.float()+.5)/resolution*2-1
        grid=xyz.flip(-1)[:,:,None,None,:].contiguous()
        a=F.grid_sample(cache["spatial_volume"],grid,mode="bilinear",padding_mode="border",align_corners=False)[:,:,:,0,0].transpose(1,2)
        g=F.grid_sample(cache["spatial_geometry"],grid,mode="bilinear",padding_mode="border",align_corners=False)[:,:,:,0,0].transpose(1,2)
        # Exact local curve geometry at fine positions; coarse point field remains interpolated.
        world=xyz*cache["scale_mm"][:,None,None]*.5+cache["spatial_center"][:,None]
        margin=cache["spatial_margin"]
        exact=[]
        with torch.no_grad():
            for qq,mm in zip(world,margin):
                vv=mm.roll(-1,0)-mm
                rows=[]
                for q in qq.split(1024):
                    dif=q[:,None]-mm[None]
                    t=((dif*vv[None]).sum(-1)/vv.square().sum(-1).clamp_min(1e-12)[None]).clamp(0,1)
                    d=dif-t[...,None]*vv[None]
                    dis,i=d.square().sum(-1).min(1)
                    dd=-d[torch.arange(len(q),device=q.device),i]
                    rows.append(torch.cat((dd.clamp(-10,10)/10,dis.sqrt()[:,None].clamp(max=10)/10),dim=-1))
                exact.append(torch.cat(rows))
        exact=torch.stack(exact)
        # 24 learned + 12 geometry + 3 position + 3 subcell + 3 exact displacement.
        local=(coords%4).float()/2-.75
        return self.fine(torch.cat((a,g,xyz,local,exact[...,:3]),dim=-1))


class SpatialFDGModel(WideFDGModel):
    def __init__(self,encoder,config):
        super().__init__(encoder,config)
        self.spatial_adapter=SpatialResidual(encoder.image_dim)

    def train(self,mode=True):
        # Frozen encoder/old backbone also keep original BN/dropout evaluation behavior.
        super().train(False)
        self.spatial_adapter.train(mode)
        self.training=mode
        return self

    def encode(self,batch):
        with torch.no_grad():
            cache=super().encode(batch)
        volume,geo,center=self.spatial_adapter.encode(batch,cache,self.grid.expand(len(batch["jaw"]),-1,-1,-1,-1))
        cache.update(spatial_volume=volume,spatial_geometry=geo,spatial_center=center,spatial_margin=batch["margin_line"].float())
        cache["coarse_logits"]=cache["coarse_logits"]+self.spatial_adapter.coarse(volume)[:,0]
        return cache

    def predict_at_coords(self,cache,coords):
        with torch.no_grad():
            result=super().predict_at_coords(cache,coords)
        delta=self.spatial_adapter.query(cache,coords,self.config.resolution)
        return {"fine_logits":result["fine_logits"]+delta[...,0],
                "intersected_logits":result["intersected_logits"]+delta[...,1:4],
                "dual_offsets":(result["dual_offsets"]+.1*delta[...,4:7]).clamp(-.5,1.5)}

    @staticmethod
    def _slice_cache(cache,index):
        # Keep the local residual tensors when generate_coords/predict processes one case.
        return {k:(v[index:index+1] if isinstance(v,torch.Tensor) and v.ndim>0 and v.shape[0]==cache["volume"].shape[0] else v)
                for k,v in cache.items()}

    @torch.no_grad()
    def generate_coords(self,cache):
        # Mirror LightFDGModel.generate_coords, but keep spatial features in every
        # chunk so the residual Fine head participates in the actual thresholding.
        c=self.config
        probs=cache["coarse_logits"].sigmoid().flatten(1)
        result=[]
        stride=c.resolution//c.coarse_resolution
        children=torch.stack(torch.meshgrid(*[torch.arange(stride,device=probs.device)]*3,indexing="ij"),dim=-1).reshape(-1,3)
        for i in range(len(probs)):
            selected=torch.nonzero(probs[i]>=c.structure_threshold,as_tuple=True)[0]
            if not len(selected):
                result.append(torch.empty((0,3),device=probs.device,dtype=torch.long));continue
            if len(selected)>c.max_coarse_cells:
                raise RuntimeError(f"predicted coarse cells {len(selected)} exceeds max_coarse_cells={c.max_coarse_cells}")
            parent=torch.stack((selected//(c.coarse_resolution*c.coarse_resolution),
                                selected//c.coarse_resolution%c.coarse_resolution,
                                selected%c.coarse_resolution),dim=-1)
            coords=(parent[:,None]*stride+children[None]).reshape(-1,3)
            one=self._slice_cache(cache,i)
            scores=[self.predict_at_coords(one,p[None,start:start+8192])["fine_logits"][0]
                    for start in range(0,len(coords),8192)
                    for p in (coords,)]
            score=torch.cat(scores).sigmoid()
            fine=torch.nonzero(score>=c.fine_threshold,as_tuple=True)[0]
            if len(fine)>c.max_output_cells:
                raise RuntimeError(f"predicted fine cells {len(fine)} exceeds max_output_cells={c.max_output_cells}")
            result.append(coords[fine])
        return result

    @torch.no_grad()
    def predict(self,batch):
        cache=self.encode(batch)
        predicted=self.generate_coords(cache)
        result=[]
        for i,coords in enumerate(predicted):
            if not len(coords):
                result.append({"coords":coords,"valid":False});continue
            one=self._slice_cache(cache,i)
            parts=[self.predict_at_coords(one,part[None]) for part in coords.split(8192)]
            result.append({"coords":coords,
                "dual_offsets":torch.cat([p["dual_offsets"] for p in parts],dim=1)[0],
                "intersected_logits":torch.cat([p["intersected_logits"] for p in parts],dim=1)[0],
                "estimated_size_mm":cache["predicted_size"][i],
                "conditioned_size_mm":cache["size"][i],"valid":True})
        return result


class ResidualPilot(Pilot):
    def __init__(self,project,source,output):
        super().__init__(project,source,output)
        self.report.update(experiment="spatial_residual_last500_pilot",initialization="last500_plus_zero_residual",epochs=10,steps=200,
                           head_lr=1e-3,backbone_lr=0.,frozen_original=True,stage2_authorized=False)

    def loss(self,model,generator):
        # Same geometry/GT, randomized closed-curve start; original network stays frozen.
        saved=self.condition
        shift=int(torch.randint(0,self.sample["margin_line"].shape[0],(1,),generator=generator,device="cuda").item())
        self.condition={**saved,"margin_line":saved["margin_line"].roll(shift,dims=1)}
        try:
            return super().loss(model,generator)
        finally:
            self.condition=saved

    @torch.no_grad()
    def check_zero(self,model,original,entries):
        maxdiff=0.
        for e in entries:
            self.activate(load_molar6_case(self,e))
            old=original.encode(self.condition)
            new=model.encode(self.condition)
            delta=float((old["coarse_logits"]-new["coarse_logits"]).abs().max())
            for part in self.gt.split(8192):
                a=original.predict_at_coords(old,part[None])
                b=model.predict_at_coords(new,part[None])
                delta=max(delta,*(float((a[k]-b[k]).abs().max()) for k in a))
            maxdiff=max(maxdiff,delta)
            assert torch.equal(original.generate_coords(old)[0],model.generate_coords(new)[0])
        assert maxdiff<=1e-6, f"nonzero initialization drift {maxdiff}"
        self.emit({"event":"residual_zero_verified","cases":len(entries),"max_logit_or_offset_delta":maxdiff})

    @torch.no_grad()
    def sensitivity(self,model,entries,epoch):
        model.eval()
        rows=[]
        for e in entries:
            self.activate(load_molar6_case(self,e))
            cond=self.condition
            base=model.encode(cond)
            ids=self.ids(model.generate_coords(base)[0])
            mask=torch.zeros_like(self.lookup,dtype=torch.bool);mask[ids]=True
            for label,keys in (("no_jaw",("jaw_points","jaw_labels","jaw_present")),
                               ("no_view",("view_features","view_mask","view_scale_mm")),
                               ("line_only",("jaw_points","jaw_labels","jaw_present","view_features","view_mask","view_scale_mm")),
                               ("rotate_margin",())):
                c={**cond,**{k:torch.zeros_like(cond[k]) for k in keys}}
                if label=="rotate_margin":c["margin_line"]=cond["margin_line"].roll(32,dims=1)
                cc=model.encode(c)
                ii=self.ids(model.generate_coords(cc)[0])
                mm=torch.zeros_like(mask);mm[ii]=True
                hit=int((self.lookup[ii]>=0).sum())
                rows.append({"mode":label,"jaccard":int((mask&mm).sum())/max(int((mask|mm).sum()),1),
                             "iou":hit/max(len(ii)+len(self.gt)-hit,1)})
        summary={m:{k:float(np.mean([r[k] for r in rows if r["mode"]==m])) for k in ("jaccard","iou")} for m in ("no_jaw","no_view","line_only","rotate_margin")}
        self.emit({"event":"residual_sensitivity","epoch":epoch,"summary":summary})

    def run(self):
        torch.manual_seed(1024)
        torch.cuda.manual_seed_all(1024)
        torch.backends.cudnn.benchmark=False
        bank,hold=self.get_bank()
        path=self.project/"outputs/training/molar6-wide-fdg-aug500-46544530418/resume.pt"
        step,weights=read_checkpoint(path)
        assert step==1820000
        self.report["initial_checkpoint"]=str(path)
        sample=load_molar6_case(self,bank[0])["sample"]
        base=create_light_fdg_model(image_dim=sample["view_features"].shape[-1],margin_points=sample["margin_line"].shape[0],config=self.mc)
        # Share the frozen condition encoder between reference and candidate to avoid
        # allocating two PTv3 encoders on the runner GPU.
        original=WideFDGModel(base.condition_encoder,self.mc).cuda().eval()
        original.load_state_dict(weights,strict=True)
        model=SpatialFDGModel(base.condition_encoder,self.mc).cuda()
        missing,unexpected=model.load_state_dict(weights,strict=False)
        assert not unexpected and set(missing)=={k for k in model.state_dict() if k.startswith("spatial_adapter.")}
        for name,p in model.named_parameters():
            p.requires_grad_(name.startswith("spatial_adapter."))
        model.eval()
        self.check_zero(model,original,[next(e for e in hold if e["fdi"]==f) for f in (16,26,36,46)])
        del original,base,weights
        opt=torch.optim.AdamW(model.spatial_adapter.parameters(),lr=1e-3,weight_decay=.01,betas=(.9,.95))
        self.report["trainable_parameters"]=sum(p.numel() for p in model.parameters() if p.requires_grad)
        self.report["total_parameters"]=sum(p.numel() for p in model.parameters())
        generator=torch.Generator(device="cuda")
        baseline=self.evaluate(model,hold,0,export=True)
        train_baseline=self.evaluate(model,bank,0,export=True)
        assert baseline["decoded"]==len(hold) and train_baseline["decoded"]==len(bank)
        self.report["baseline"]=baseline
        self.sensitivity(model,hold,0)
        self.emit({"event":"residual_baseline","holdout":{k:v for k,v in baseline.items() if k!="rows"},"train":{k:v for k,v in train_baseline.items() if k!="rows"}})
        best=None; best_epoch=0; passed=False
        for epoch in range(1,self.report["epochs"]+1):
            model.train()
            generator.manual_seed(155024+epoch)
            losses=defaultdict(float)
            for i in np.random.default_rng(1024+epoch).permutation(len(bank)):
                self.activate(load_molar6_case(self,bank[int(i)]))
                opt.zero_grad(set_to_none=True)
                loss,terms=self.loss(model,generator)
                if not bool(torch.isfinite(loss)):raise FloatingPointError("nonfinite loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                for k,v in {"total":loss,**terms}.items():losses[k]+=float(v.detach())/len(bank)
            self.checkpoint(model,opt,epoch,"pilot_last")
            val=self.evaluate(model,hold,epoch,export=True)
            train=self.evaluate(model,bank,epoch,export=True)
            # Relative improvements are proposed research gates, not clinical acceptance.
            gate=bool(val["decoded"]==20 and train["decoded"]==20
                      and val["iou"]>=baseline["iou"]+.05
                      and val["flag_recall"]>=baseline["flag_recall"]+.15
                      and val["flag_precision"]>=baseline["flag_precision"]
                      and val["precision"]>=baseline["precision"]
                      and val["surface_p95_mm"]<=baseline["surface_p95_mm"]*.85
                      and val["boundary"]<=baseline["boundary"]
                      and val["nonmanifold"]<=baseline["nonmanifold"]
                      and train["iou"]>=train_baseline["iou"])
            key=(gate,val["decoded"],val["iou"],val["flag_recall"],-(val["surface_p95_mm"] or 1e9))
            if best is None or key>best:
                best=key;best_epoch=epoch;passed=gate
                self.checkpoint(model,opt,epoch,"pilot_best")
            self.emit({"event":"residual_epoch","epoch":epoch,"epochs":self.report["epochs"],"loss":dict(losses),"gate_pass":gate,
                       "holdout":{k:v for k,v in val.items() if k!="rows"},"train":{k:v for k,v in train.items() if k!="rows"},"best_epoch":best_epoch})
            self.report.setdefault("evaluations",[]).append({"epoch":epoch,"holdout":val,"train":train,"gate":gate})
            self.save()
        self.sensitivity(model,hold,self.report["epochs"])
        state=torch.load(self.output/"pilot_best.pt",map_location="cpu",weights_only=True)
        model.load_state_dict(state["model"],strict=True)
        self.sensitivity(model,hold,best_epoch)
        self.report.update(complete=True,best_epoch=best_epoch,gate_pass=passed,stage2_authorized=False)
        self.emit({"event":"residual_complete","directory":str(self.output),"best_epoch":best_epoch,"gate_pass":passed,"stage2_authorized":False})

def main():
    exp=ResidualPilot(Path(os.environ["TF_PROJECT"]),Path(os.environ["TF_DB"]),Path(os.environ["TF_RESULTS"])/"fdg_spatial_residual")
    try:exp.run()
    finally:exp.save()

if __name__=="__main__":main()
