"""B4-A read-only topology isolation. No model or optimizer updates."""
import os,json,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from src.v4_latent import LatentGenerator,RESOLUTION
from src.trellis_shape_vae import load_official_shape_model,DECODER_NAME
from tests.prepare_v4_full50_cache import get_paths,save_json
from tests.train_v4_bc50 import get_batch
from tests.fit_v4_b3_guided import topology_set,prf,voxels
from tests.pilot_v4_d_watertight import evaluate
from tests.audit_trellis_shape_vae import write_ply
from trellis2.modules.sparse import SparseTensor
from trellis2.models.sc_vaes.sparse_unet_vae import SparseUnetVaeDecoder
from o_voxel.convert import flexible_dual_grid_to_mesh

THRESHOLDS=(-4.,-3.,-2.,-1.,-.5,0.,.5,1.,2.)
CAP=450000

def codes(x,r):
    x=x.long()
    return (x[...,0]*r+x[...,1])*r+x[...,2]

def children(coords):
    offset=torch.arange(8,device=coords.device)
    offset=torch.stack((offset%2,offset//2%2,offset//4%2),dim=-1)
    return coords[:,None,1:].long()*2+offset[None]

def contains(q,sorted_keys):
    return torch.isin(q,sorted_keys)

def rates(p,g):
    tp=int((p&g).sum());np_=int(p.sum());ng=int(g.sum())
    return {"pred":np_,"gt":ng,"tp":tp,"precision":tp/np_ if np_ else None,
            "recall":tp/ng if ng else None,"iou":tp/(np_+ng-tp) if np_+ng-tp else 1.}

@torch.no_grad()
def main():
    assert torch.cuda.device_count()==1 and "L40S" in torch.cuda.get_device_name(0)
    root,digest,rows,_=get_paths()
    project=Path(os.environ["TF_PROJECT"]);out=Path(os.environ["TF_RESULTS"]);out.mkdir(parents=True,exist_ok=True)
    row=next(r for r in rows if r["split"]=="train" and r["slot"]==0)
    with np.load(row["target"],allow_pickle=False) as t:v=t["vertices"];f=t["faces"];m=t["margin_line"]
    with np.load(root/(row["cache_key"]+".npz"),allow_pickle=False) as t:
        fdg={k:t[k] for k in ("coords","dual_offsets","intersected","center_mm","scale_mm","resolution")}
        lc=t["latent_coords"].astype(np.int32);latent=t["latent"]
        xyz=lc[:,1:].astype(np.int64)
        fdg["index"]=(xyz[:,0]*16+xyz[:,1])*16+xyz[:,2];fdg["latent"]=latent
    gt=torch.as_tensor(fdg["coords"],device="cuda",dtype=torch.int32)
    flags=torch.as_tensor(fdg["intersected"],device="cuda",dtype=torch.bool)
    gc=torch.as_tensor(lc,device="cuda",dtype=torch.int32)
    gz=torch.as_tensor(latent,device="cuda",dtype=torch.float32)
    gcoords={r:torch.unique(gt//(RESOLUTION//r),dim=0) for r in (16,32,64,128,256)}
    gkeys={r:codes(c,r).unique() for r,c in gcoords.items()}
    assert set(voxels(gc[:,1:]))==voxels(gcoords[16])
    gp,gq=topology_set(gt,flags)
    with np.load(row["file"],allow_pickle=False) as z:
        condition=(z["jaw_points"],z["jaw_labels"],z["margin_line"],int(z["jaw"]),int(z["target_position"]))
    batch,support,target,_=get_batch([row],[condition],{row["cache_key"]:fdg},[0])
    decoder=load_official_shape_model(DECODER_NAME,cache_dir=os.environ.get("HF_HOME")).cuda().eval().requires_grad_(False)
    decoder.set_resolution(RESOLUTION)
    for block in decoder.modules():
        if hasattr(block,"use_checkpoint"):block.use_checkpoint=False
    model=LatentGenerator().cuda().eval()
    pt=model.condition_encoder.point_encoder;original=pt.forward
    def fp32_points(x,p):
        with torch.autocast(device_type="cuda",enabled=False):return original(x.float(),p.float())
    pt.forward=fp32_points
    center=torch.as_tensor(fdg["center_mm"],device="cuda",dtype=torch.float32);scale=float(fdg["scale_mm"])
    report={"phase":"audit","manifest_sha256":digest,"thresholds":THRESHOLDS,"voxel_cap":CAP,"results":[],"complete":False}
    def save():save_json(out/"report.json",report)
    save()
    # Check official child-index ordering against its actual cached GT subdivision.
    from trellis2.modules.sparse import SparseSpatial2Channel
    h=SparseTensor(torch.zeros((len(gt),1),device="cuda"),torch.cat((torch.zeros_like(gt[:,:1]),gt),1))
    down=SparseSpatial2Channel(2).train()
    for r in (256,128,64,32):
        h=down(h)
        mask=contains(codes(children(h.coords),r),gkeys[r])
        assert torch.equal(mask,h.get_spatial_cache("subdivision")),(r,"child indexing")
        h=h.replace(torch.zeros((len(h.coords),1),device="cuda"))
    def run(label,c,z,thresholds=(0.,0.,0.,0.),oracle=()):
        d={"arm":label,"thresholds":thresholds,"oracle_layers":list(oracle),"layers":{}}
        hooks=[]
        start=time.perf_counter()
        def hook_for(i):
            r=32*2**i
            def hook(module,args,sub):
                child=children(sub.coords)
                truth=contains(codes(child,r),gkeys[r])
                raw=sub.feats.float()
                raw_positive=raw[truth];raw_negative=raw[~truth]
                info={"parent_count":len(sub.coords),"candidate_true":int(truth.sum()),
                      "all_gt_children":len(gcoords[r]),"threshold_scan":[{"logit":t,**rates(raw>t,truth)} for t in THRESHOLDS]}
                for key,vals in (("positive_logits",raw_positive),("negative_logits",raw_negative)):
                    info[key]=[float(x) for x in torch.quantile(vals,torch.tensor([0.,.1,.5,.9,1.],device="cuda"))] if vals.numel() else []
                selected=truth if r in oracle else raw>thresholds[i]
                info["selected"]=rates(selected,truth)
                info["global_recall"]=int((selected&truth).sum())/len(gcoords[r])
                d["layers"][str(r)]=info
                assert selected.any(),f"empty stage {r}"
                assert int(selected.sum())<=CAP,f"voxel cap at {r}"
                if r in oracle:return sub.replace(torch.where(truth,torch.ones_like(sub.feats),-torch.ones_like(sub.feats)))
                return sub.replace((raw-thresholds[i]).to(sub.feats.dtype))
            return hook
        try:
            for i in range(4):hooks.append(decoder.blocks[i][-1].to_subdiv.register_forward_hook(hook_for(i)))
            # Fresh SparseTensor is essential: cached GT routing would bypass threshold.
            h,subs=SparseUnetVaeDecoder.forward(decoder,SparseTensor(z.contiguous(),c.contiguous()),return_subs=True)
            xyz=h.coords[:,1:]
            d["final_voxels"]=prf(voxels(xyz),voxels(gt))
            x=h.feats.float()
            off=(1+2*decoder.voxel_margin)*x[:,:3].sigmoid()-decoder.voxel_margin
            ff=x[:,3:6]>0
            pp,pq=topology_set(xyz,ff)
            d["intersection"]=prf(pp,gp);d["quads"]=prf(pq,gq)
            d["four_neighbor_rate"]=len(pq)/max(1,len(pp))
            if pq:
                vv,faces=flexible_dual_grid_to_mesh(xyz.contiguous(),off,ff,F.softplus(x[:,6:7]).clamp_min(1e-6),aabb=[[-.5]*3,[.5]*3],grid_size=RESOLUTION,train=False)
                assert len(faces)==2*len(pq),"quad count mismatch"
                used,inv=torch.unique(faces.reshape(-1).long(),sorted=True,return_inverse=True)
                vv=vv[used]*scale+center;faces=inv.reshape(-1,3)
                d["geometry"]=evaluate(v,f,m,vv,faces)
                write_ply(out/(label+".ply"),vv.cpu().numpy(),faces.cpu().numpy())
        except Exception as e:
            d["error"]=str(e)
        finally:
            for hook in hooks:hook.remove()
        d["seconds"]=time.perf_counter()-start
        report["results"].append(d);save()
        print("B4_AUDIT",json.dumps(d,allow_nan=False),flush=True)
        return d
    oracle=run("oracle_latent",gc,gz)
    assert "geometry" in oracle,"official latent baseline failed"
    sources={
        "B2":project/"outputs/regression/runs/v4-b2-5000-47530876513/last.pt",
        "B3":project/"outputs/regression/runs/v4-b3-guided-47534164259-1/last.pt",
        "B3NV":project/"outputs/regression/runs/v4-b3-nvdiffrast-47535736335-1/last.pt",
    }
    for name,path in sources.items():
        state=torch.load(path,map_location="cpu",weights_only=False)
        assert state["step"]==(5000 if name=="B2" else 2000)
        model.load_state_dict(state["model"],strict=True)
        mean=state["latent_mean"].cuda().float();std=state["latent_std"].cuda().float()
        del state
        with torch.autocast(device_type="cuda",dtype=torch.bfloat16):logits,pred=model(batch)
        c,z=model.get_sparse(logits,pred,mean,std)
        gt_index=(gc[:,1].long()*16+gc[:,2].long())*16+gc[:,3].long()
        z_gt=pred[0,gt_index].float()*std+mean
        base=run(name+"_default",c,z)
        assert "geometry" in base,(name,"default decode failed")
        run(name+"_gt_support",gc,z_gt)
        if name=="B3NV":
            for t in (-.5,-1.,-2.,-3.,-4.):
                run(f"{name}_late_{abs(t):g}",c,z,(0.,0.,t,t))
            for layers in ((128,),(256,),(128,256),(32,64,128),(32,64,128,256)):
                run(name+"_oracle_"+"_".join(map(str,layers)),gc,z_gt,oracle=layers)
    report["complete"]=True;report["phase"]="complete";save()
    print("B4_COMPLETE",len(report["results"]),flush=True)

if __name__=="__main__":main()
