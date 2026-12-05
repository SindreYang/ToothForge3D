"""Three-case isolation of raw FDG, oracle VAE, predicted support and latent.
GT features at predicted-only coordinates are unavailable: the support-only
test uses the intersection with oracle support, explicitly reported.
All decoded meshes are raw, with no hole filling or smoothing.
"""
import os,json,random
from pathlib import Path
import numpy as np
import torch
from PIL import Image,ImageDraw
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from src.utils import CrownFDG,FDGConfig
from src.v4_latent import LatentGenerator,RESOLUTION,make_targets
from src.trellis_shape_vae import OfficialShapeVAE,load_official_shape_model,DECODER_NAME
from tests.prepare_v4_full50_cache import get_paths,save_json
from tests.audit_trellis_shape_vae import measure,write_ply
from tests.infer_v4_b_full50 import render

def connectivity(v,f):
    edges=np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1)
    _,inv,counts=np.unique(edges,axis=0,return_inverse=True,return_counts=True)
    ids=np.tile(np.arange(len(f)),3);o=np.argsort(inv,kind="stable")
    a,b=o[:-1],o[1:];same=inv[a]==inv[b];a=ids[a[same]];b=ids[b[same]]
    n,labels=connected_components(coo_matrix((np.ones(len(a)),(a,b)),shape=(len(f),len(f))).tocsr(),directed=False)
    t=v[f];area=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)*.5
    totals=np.bincount(labels,weights=area)
    return dict(vertices=len(v),faces=len(f),components=int(n),largest_area_fraction=float(totals.max()/max(totals.sum(),1e-12)),boundary_edges=int((counts==1).sum()))

def main():
    root,digest,rows,unique=get_paths()
    project=Path(os.environ["TF_PROJECT"])
    out=Path(os.environ["TF_RESULTS"]);out.mkdir(parents=True,exist_ok=True)
    held=sorted([r for r in rows if r["split"]=="val" and r["slot"]==0],key=lambda r:(r["fdi"],r["source_index"]))
    assert len(held)==20
    # Fixed independent cases spanning upper and lower teeth, no cherry picking.
    cases=[held[i] for i in (0,5,10)]
    state=torch.load(project/"outputs/regression/runs/v4-full50-geometry-47378099734/best.pt",map_location="cpu",weights_only=False)
    assert state["contract"]["mode"]=="geometry" and state["contract"]["manifest_sha256"]==digest
    mean=state["latent_mean"].cuda().float();std=state["latent_std"].cuda().float()
    model=LatentGenerator().cuda().eval();model.load_state_dict(state["model"],strict=True)
    epoch=int(state["epoch"]);del state
    point=model.condition_encoder.point_encoder
    original=point.forward
    def fp32_points(x,p):
        with torch.autocast(device_type="cuda",enabled=False):return original(x.float(),p.float())
    point.forward=fp32_points
    decoder=load_official_shape_model(DECODER_NAME,cache_dir=os.environ.get("HF_HOME")).cuda().eval().requires_grad_(False)
    vae=OfficialShapeVAE(torch.nn.Identity(),decoder)
    converter=CrownFDG(FDGConfig(resolution=RESOLUTION))
    names=("reference","native_fdg","oracle_vae","gt_support_pred_latent","intersect_support_gt_latent","predicted")
    report={"checkpoint_epoch":epoch,"cases":[],"notes":"intersection excludes false-positive support; not full predicted-support oracle"}
    for i,row in enumerate(cases):
        random.seed(20261204+i);np.random.seed(20261204+i);torch.manual_seed(20261204+i);torch.cuda.manual_seed_all(20261204+i)
        name=f"case_{i+1:02d}_{row['fdi']}";folder=out/name;folder.mkdir(exist_ok=True)
        with np.load(row["target"],allow_pickle=False) as t:
            v=t["vertices"];f=t["faces"];m=t["margin_line"]
        with np.load(root/(row["cache_key"]+".npz"),allow_pickle=False) as z:
            coords=torch.as_tensor(z["latent_coords"],device="cuda",dtype=torch.int32)
            raw=torch.as_tensor(z["latent"],device="cuda",dtype=torch.float32)
            center=z["center_mm"];scale=float(z["scale_mm"])
            fdg={k:z[k] for k in ("coords","dual_offsets","intersected","center_mm","scale_mm","resolution")}
        with np.load(row["file"],allow_pickle=False) as z:
            line=z["margin_line"];assert np.array_equal(line,m)
            batch=dict(jaw_points=torch.as_tensor(z["jaw_points"],device="cuda")[None],
                       jaw_labels=torch.as_tensor(z["jaw_labels"],device="cuda")[None],
                       margin_line=torch.as_tensor(line,device="cuda")[None],
                       jaw=torch.tensor([int(z["jaw"])],device="cuda"),
                       target_position=torch.tensor([int(z["target_position"])],device="cuda"),
                       view_features=torch.zeros(1,3,4,768,device="cuda"),
                       view_mask=torch.zeros(1,3,device="cuda",dtype=torch.bool))
        with torch.no_grad(),torch.autocast(device_type="cuda",dtype=torch.bfloat16):
            logits,pred=model(batch)
        gt,_=make_targets(coords,raw);active=logits.float()>0
        xyz=coords[:,1:].long();idx=(xyz[:,0]*16+xyz[:,1])*16+xyz[:,2]
        keep=active[0,idx]
        pc,pf=model.get_sparse(logits,pred,mean,std)
        item={"case":name,"gt_tokens":len(coords),"pred_tokens":len(pc),"overlap_tokens":int(keep.sum()),"modes":{},"errors":[]}
        meshes={}
        def register(mode,dv,df):
            dv=torch.as_tensor(dv);df=torch.as_tensor(df)
            vv=dv.cpu().numpy();ff=df.cpu().numpy()
            mesh=connectivity(vv,ff)
            if mode!="reference":mesh.update(measure(v,f,m,dv,df))
            item["modes"][mode]=mesh;meshes[mode]=(vv,ff)
            write_ply(folder/(mode+".ply"),vv,ff)
            print("B_ISOLATE",name,mode,json.dumps(mesh,allow_nan=False),flush=True)
        register("reference",v,f)
        try:register("native_fdg",*converter.get_mesh(fdg))
        except Exception as e:item["errors"].append({"mode":"native_fdg","error":str(e)})
        for mode,c,x in (("oracle_vae",coords,raw),("gt_support_pred_latent",coords,pred[0,idx].float()*std+mean),
                         ("intersect_support_gt_latent",coords[keep],raw[keep]),("predicted",pc,pf)):
            try:register(mode,*vae.decode_latent(c,x,resolution=RESOLUTION,center_mm=center,scale_mm=scale))
            except Exception as e:item["errors"].append({"mode":mode,"error":str(e)})
        points=np.concatenate([m,v]);mid=(points.min(0)+points.max(0))/2;extent=max(np.ptp(points,axis=0).max()*1.5,1.)
        titles=("Reference","Native FDG","GT latent + GT support","Pred latent + GT support","GT latent + support intersection","Pred latent + pred support")
        size=300
        sheet=Image.new("RGB",(size*3,(size+48)*4),"white");draw=ImageDraw.Draw(sheet)
        for k,mode in enumerate(names):
            for j,angle in enumerate((45,135)):
                x=(k%3)*size;y=(k//3*2+j)*(size+48)
                draw.text((x+8,y+5),titles[k],fill="black")
                if mode in meshes:
                    vv,ff=meshes[mode];met=item["modes"][mode]
                    draw.text((x+8,y+22),f"Components: {met['components']} | Main area: {met['largest_area_fraction']:.1%}",fill="black")
                    sheet.paste(render(vv,ff,m,mid,extent,angle,size),(x,y+48))
                else:draw.text((x+8,y+48),"FAILED",fill="red")
        sheet.save(folder/"comparison.png")
        report["cases"].append(item);save_json(out/"report.json",report)
    print("B_ISOLATE_SUMMARY",json.dumps([{"case":c["case"],"errors":c["errors"],"modes":{k:{m:v.get(m) for m in ("faces","components","largest_area_fraction","surface_p95_mm","boundary_to_margin_p95_mm")} for k,v in c["modes"].items()}} for c in report["cases"]]),flush=True)
    if any(c["errors"] for c in report["cases"]):raise RuntimeError("some diagnostic modes failed; inspect report")

if __name__=="__main__":main()
