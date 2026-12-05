"""Independent B-arm inference from the saved best/last checkpoints.
No target geometry or teacher routing may enter model or decoder.
"""
import json, os, random
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from src.utils import CrownFDG,FDGConfig
from src.v4_latent import LatentGenerator,ARCHITECTURE,RESOLUTION
from src.trellis_shape_vae import OfficialShapeVAE,load_official_shape_model,DECODER_NAME
from tests.prepare_v4_full50_cache import get_paths,save_json
from tests.audit_trellis_shape_vae import measure,write_ply

def render(v,f,margin,center,extent,azimuth,size=240):
    # Same orthographic view, scale, and lighting for the three crown surfaces.
    a=np.deg2rad(azimuth);e=np.deg2rad(24.)
    eye=np.array([np.cos(e)*np.cos(a),np.cos(e)*np.sin(a),np.sin(e)])
    right=np.array([-np.sin(a),np.cos(a),0.])
    up=np.cross(eye,right)
    def project(p):
        q=p-center
        return np.stack([q@right,-q@up,q@eye],axis=1)
    p=project(v)
    xy=p[:,:2]*(size*.82/extent)+size/2
    img=Image.new("RGB",(size,size),(242,244,246));d=ImageDraw.Draw(img)
    tri=v[f]
    n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-10)
    light=(eye+up*.7+right*.3);light/=np.linalg.norm(light)
    intensity=np.clip(.45+.55*np.abs(n@light),0,1)
    colors=np.stack([228*intensity,219*intensity,198*intensity],axis=1).astype(int)
    # Painter depth ordering is a visualization aid, not a geometry metric.
    for i in np.argsort(p[f,2].mean(1)):
        d.polygon([tuple(x) for x in xy[f[i]]],fill=tuple(colors[i]))
    q=project(margin)[:,:2]*(size*.82/extent)+size/2
    d.line([tuple(x) for x in np.r_[q,q[:1]]],fill=(20,125,164),width=2)
    return img

def main():
    root,digest,rows,unique=get_paths()
    project=Path(os.environ["TF_PROJECT"])
    src=project/"outputs/regression/runs/v4-full50-geometry-47378099734"
    out=Path(os.environ["TF_RESULTS"]);out.mkdir(parents=True,exist_ok=True)
    report=json.loads((src/"report.json").read_text())
    assert report["complete"] and len(report["history"])==50
    held=sorted([r for r in rows if r["split"]=="val" and r["slot"]==0],key=lambda r:(r["fdi"],r["source_index"]))
    assert len(held)==20 and len({r["group"] for r in held})==20
    decoder=load_official_shape_model(DECODER_NAME,cache_dir=os.environ.get("HF_HOME")).cuda().eval().requires_grad_(False)
    vae=OfficialShapeVAE(torch.nn.Identity(),decoder)
    model=LatentGenerator().cuda().eval()
    point=model.condition_encoder.point_encoder
    original=point.forward
    def fp32_points(x,p):
        with torch.autocast(device_type="cuda",enabled=False):return original(x.float(),p.float())
    point.forward=fp32_points
    amp=torch.cuda.is_bf16_supported()
    results={"source_run":47378099734,"cases":20,"weights":{},"errors":[]}
    all_meshes={}
    for name in ("best","last"):
        checkpoint=src/(name+".pt")
        assert checkpoint.is_file(),str(checkpoint)
        state=torch.load(checkpoint,map_location="cpu",weights_only=False)
        contract=state["contract"]
        assert contract["architecture"]==ARCHITECTURE and contract["manifest_sha256"]==digest and contract["mode"]=="geometry"
        model.load_state_dict(state["model"],strict=True)
        mean=state["latent_mean"].cuda().float();std=state["latent_std"].cuda().float()
        epoch=int(state["epoch"]);del state
        summary={"epoch":epoch,"rows":[],"errors":[]}
        results["weights"][name]=summary
        folder=out/name;folder.mkdir(exist_ok=True)
        for i,row in enumerate(held):
            case=f"case_{i+1:02d}_{row['fdi']}"
            try:
                random.seed(20261204+i);np.random.seed(20261204+i);torch.manual_seed(20261204+i);torch.cuda.manual_seed_all(20261204+i)
                with np.load(row["file"],allow_pickle=False) as z:
                    assert int(z["source_index"])==int(row["source_index"])
                    line=z["margin_line"].copy()
                    batch=dict(jaw_points=torch.as_tensor(z["jaw_points"],device="cuda")[None],
                               jaw_labels=torch.as_tensor(z["jaw_labels"],device="cuda")[None],
                               margin_line=torch.as_tensor(line,device="cuda")[None],
                               jaw=torch.tensor([int(z["jaw"])],device="cuda"),
                               target_position=torch.tensor([int(z["target_position"])],device="cuda"),
                               view_features=torch.zeros(1,3,4,768,device="cuda"),
                               view_mask=torch.zeros(1,3,device="cuda",dtype=torch.bool))
                center,scale=CrownFDG(FDGConfig(resolution=RESOLUTION)).get_condition_frame(line)
                torch.cuda.synchronize();started=perf_counter()
                with torch.no_grad(),torch.autocast(device_type="cuda",dtype=torch.bfloat16,enabled=amp):
                    logits,feat=model(batch)
                coords,raw=model.get_sparse(logits,feat,mean,std)
                dv,df=vae.decode_latent(coords,raw,resolution=RESOLUTION,center_mm=center,scale_mm=scale)
                torch.cuda.synchronize();seconds=perf_counter()-started
                # Ground truth is loaded only AFTER inference for evaluation.
                with np.load(row["target"],allow_pickle=False) as t:
                    v=t["vertices"];f=t["faces"];m=t["margin_line"]
                    assert np.array_equal(m,line)
                geom=measure(v,f,m,dv,df)
                pv=dv.cpu().numpy();pf=df.cpu().numpy()
                write_ply(folder/(case+".ply"),pv,pf)
                all_meshes.setdefault(case,{"reference":(v,f),"margin":m})[name]=(pv,pf)
                item={"case":case,"fdi":row["fdi"],"seconds":seconds,"latent_tokens":len(coords),**geom}
                summary["rows"].append(item)
                print("V4_B_INFER",name,json.dumps(item,allow_nan=False),flush=True)
            except Exception as exc:
                summary["errors"].append({"case":case,"error":str(exc)})
                print("V4_B_INFER_ERROR",name,case,str(exc),flush=True)
            save_json(out/"report.json",results)
        rr=summary["rows"]
        summary["summary"]={"cases":len(rr),"mean_surface_p95_mm":float(np.mean([x["surface_p95_mm"] for x in rr])) if rr else None,
                            "mean_margin_max_mm":float(np.mean([x["margin_to_surface_max_mm"] for x in rr])) if rr else None,
                            "topology_pass":sum(x["topology_pass"] for x in rr),
                            "mean_seconds":float(np.mean([x["seconds"] for x in rr])) if rr else None}
        save_json(out/"report.json",results)
    previews=out/"previews";previews.mkdir(exist_ok=True)
    # Store only local de-identified case-index visualizations, no scans.
    for start in range(0,20,5):
        cases=[f"case_{i+1:02d}_{held[i]['fdi']}" for i in range(start,start+5)]
        for angle,label in [(45,"oblique"),(135,"reverse")]:
            size=240;w=3*size+120;h=48+5*(size+10)
            sheet=Image.new("RGB",(w,h),"white");draw=ImageDraw.Draw(sheet)
            for j,name in enumerate(("Reference","Best checkpoint","Epoch 50")):draw.text((120+j*size+10,18),name,fill="black")
            for j,case in enumerate(cases):
                y=48+j*(size+10);draw.text((6,y+10),case,fill="black")
                meshes=all_meshes.get(case)
                if meshes is None:continue
                rv,rf=meshes["reference"];m=meshes["margin"]
                points=np.concatenate([m,rv]);center=(points.min(0)+points.max(0))/2;extent=max(np.ptp(points,axis=0).max()*1.5,1.)
                for k,mode in enumerate(("reference","best","last")):
                    if mode not in meshes:continue
                    v,f=meshes[mode];sheet.paste(render(v,f,m,center,extent,angle,size),(120+k*size,y))
            sheet.save(previews/f"{label}_{start+1:02d}-{start+5:02d}.png")
    print("V4_B_INFER_SUMMARY",json.dumps({k:v["summary"] for k,v in results["weights"].items()}),flush=True)
    if any(v["errors"] or len(v["rows"])!=20 for v in results["weights"].values()):raise RuntimeError("inference incomplete")

if __name__=="__main__":main()
