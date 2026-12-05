"""Shared immutable V4 FDG/latent cache for the paired 50-epoch experiment."""
import hashlib
import json
import multiprocessing as mp
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from src.trellis_shape_vae import (OfficialShapeVAE, load_official_shape_model,
    ENCODER_NAME, MODEL_REVISION, ENCODER_CONFIG_REVISION)
from src.utils import CrownFDG, FDGConfig
from src.v4_latent import RESOLUTION, make_targets

POLICY="v4_d_watertight_cache_v1"
AUG="v4_z_only_roll4_open_crown_v1"

def save_json(path,obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False))
    tmp.replace(path)

def get_paths():
    project=Path(os.environ["TF_PROJECT"])
    digest=hashlib.sha256((project/"datasets/augmented_manifest.json").read_bytes()).hexdigest()
    source=project/"outputs/training"/AUG/digest[:16]/"inventory.json"
    inv=json.loads(source.read_text())
    assert inv["complete"] and not inv["errors"] and inv["manifest_sha256"]==digest
    rows=sorted(inv["entries"],key=lambda x:(int(x["source_index"]),int(x["slot"])))
    assert Counter(r["split"] for r in rows)=={"train":3640,"val":365}
    assert len({r["group"] for r in rows if r["split"]=="train"})==200
    assert len({r["group"] for r in rows if r["split"]=="val"})==20
    assert not ({r["group"] for r in rows if r["split"]=="train"}&{r["group"] for r in rows if r["split"]=="val"})
    unique={}
    for r in rows:
        key=f'{r["source_index"]}_{r["roll_index"]}'
        target=Path(r["target"])
        assert target.is_file() and Path(r["file"]).is_file()
        if key in unique:
            assert unique[key]["target"]==r["target"] and unique[key]["split"]==r["split"]
        else:unique[key]=r
        r["cache_key"]=key
    assert len(unique)==880
    root=project/"outputs/training"/POLICY/digest[:16]
    root.mkdir(parents=True,exist_ok=True)
    return root,digest,rows,unique

def convert(item):
    from tests.pilot_v4_d_watertight import cap,ClosedFDG
    key,row=item
    try:
        torch.set_num_threads(1)
        with np.load(row["target"],allow_pickle=False) as t:
            assert int(t["source_index"])==int(row["source_index"])
            assert int(t["fdi"])==int(row["fdi"])
            cv,cf,q=cap(t["vertices"],t["faces"])
            fdg=ClosedFDG(FDGConfig(resolution=RESOLUTION)).get_fdg(cv,cf,t["margin_line"],cut_closed=False)
            fdg["closed_vertices"]=cv;fdg["closed_faces"]=cf
            fdg["cap_method"]=q["method"]
        return key,fdg,None
    except Exception as e:
        return key,None,str(e)

def main():
    root,digest,rows,unique=get_paths()
    assert torch.cuda.device_count()==1
    inventory=root/"inventory.json"
    contract={"policy":POLICY,"manifest_sha256":digest,"resolution":RESOLUTION,
              "weight_revision":MODEL_REVISION,"encoder_config_revision":ENCODER_CONFIG_REVISION}
    if inventory.exists():
        existing=json.loads(inventory.read_text())
        if existing.get("complete") and all(existing.get(k)==v for k,v in contract.items()):
            assert len(existing["targets"])==880 and all((root/(k+".npz")).is_file() for k in unique)
            print("D_CACHE_REUSE",len(unique),flush=True);return
    encoder=load_official_shape_model(ENCODER_NAME,cache_dir=os.environ.get("HF_HOME")).cuda()
    vae=OfficialShapeVAE(encoder,torch.nn.Identity()).eval()
    errors=[];completed=[]
    # Atomic cache records are reusable only with an exact matching contract.
    stamp=json.dumps(contract,sort_keys=True)
    remaining=[]
    for key,row in unique.items():
        path=root/(key+".npz")
        if path.exists():
            try:
                with np.load(path,allow_pickle=False) as z:
                    assert str(z["contract"])==stamp and z["latent"].shape[1]==32
                    assert z["latent_coords"].shape==(len(z["latent"]),4) and len(z["latent"])
                completed.append(key);continue
            except Exception:
                pass
        remaining.append((key,row))
    def report(complete=False):
        save_json(inventory,{**contract,"complete":complete,"targets":completed,
                            "errors":errors,"counts":{"train":3640,"val":365}})
    report()
    # Four CPU producers overlap official O-Voxel conversion with one GPU encoder.
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context("spawn")) as pool:
        for key,fdg,error in pool.map(convert,remaining,chunksize=1):
            try:
                if error:raise ValueError(error)
                coords,feats=vae.encode_fdg({k:v for k,v in fdg.items() if k not in ("closed_vertices","closed_faces","cap_method")})
                make_targets(coords,feats)
                path=root/(key+".npz");tmp=path.with_suffix(".tmp")
                with tmp.open("wb") as stream:
                    np.savez(stream,contract=stamp,latent_coords=coords.cpu().numpy(),
                             latent=feats.float().cpu().numpy(),**fdg)
                tmp.replace(path);completed.append(key)
            except Exception as exc:
                errors.append({"key":key,"error":str(exc)})
                print("V4_CACHE_ERROR",errors[-1],flush=True)
                if isinstance(exc,torch.cuda.OutOfMemoryError):torch.cuda.empty_cache()
            if (len(completed)+len(errors))%20==0 or error:
                report()
                print("V4_CACHE_PROGRESS",len(completed),"/",len(unique),"errors",len(errors),flush=True)
    report()
    if errors or len(completed)!=880:raise RuntimeError("shared V4 target cache incomplete")
    # Channel statistics over unique training targets ONLY, not augmented copies or validation.
    total=np.zeros(32,np.float64);squares=total.copy();count=0
    for key,row in unique.items():
        if row["split"]!="train":continue
        with np.load(root/(key+".npz"),allow_pickle=False) as z:
            x=z["latent"].astype(np.float64);total+=x.sum(0);squares+=(x*x).sum(0);count+=len(x)
    mean=total/count;std=np.maximum(np.sqrt(np.maximum(squares/count-mean**2,0)),.01)
    save_json(root/"statistics.json",{"mean":mean.tolist(),"std":std.tolist(),"tokens":count,**contract})
    report(True)
    print("V4_CACHE_COMPLETE",len(completed),"train_tokens",count,flush=True)

if __name__=="__main__":main()
