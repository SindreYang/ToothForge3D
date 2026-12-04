"""Measure official shape VAE reconstruction on independent original crown cases."""
import hashlib
import json
import os
from pathlib import Path
from collections import Counter
from time import perf_counter
import numpy as np
import torch
from scipy.spatial import cKDTree
from src.utils import CrownFDG, FDGConfig
from src.trellis_shape_vae import OfficialShapeVAE, MODEL_REVISION


def write_ply(path, v, f):
    v=np.asarray(v,dtype="<f4")
    f=np.asarray(f,dtype="<i4")
    faces=np.empty(len(f),dtype=[("n","u1"),("v","<i4",(3,))])
    faces["n"]=3;faces["v"]=f
    with path.open("wb") as stream:
        stream.write(("ply\nformat binary_little_endian 1.0\n"
                      f"element vertex {len(v)}\nproperty float x\nproperty float y\nproperty float z\n"
                      f"element face {len(f)}\nproperty list uchar int vertex_indices\nend_header\n").encode())
        stream.write(v.tobytes());stream.write(faces.tobytes())


def measure(v,f,margin,dv,df):
    result=CrownFDG.get_roundtrip_geometry(v,f,margin,dv,df)
    points=dv.cpu().numpy();faces=df.cpu().numpy()
    edges,counts=np.unique(np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1),
                           axis=0,return_counts=True)
    boundary=edges[counts==1]
    result["boundary_to_margin_p95_mm"]=None
    result["margin_to_boundary_p95_mm"]=None
    if len(boundary):
        a,b=points[boundary[:,0]],points[boundary[:,1]]
        bp=np.concatenate([a*(1-t)+b*t for t in np.linspace(0,1,16)])
        line=np.concatenate([margin*(1-t)+np.roll(margin,-1,axis=0)*t for t in np.linspace(0,1,16)])
        result["boundary_to_margin_p95_mm"]=float(np.quantile(cKDTree(line).query(bp)[0],.95))
        result["margin_to_boundary_p95_mm"]=float(np.quantile(cKDTree(bp).query(line)[0],.95))
    return result


def main():
    project=Path(os.environ["TF_PROJECT"])
    db=Path(os.environ["TF_DB"])
    out=Path(os.environ["TF_RESULTS"]);out.mkdir(parents=True,exist_ok=True)
    raw=(project/"datasets/augmented_manifest.json").read_bytes()
    digest=hashlib.sha256(raw).hexdigest()
    sidecar=json.loads(db.with_suffix(".json").read_text())
    assert sidecar["manifest_sha256"]==digest
    mapping={int(e["source_index"]):int(e["index"]) for e in sidecar["records"]}
    assert len(mapping)==220 and len(set(mapping.values()))==220
    rows=[r for r in json.loads(raw) if r["mode"]=="full"]
    assert len(rows)==220 and len({r["group"] for r in rows})==220
    hold=sorted([r for r in rows if r["split"]=="val"],key=lambda r:(r["fdi"],r["source_index"]))
    assert Counter(int(r["fdi"]) for r in hold)=={16:5,26:5,36:5,46:5}
    assert torch.cuda.device_count()==1 and "L40S" in torch.cuda.get_device_name(0)
    model=OfficialShapeVAE.from_pretrained(cache_dir=os.environ.get("HF_HOME")).cuda().eval()
    print("OFFICIAL_SHAPE_VAE_LOADED",MODEL_REVISION,
          "encoder_parameters",sum(p.numel() for p in model.encoder.parameters()),
          "decoder_parameters",sum(p.numel() for p in model.decoder.parameters()),flush=True)
    report={"manifest_sha256":digest,"model_revision":MODEL_REVISION,"source":"verified_original_frame",
            "training":False,"rows":[],"errors":[]}
    def save():
        tmp=out/"report.tmp"
        tmp.write_text(json.dumps(report,indent=2,allow_nan=False));tmp.replace(out/"report.json")
    for row in hold:
        idx=int(row["source_index"]);fdi=int(row["fdi"])
        suffix=str(row["path"]).split("/outputs/",1)[-1]
        path=project/"outputs"/suffix
        adapted=project/"outputs/regression/runs/46387404988-1/molar6/adapted"/f"{mapping[idx]:03d}.npz"
        try:
            with np.load(path,allow_pickle=False) as z, np.load(adapted,allow_pickle=False) as a:
                for key in ("margin","scan","target_points"):
                    assert np.array_equal(z[key],a[key]),f"identity mismatch: {key}"
                v=np.asarray(z["vertices"],np.float32);f=np.asarray(z["faces"],np.int64)
                margin=np.asarray(z["margin"],np.float32)
            case=out/f"{fdi}_{idx}";case.mkdir(exist_ok=True)
            write_ply(case/"reference.ply",v,f)
        except Exception as exc:
            report["errors"].append({"fdi":fdi,"source_index":idx,"error":str(exc)})
            save();continue
        for resolution in (128,256):
            try:
                converter=CrownFDG(FDGConfig(resolution=resolution))
                fdg=converter.get_fdg(v,f,margin,cut_closed=False)
                baseline=converter.get_mesh(fdg)
                base=measure(v,f,margin,*baseline)
                del baseline
                torch.cuda.reset_peak_memory_stats()
                started=perf_counter()
                coords,feats=model.encode_fdg(fdg)
                torch.cuda.synchronize();encode_seconds=perf_counter()-started
                started=perf_counter()
                dv,df=model.decode_latent(coords,feats,resolution=resolution,
                                          center_mm=fdg["center_mm"],scale_mm=fdg["scale_mm"])
                torch.cuda.synchronize();decode_seconds=perf_counter()-started
                peak=torch.cuda.max_memory_allocated()/2**20
                metrics=measure(v,f,margin,dv,df)
                write_ply(case/f"vae_{resolution}.ply",dv.cpu().numpy(),df.cpu().numpy())
                np.savez_compressed(case/f"latent_{resolution}.npz",coords=coords.cpu().numpy(),
                                    feats=feats.float().cpu().numpy(),center_mm=fdg["center_mm"],
                                    scale_mm=fdg["scale_mm"],resolution=resolution)
                good=(metrics["surface_p95_mm"]<=.15 and metrics["margin_to_surface_max_mm"]<=.3
                      and metrics["boundary_to_margin_p95_mm"] is not None
                      and metrics["boundary_to_margin_p95_mm"]<=.3
                      and metrics["margin_to_boundary_p95_mm"]<=.3)
                item={"fdi":fdi,"source_index":idx,"resolution":resolution,"latent_tokens":len(coords),
                      "latent_channels":feats.shape[1],"offset_min":float(fdg["dual_offsets"].min()),
                      "offset_max":float(fdg["dual_offsets"].max()),"baseline":base,"vae":metrics,
                      "research_geometry_gate":bool(good),"encode_seconds":encode_seconds,
                      "decode_seconds":decode_seconds,"peak_mib":peak}
                report["rows"].append(item)
                print("SHAPE_VAE_CASE",json.dumps(item,allow_nan=False),flush=True)
                del coords,feats,dv,df
            except Exception as exc:
                report["errors"].append({"fdi":fdi,"source_index":idx,"resolution":resolution,"error":str(exc)})
                print("SHAPE_VAE_ERROR",report["errors"][-1],flush=True)
                if isinstance(exc,torch.cuda.OutOfMemoryError):torch.cuda.empty_cache()
            finally:save()
    report["summary"]={str(r):{"cases":len(items),"geometry_gate":sum(x["research_geometry_gate"] for x in items),
                                   "strict_topology":sum(x["vae"]["topology_pass"] for x in items),
                                   "mean_surface_p95_mm":float(np.mean([x["vae"]["surface_p95_mm"] for x in items])) if items else None}
                       for r in (128,256) for items in [[x for x in report["rows"] if x["resolution"]==r]]}
    save()
    print("SHAPE_VAE_SUMMARY",json.dumps(report["summary"]), "errors",len(report["errors"]),flush=True)
    if len(report["rows"])!=40 or report["errors"]:
        raise RuntimeError("incomplete reconstruction audit")

if __name__=="__main__":
    main()
