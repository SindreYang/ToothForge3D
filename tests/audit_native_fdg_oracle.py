"""真实 FDG 原样解码对照：不运行神经网络，不修改原数据或训练。"""
import json
import os
from pathlib import Path
import numpy as np
import torch
from src.utils import CrownFDG, FDGConfig
from tests.prepare_v4_full50_cache import get_paths, save_json
from tests.audit_trellis_shape_vae import write_ply
from tests.audit_native_exported_geometry import audit, read_ply


def main():
    assert torch.cuda.device_count()==1 and "L40S" in torch.cuda.get_device_name(0)
    torch.cuda.set_per_process_memory_fraction(.08,0)
    root,digest,rows,_=get_paths()
    held=[r for r in rows if r["split"]=="val" and r["slot"]==0]
    assert len(held)==20 and len({r["group"] for r in held})==20
    source=Path(os.environ["TF_INFERENCE"])
    before=json.loads((source/"summary.json").read_text())
    assert before["complete"] and before["manifest_sha256"]==digest and before["models"]["Native"]["step"]==5005
    out=Path(os.environ["TF_RESULTS"])
    out.mkdir(parents=True,exist_ok=False)
    report={"manifest_sha256":digest,"comparison_step":5005,"rows":[],"errors":[],"complete":False}
    fdg=CrownFDG(FDGConfig(resolution=256))
    for i,row in enumerate(held,1):
        try:
            assert torch.cuda.mem_get_info()[0]>=8*1024**3,"GPU headroom insufficient"
            folder=source/f'case_{int(row["source_index"])}_FDI{row["fdi"]}'
            v,f=read_ply(folder/"reference.ply")
            dv,df=read_ply(folder/"native_vae.ply")
            m=np.load(folder/"margin.npy",allow_pickle=False)
            with np.load(root/(row["cache_key"]+".npz"),allow_pickle=False) as a:
                raw={k:a[k] for k in ("coords","dual_offsets","intersected","center_mm","scale_mm")}
            raw["resolution"]=256
            assert np.isfinite(raw["dual_offsets"]).all() and len(raw["coords"])
            with torch.no_grad():
                gv,gf=fdg.get_mesh(raw)
            gv,gf=gv.cpu().numpy(),gf.cpu().numpy()
            result={"case":i,"folder":folder.name,"oracle":audit(v,f,m,gv,gf),"native":audit(v,f,m,dv,df)}
            dest=out/folder.name
            dest.mkdir()
            write_ply(dest/"fdg_oracle.ply",gv,gf)
            report["rows"].append(result)
            print("FDG_ORACLE_CASE",json.dumps({k:v for k,v in result.items() if k!="folder"},allow_nan=False),flush=True)
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as e:
            report["errors"].append({"case":i,"type":type(e).__name__,"error":str(e)})
            print("FDG_ORACLE_ERROR",i,type(e).__name__,str(e),flush=True)
        save_json(out/"report.json",report)
    for name in ("oracle","native"):
        rs=[x[name] for x in report["rows"]]
        if rs:
            result={k:float(np.mean([x[k] for x in rs])) for k in ("surface_mean_mm","surface_p95_mm","surface_sample_max_mm")}
            result.update(margin_max_mm=float(np.mean([x["margin_to_surface"]["max_mm"] for x in rs])),
                          single_component=sum(x["topology"]["components"]==1 for x in rs),
                          no_nonmanifold=sum(x["topology"]["nonmanifold_edges"]==0 for x in rs),
                          no_orientation_conflicts=sum(x["topology"]["orientation_conflicts"]==0 for x in rs),
                          nonmanifold_edges_mean=float(np.mean([x["topology"]["nonmanifold_edges"] for x in rs])),
                          orientation_conflicts_mean=float(np.mean([x["topology"]["orientation_conflicts"] for x in rs])),
                          boundary_edges_mean=float(np.mean([x["topology"]["boundary_edges"] for x in rs])),
                          boundary_to_margin_p95_mm=float(np.mean([x["boundary"]["boundary_to_margin"]["p95_mm"] for x in rs if x["boundary"]])) if any(x["boundary"] for x in rs) else None)
            report[name]=result
    report["complete"]=len(report["rows"])==20 and not report["errors"]
    save_json(out/"report.json",report)
    print("FDG_ORACLE_SUMMARY",json.dumps({k:v for k,v in report.items() if k!="rows"},allow_nan=False),flush=True)
    assert report["complete"]


if __name__=="__main__":
    main()
