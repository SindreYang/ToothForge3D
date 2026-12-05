"""Export the exact original 220 molar cases, not sampled/cached training data."""
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from sindre.lmdb import Reader, Writer
from process.process import normalize_record
from process import DentalCase

def verify(raw, row):
    x = normalize_record(raw)
    group = hashlib.sha256(str(x.get("order_name","")).strip().encode()).hexdigest()
    digest = hashlib.sha256()
    for k,dtype in (("vertices","<f4"),("faces","<i8")):
        a = np.ascontiguousarray(x["design_mesh"][k], dtype=dtype)
        digest.update(np.asarray(a.shape,dtype="<i8").tobytes())
        digest.update(a.tobytes())
    assert group == row["group"] and digest.hexdigest() == row["mesh_digest"], "source record mismatch"
    assert DentalCase(x).target_fdi == row["fdi"], "FDI mismatch"

def main():
    project=Path(os.environ["TF_PROJECT"])
    source=Path("/mnt/c/Users/sindre/Downloads/网格生成_邻牙已分割_冠复原_5631.db")
    manifest=project/"outputs/regression/runs/46397310169-2/molar6/augmented_manifest.json"
    data=manifest.read_bytes()
    groups=defaultdict(list)
    for row in json.loads(data): groups[row["group"]].append(row)
    rows=[]
    for group,rs in sorted(groups.items()):
        row,=[r for r in rs if r["mode"]=="full"]
        assert all(all(r[k]==row[k] for k in ("source_index","split","fdi","mesh_digest","path")) for r in rs)
        rows.append(row)
    assert len(rows)==len({r["source_index"] for r in rows})==len({r["mesh_digest"] for r in rows})==220
    assert Counter((r["split"],r["fdi"]) for r in rows)==Counter({(s,f):n for s,n in (("train",50),("val",5)) for f in (16,26,36,46)})
    dest=project/"datasets/molar6_220.db"
    sidecar=dest.with_suffix(".json")
    tmp=dest.with_name(".molar6_220.partial.db")
    mapping=[{"index":i,**{k:r[k] for k in ("source_index","group","split","fdi","mesh_digest")}} for i,r in enumerate(rows)]
    with Reader(str(source)) as source_reader:
        source_count=len(source_reader)
        print(f"actual source count: {source_count}",flush=True)
        assert min(r["source_index"] for r in rows)>=0 and max(r["source_index"] for r in rows)<source_count, "source index outside database"
    metadata={"source_count":source_count,"selected_count":220,"manifest_sha256":hashlib.sha256(data).hexdigest(),"records":mapping}
    if not dest.exists():
        if tmp.exists():
            raise FileExistsError(f"unfinished export exists: {tmp}")
        with Reader(str(source)) as reader:
            assert len(reader)==source_count
            writer=Writer(str(tmp),map_size_limit=1024*100)
            try:
                schema=reader.get_meta("schema_version")
                if schema is not None: writer.put_meta("schema_version",schema)
                writer.put_meta("source_selection",metadata)
                for i,row in enumerate(rows):
                    raw=reader[int(row["source_index"])]
                    verify(raw,row)
                    writer.put_sample(raw)
                    if (i+1)%10==0:print(f"exported {i+1}/220",flush=True)
            finally: writer.close()
        with Reader(str(tmp)) as check:
            assert len(check)==220 and check.get_meta("source_selection")==metadata
            for i,row in enumerate(rows):verify(check[i],row)
        tmp.rename(dest)
        lock=Path(str(tmp)+"-lock")
        if lock.exists():lock.unlink()
    with Reader(str(dest)) as check:
        assert len(check)==220 and check.get_meta("source_selection")==metadata
        for i,row in enumerate(rows):verify(check[i],row)
    meta_tmp=sidecar.with_suffix(".json.tmp")
    meta_tmp.write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    meta_tmp.replace(sidecar)
    print(json.dumps({"event":"molar6_raw_export_complete","database":str(dest),"bytes":dest.stat().st_size,"mapping":str(sidecar),"count":220,"train":200,"validation":20}),flush=True)

if __name__=="__main__":main()
