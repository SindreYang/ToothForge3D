"""CPU-only V4 Z-aligned data augmentation. No training or latent encoding."""
import hashlib
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from src.z_only_frame import get_z_only_frame

POLICY="v4_z_only_roll4_open_crown_v1"
MODES=("resample","near_crop","half_context","context_dropout","preparation_only",
       "near_crop","unlabelled_context","resample","preparation_only","half_context")
ROOT=None
LEGACY=None


def atomic_npz(path, **arrays):
    tmp=path.with_suffix(".tmp")
    with tmp.open("wb") as stream:np.savez_compressed(stream,**arrays)
    tmp.replace(path)


def normalise_labels(labels,fdi):
    quadrant=labels//10
    ordinal=labels%10
    valid=np.isin(quadrant,[1,2] if fdi<30 else [3,4])&(ordinal>=1)&(ordinal<=8)
    return np.where(labels==0,0,np.where(valid,ordinal+8*((quadrant-1)%2),17)).astype(np.int64)


def process_group(args):
    full, count, raw, mapped, dest, digest=args
    from sindre.utils3d.sindremesh import SindreMesh
    from process.process import normalize_record
    raw=normalize_record(raw)
    fdi=int(full["fdi"]);idx=int(full["source_index"])
    case=LEGACY/"cases"/Path(full["path"]).name
    adapted=LEGACY/"adapted"/f"{mapped:03d}.npz"
    with np.load(case,allow_pickle=False) as z, np.load(adapted,allow_pickle=False) as a:
        for key in ("margin","scan","target_points"):
            assert np.array_equal(z[key],a[key]),f"identity mismatch {key}"
        v=np.asarray(z["vertices"],np.float64)
        f=np.asarray(z["faces"],np.int64)
        margin=np.asarray(z["margin"],np.float64)
        tr=np.asarray(z["world_to_local"],np.float64)
        shift=np.asarray(z["center"],np.float64)
    mesh=raw["current_mesh"]
    world=np.asarray(mesh["vertices"],np.float64)
    faces=np.asarray(mesh["faces"],np.int64)
    labels=np.asarray(mesh["vertex_labels"],np.int64).reshape(-1)
    if mesh.get("fdi") is not None and labels.min()>=0:
        table=np.asarray(mesh["fdi"],np.int64).reshape(-1)
        if labels.max()<len(table):labels=table[labels]
    assert len(labels)==len(world)
    xyz=world@tr[:3,:3].T+tr[:3,3]-shift
    normals=np.asarray(SindreMesh([world.astype(np.float32),faces.astype(np.int32)]).vertex_normals,np.float64)@tr[:3,:3].T
    prep_mask=labels==2000+fdi
    assert prep_mask.sum()>=20
    context_mask=np.isin(labels,np.r_[0,np.arange(11,19),np.arange(21,29)] if fdi<30 else np.r_[0,np.arange(31,39),np.arange(41,49)])&(labels!=fdi)
    prep=np.c_[xyz[prep_mask],normals[prep_mask]]
    context=np.c_[xyz[context_mask],normals[context_mask]]
    clabel=normalise_labels(labels[context_mask],fdi)
    target=int(normalise_labels(np.array([fdi]),fdi)[0])
    assert len(context)>0 and np.isfinite(prep).all() and np.isfinite(context).all()
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    rotations=min(4,count)
    entries=[]
    angles=np.arange(rotations)*2*np.pi/rotations
    if full["split"]=="train":
        angles[1:]+=np.random.default_rng(20261204+idx).uniform(-.3,.3,rotations-1)
    for k,angle in enumerate(angles):
        origin,frame,tf=get_z_only_frame(margin,prep[:,:3],roll=float(angle))
        assert np.allclose(frame.T@frame,np.eye(3),atol=1e-10) and np.linalg.det(frame)>.999999
        delta=(prep[:,:3].mean(0)-origin)@frame
        assert np.linalg.norm(delta[:2])<1e-8 and delta[2]>.1
        m=(margin-origin)@frame
        ref=(v-origin)@frame
        assert np.max(np.linalg.norm(ref@frame.T+origin-v,axis=1))<1e-8
        pc=np.c_[(prep[:,:3]-origin)@frame,prep[:,3:]@frame]
        cc=np.c_[(context[:,:3]-origin)@frame,context[:,3:]@frame]
        path=dest/f"target_{k:02d}.npz"
        # Each roll has its own target; never rotate a cached VAE latent.
        atomic_npz(path,vertices=ref.astype(np.float32),faces=f,margin_line=m.astype(np.float32),
                   origin=origin,frame=frame,original_world_to_local=tr,original_center=shift,
                   roll=angle,source_index=idx,fdi=fdi,manifest_sha256=digest,policy=POLICY)
        for slot in range(k,count,rotations):
            rng=np.random.default_rng(20261204+idx*1009+slot)
            mode="full" if slot==0 else MODES[(slot-1)%len(MODES)]
            pool=np.arange(len(cc));nprep=1024+512*(slot%3)
            if mode=="full":nprep=1024
            if mode=="preparation_only":pool=np.empty(0,np.int64)
            elif mode=="near_crop":
                d=np.linalg.norm(cc[:,:3],axis=1);pool=pool[d<=np.quantile(d,.35)]
            elif mode=="half_context":pool=pool[cc[:,0]*(-1 if slot%2 else 1)>=0]
            elif mode=="context_dropout":pool=pool[rng.random(len(pool))<.35]
            if not len(pool):nprep=4096
            ip=rng.choice(len(pc),nprep,replace=len(pc)<nprep)
            p=pc[ip];l=np.full(nprep,target,np.int64)
            if nprep<4096:
                ic=rng.choice(pool,4096-nprep,replace=len(pool)<4096-nprep)
                p=np.concatenate((p,cc[ic]))
                lab=clabel[ic]
                if mode=="unlabelled_context":lab=np.full(len(ic),17,np.int64)
                l=np.concatenate((l,lab))
            order=rng.permutation(4096);p=p[order].astype(np.float32);l=l[order]
            line=np.roll(m,int(rng.integers(len(m))) if slot else 0,axis=0).astype(np.float32)
            assert p.shape==(4096,6) and l.shape==(4096,) and (l==target).sum()>=nprep
            file=dest/f"condition_{slot:02d}.npz"
            atomic_npz(file,jaw_points=p,jaw_labels=l,margin_line=line,jaw=int(fdi>=30),
                       target_position=target,source_index=idx,fdi=fdi,roll_index=k,
                       preparation_points=nprep,manifest_sha256=digest,policy=POLICY)
            entries.append(dict(source_index=idx,group=full["group"],split=full["split"],fdi=fdi,
                                slot=slot,roll_index=k,mode=mode,target=str(path),file=str(file),
                                preparation_points=nprep))
    return sorted(entries,key=lambda x:x["slot"])


def init_worker(legacy):
    global LEGACY
    LEGACY=Path(legacy)


def main():
    from sindre.lmdb import Reader
    project=Path(os.environ["TF_PROJECT"]);db=Path(os.environ["TF_DB"])
    raw=(project/"datasets/augmented_manifest.json").read_bytes()
    digest=hashlib.sha256(raw).hexdigest()
    meta=json.loads(db.with_suffix(".json").read_text())
    assert meta["manifest_sha256"]==digest
    mapping={int(e["source_index"]):int(e["index"]) for e in meta["records"]}
    assert len(mapping)==220 and len(set(mapping.values()))==220
    groups=defaultdict(list)
    for row in json.loads(raw):groups[row["group"]].append(row)
    assert len(groups)==220
    assert Counter(r["split"] for rs in groups.values() for r in rs)=={"train":3640,"val":365}
    root=project/"outputs/training"/POLICY/digest[:16]
    root.mkdir(parents=True,exist_ok=True)
    inventory=root/"inventory.json"
    assert not inventory.exists(),"existing complete or partial inventory; use a new version for reruns"
    rows=[];errors=[]
    def save(complete=False):
        result=dict(policy=POLICY,manifest_sha256=digest,complete=complete,entries=rows,errors=errors,
                    counts=dict(Counter(r["split"] for r in rows)),training=False,latent_encoded=False)
        tmp=inventory.with_suffix(".tmp");tmp.write_text(json.dumps(result,indent=2));tmp.replace(inventory)
    legacy=project/"outputs/regression/runs/46387404988-1/molar6"
    workers=min(8,len(os.sched_getaffinity(0)))
    # Bound in-flight raw meshes to avoid loading all 220 into RAM.
    with Reader(str(db)) as reader, ProcessPoolExecutor(max_workers=workers,initializer=init_worker,initargs=(str(legacy),)) as pool:
        items=iter(sorted(groups.items()))
        pending={}
        def add():
            try:group,rs=next(items)
            except StopIteration:return False
            full,=[r for r in rs if r["mode"]=="full"]
            assert all(all(r[k]==full[k] for k in ("source_index","split","fdi","path")) for r in rs)
            idx=int(full["source_index"])
            fut=pool.submit(process_group,(full,len(rs),reader[mapping[idx]],mapping[idx],str(root/f"{idx}"),digest))
            pending[fut]=idx
            return True
        from concurrent.futures import wait,FIRST_COMPLETED
        for _ in range(workers):add()
        while pending:
            done,_=wait(pending,return_when=FIRST_COMPLETED)
            for fut in done:
                idx=pending.pop(fut)
                try:rows.extend(fut.result())
                except Exception as exc:errors.append(dict(source_index=idx,error=str(exc)))
                save()
                print("V4_AUG_PROGRESS",len(rows),"errors",len(errors),"last",idx,flush=True)
                add()
    counts=Counter(r["split"] for r in rows)
    assert not ({r["group"] for r in rows if r["split"]=="train"}&{r["group"] for r in rows if r["split"]=="val"})
    complete=not errors and counts=={"train":3640,"val":365} and len({(r["group"],r["slot"]) for r in rows})==4005
    save(complete)
    print("V4_AUG_SUMMARY",dict(counts),"targets",len({r["target"] for r in rows}),"errors",errors,flush=True)
    if not complete:raise RuntimeError("V4 augmentation incomplete")

if __name__=="__main__":main()
