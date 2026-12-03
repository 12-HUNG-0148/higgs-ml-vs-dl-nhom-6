"""Re-run historical exact duplicate audit from HIGGS.csv(.gz); no training.
Uses same float32 parsing, pandas row hash and exact 29-column grouping as chapter 3.
Outputs only after computation. Do not relabel a mismatched audit as historical.
"""
from pathlib import Path
import argparse, hashlib, io, json, zipfile, tempfile, os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, f1_score
from verify_artifacts import member, MODELS

def exact_overlap(matrix, hashes, split):
    u,n=np.unique(hashes,return_counts=True)
    cand=np.flatnonzero(np.isin(hashes,u[n>1])); excess_hash=int(len(hashes)-len(u))
    if not len(cand):return np.empty(0,dtype=np.int64),dict(hash_excess=excess_hash,exact_excess=0,cross_groups=0,candidate_rows=0)
    frame=pd.DataFrame(np.asarray(matrix[cand],dtype=np.float32))
    g=frame.groupby(list(frame.columns),sort=False,dropna=False).ngroup().to_numpy(dtype=np.int32)
    ng=int(g.max())+1;sizes=np.bincount(g,minlength=ng);s=split[cand]
    counts=np.vstack([np.bincount(g[s==i],minlength=ng) for i in range(3)])
    present=counts>0;cross=present.sum(axis=0)>1;overlap=present[2]&(present[0]|present[1])
    ids=cand[(s==2)&overlap[g]].astype(np.int64)
    return ids,dict(hash_excess=excess_hash,exact_excess=int(len(cand)-ng),exact_groups=int((sizes>1).sum()),cross_groups=int(cross.sum()),candidate_rows=int(len(cand)),cross_rows=int(sizes[cross].sum()))

def run(raw,root,out):
    if out.exists() and any(out.iterdir()):raise FileExistsError('Use an empty output directory to preserve old artifacts.')
    out.mkdir(parents=True,exist_ok=True)
    sha=lambda x:hashlib.sha256(x).hexdigest()
    with zipfile.ZipFile(root/'SUBMISSION_XGBoost_ADVANCED_V2.zip') as z: fp=json.loads(member(z,'split_fingerprints.json'))
    with zipfile.ZipFile(root/'HIGGS_SPLIT.zip') as z: train,val,test=[np.load(io.BytesIO(z.read(n+'.npy')),allow_pickle=False) for n in ('train_order','val_idx','test_idx')]
    assert train.dtype==val.dtype==test.dtype==np.int32
    assert sha(train.tobytes())==fp['train_sha256'] and sha(val.tobytes())==fp['val_sha256']
    assert np.array_equal(test,np.arange(10500000,11000000,dtype=np.int32))
    assert np.array_equal(np.sort(np.concatenate([train,val,test])),np.arange(11000000,dtype=np.int32))
    split=np.empty(11000000,dtype=np.uint8)
    for i,a in enumerate((train,val,test)):split[a]=i
    source_stat=raw.stat();digest=hashlib.sha256()
    with raw.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):digest.update(block)
    with tempfile.TemporaryDirectory(prefix='higgs_cache_',dir=out) as tmp:
        mm=np.lib.format.open_memmap(Path(tmp)/'cache.npy',mode='w+',dtype=np.float32,shape=(11000000,29))
        hashes=np.empty(11000000,dtype=np.uint64);offset=0;counts=np.zeros((3,2),dtype=np.int64)
        for df in pd.read_csv(raw,header=None,dtype=np.float32,chunksize=200000):
            a=df.to_numpy();end=offset+len(a)
            if end>11000000 or a.shape[1]!=29 or not np.isfinite(a).all() or not np.isin(a[:,0],[0,1]).all():raise ValueError('HIGGS shape or values invalid')
            mm[offset:end]=a
            hashes[offset:end]=pd.util.hash_pandas_object(pd.DataFrame(np.asfortranarray(a),copy=False),index=False).to_numpy(dtype=np.uint64)
            for i in range(3):counts[i]+=np.bincount(a[split[offset:end]==i,0].astype(np.int8),minlength=2)
            offset=end
            if offset%1000000==0:print(f'{offset:,} rows',flush=True)
        if offset!=11000000:raise ValueError(f'Expected 11M rows; got {offset}')
        assert (raw.stat().st_size,raw.stat().st_mtime_ns)==(source_stat.st_size,source_stat.st_mtime_ns)
        mm.flush();ids,stats=exact_overlap(mm,hashes,split)
        test_y=np.asarray(mm[test,0],dtype=np.int8);dup_y=np.asarray(mm[ids,0],dtype=np.int8)
        del mm
    keep=~np.isin(test,ids);rows=[]
    for model in MODELS:
        with zipfile.ZipFile(root/f'SUBMISSION_{model}.zip') as z:d=pd.read_csv(io.BytesIO(member(z,'test_predictions.csv.gz')),compression='gzip')
        if not np.array_equal(d.sample_id,test) or not np.array_equal(d.y_true,test_y):raise ValueError(f'{model}: original Test labels/IDs do not match CSV')
        rows.append(dict(model=model,n_original=len(d),n_filtered=int(keep.sum()),roc_auc_original=roc_auc_score(d.y_true,d.y_prob),roc_auc_filtered=roc_auc_score(d.y_true[keep],d.y_prob[keep]),f1_original=f1_score(d.y_true,d.y_pred),f1_filtered=f1_score(d.y_true[keep],d.y_pred[keep])))
    matches=(len(ids)==23911 and stats['exact_excess']==278698 and stats['cross_groups']==46640 and len(test)-len(ids)==476089 and counts.tolist()==[[4700125,5299875],[235259,264741],[235493,264507]])
    report={**stats,'source_path':str(raw),'source_sha256':digest.hexdigest(),'train_val_fingerprints':fp,'label_counts_background_signal':counts.tolist(),'test_duplicate_count':len(ids),'filtered_test_count':int(keep.sum()),'duplicate_label_counts':np.bincount(dup_y,minlength=2).tolist(),'historical_counts_match':bool(matches),'numpy':np.__version__,'pandas':pd.__version__,'ids_raw_sha256':sha(ids.tobytes())}
    name='duplicate_test_ids.npy' if matches else 'duplicate_test_ids_RECOMPUTED_NOT_MATCHED.npy'
    np.save(out/name,ids,allow_pickle=False);(out/'duplicate_audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8');pd.DataFrame(rows).to_csv(out/'filtered_test_metrics.csv',index=False)
    print(json.dumps(report,indent=2));print(pd.DataFrame(rows).to_string(index=False))
    if not matches:raise SystemExit('Historical counts differ: keep new evidence separate; inspect source/version.')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--higgs',required=True,type=Path);ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);ap.add_argument('--out',required=True,type=Path);args=ap.parse_args();run(args.higgs,args.root,args.out)
