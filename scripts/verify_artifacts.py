"""Read-only validation of original ZIPs and recovered split; no training."""
import argparse, hashlib, io, json, zipfile, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score, brier_score_loss, average_precision_score, confusion_matrix

MODELS=['LogisticRegression','LightGBM','XGBoost','DeepMLP']
SIZES=[10000,100000,500000,2000000,5000000,10000000]
FEATURES=['m_jj','m_jjj','m_lv','m_jlv','m_bb','m_wbb','m_wwbb']
sha=lambda a:hashlib.sha256(a).hexdigest()

def member(z, suffix):
    hits=[x for x in z.namelist() if x.split('/')[-1]==suffix]
    if len(hits)!=1: raise ValueError(f'{suffix}: {len(hits)} matches')
    return z.read(hits[0])
def csv(z,n):return pd.read_csv(io.BytesIO(member(z,n)))
def js(z,n):return json.loads(member(z,n))
def main(root,out):
    out.mkdir(parents=True,exist_ok=True)
    checks=[];metrics=[];caps=[];q=[];hashes=[];ys=None;histories=[]
    def check(name, ok, details=''):
        checks.append({'check':name,'status':'PASS' if bool(ok) else 'FAIL','details':str(details)})
    def close(a,b,tol=1e-10):return np.allclose(a,b,atol=tol,rtol=0,equal_nan=True)
    with zipfile.ZipFile(root/'SUBMISSION_XGBoost_ADVANCED_V2.zip') as z: fingerprints=js(z,'split_fingerprints.json')
    with zipfile.ZipFile(root/'HIGGS_SPLIT.zip') as z:
        a=[np.load(io.BytesIO(z.read(n+'.npy')),allow_pickle=False) for n in ('train_order','val_idx','test_idx')]
    check('split sizes / int32',[len(x) for x in a]==[10000000,500000,500000] and all(x.dtype==np.int32 for x in a))
    check('Train historical SHA256',sha(a[0].tobytes())==fingerprints['train_sha256'],sha(a[0].tobytes()))
    check('Validation historical SHA256',sha(a[1].tobytes())==fingerprints['val_sha256'],sha(a[1].tobytes()))
    check('Split covers every row exactly once',np.array_equal(np.sort(np.concatenate(a)),np.arange(11000000,dtype=np.int32)))
    check('Test exactly final 500K',np.array_equal(a[2],np.arange(10500000,11000000,dtype=np.int32)))
    for m in MODELS:
        base=root/f'SUBMISSION_{m}.zip'; adv=root/(f'SUBMISSION_{m}_ADVANCED_V2.zip' if m=='XGBoost' else f'SUBMISSION_{m}_ADVANCED.zip')
        for f in [base,adv]:hashes.append({'file':f.name,'sha256':sha(f.read_bytes())})
        with zipfile.ZipFile(base) as z,zipfile.ZipFile(adv) as za:
            check(m+' ZIP CRC',z.testzip() is None and za.testzip() is None)
            r=csv(z,'results.csv'); v=csv(za,'advanced_results.csv'); ss=csv(za,'seed_stability_summary.csv'); dr=csv(za,'drop_one_high_feature.csv')
            b_ids={f'Q1_N{n}_ALL28' for n in SIZES}|{'Q2_N5000000_LOW21','Q2_N5000000_HIGH7'}
            s_ids={f'SEED_{s}_N{n}' for s in [7,21,42] for n in SIZES[:-1]};d_ids={f'DROP_{f}' for f in FEATURES}
            check(m+' basic 8 runs',len(r)==8 and set(r.run_id)==b_ids and (r.validation_size==500000).all())
            check(m+' advanced 22 runs',len(v)==22 and set(v.run_id)==s_ids|d_ids)
            base_auc=float(r.set_index('run_id').loc['Q1_N5000000_ALL28','roc_auc'])
            low=float(r.set_index('run_id').loc['Q2_N5000000_LOW21','roc_auc']);high=float(r.set_index('run_id').loc['Q2_N5000000_HIGH7','roc_auc'])
            q.append(dict(model=m,low21=low,high7=high,all28=base_auc,delta_auc=base_auc-low))
            check(m+' table Q1',set(csv(z,'table_q1.csv').train_size)==set(SIZES))
            seeds=v[v.run_id.isin(s_ids)].groupby('train_size').auc_val.agg(['mean','std','count']).sort_index(); stored=ss.set_index('train_size').sort_index()
            check(m+' seed mean/std/count',list(seeds.index)==list(stored.index) and close(seeds.to_numpy(),stored[seeds.columns].to_numpy()))
            dd=v[v.run_id.isin(d_ids)].set_index('run_id').sort_index(); ddr=dr.set_index('run_id').sort_index()
            check(m+' drop delta & table',close(base_auc-dd.auc_val,dd.delta_auc) and list(dd.index)==list(ddr.index) and close(dd.auc_val,ddr.auc_val) and close(dd.delta_auc,ddr.delta_auc))
            if 'baseline_auc' in dd:check(m+' drop baseline',close(dd.baseline_auc,base_auc))
            d=pd.read_csv(io.BytesIO(member(z,'test_predictions.csv.gz')),compression='gzip');y=d.y_true.to_numpy();p=d.y_prob.to_numpy();yp=d.y_pred.to_numpy();
            check(m+' Test IDs / valid predictions',len(d)==500000 and np.array_equal(d.sample_id,a[2]) and np.isin(y,[0,1]).all() and np.isfinite(p).all() and ((p>=0)&(p<=1)).all() and np.array_equal(yp,p>=.5))
            if ys is None:ys=y.copy()
            else:check(m+' same Test labels',np.array_equal(ys,y))
            tn,fp,fn,tp=map(int,confusion_matrix(y,yp,labels=[0,1]).ravel())
            met=dict(roc_auc=roc_auc_score(y,p),accuracy=accuracy_score(y,yp),precision=precision_score(y,yp),recall=recall_score(y,yp),f1=f1_score(y,yp),tn=tn,fp=fp,fn=fn,tp=tp)
            mt={k.lower():val for k,val in js(z,'test_metrics.json').items()}; check(m+' Test metrics vs JSON',all(close(val,mt[k]) for k,val in met.items()))
            bins=np.minimum((p*10).astype(int),9); ece=sum(abs(p[bins==i].mean()-y[bins==i].mean())*np.mean(bins==i) for i in range(10) if np.any(bins==i));brier=brier_score_loss(y,p);ap=average_precision_score(y,p)
            at=js(za,'advanced_test_metrics.json'); vals={'roc_auc_test':met['roc_auc'],'brier_score':brier,'average_precision':ap,'ece_10_bins':ece};check(m+' advanced Test metrics',all(close(val,at[k]) for k,val in vals.items() if k in at))
            cal=csv(za,'calibration_bins.csv').sort_values('bin');bc=np.bincount(bins,minlength=10);bp=np.bincount(bins,weights=p,minlength=10);by=np.bincount(bins,weights=y,minlength=10);non=bc>0
            check(m+' calibration bins',np.array_equal(cal.n,bc[non]) and close(cal.mean_probability,bp[non]/bc[non]) and close(cal.observed_signal_rate,by[non]/bc[non]))
            metrics.append({'model':m,**met,'average_precision':ap,'brier_score':brier,'ece_10_bins':ece})
            col={'LightGBM':'effective_iterations','XGBoost':'effective_iterations','DeepMLP':'epochs_completed','LogisticRegression':'iterations'}[m];limit={'LightGBM':550,'XGBoost':500,'DeepMLP':20,'LogisticRegression':200}[m]
            for _,row in r.iterrows():caps.append({'model':m,'run_id':row.run_id,'train_size':row.train_size,'budget_limit':limit,'recorded_best_or_effective_rounds':row[col],'at_cap':row[col]==limit,'validation_auc':row.roc_auc})
            if m=='DeepMLP':
                for arc,df in [(z,r),(za,v)]:
                    for name in [n for n in arc.namelist() if '/histories/' in n and n.endswith('.csv')]:
                        run=Path(name).stem;h=pd.read_csv(io.BytesIO(arc.read(name)));row=df.set_index('run_id').loc[run];a_best=float(row.get('roc_auc',row.get('auc_val')));best=int(h.loc[h.validation_auc.idxmax(),'epoch']);ok=(list(h.epoch)==list(range(1,21)) and best==20 and int(row.best_epoch)==best and close(a_best,h.validation_auc.max()))
                        histories.append({'run_id':run,'epochs':len(h),'best_epoch':best,'match':bool(ok)})
    check('DeepMLP histories',len(histories)==30 and all(h['match'] for h in histories),'30 histories checked')
    for name,rows in [('checks',checks),('test_metrics',metrics),('q2',q),('basic_budget',caps),('zip_hashes',hashes),('mlp_histories',histories)]:pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
    print(pd.DataFrame(metrics).to_string(index=False));print(pd.DataFrame(q).to_string(index=False)); print(pd.DataFrame(checks).status.value_counts().to_string());print(pd.DataFrame(checks).query('status != "PASS"').to_string(index=False))
    if not all(x['status']=='PASS' for x in checks):sys.exit(1)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);ap.add_argument('--out',type=Path,default=Path(__file__).resolve().parents[1]/'audit');a=ap.parse_args();main(a.root,a.out)
