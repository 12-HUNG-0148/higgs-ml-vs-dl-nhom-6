from pathlib import Path
import zipfile,hashlib,io,json,shutil, numpy as np,pandas as pd,fitz
from sklearn.metrics import roc_auc_score,accuracy_score,precision_score,recall_score,f1_score,brier_score_loss,average_precision_score,confusion_matrix
import argparse
parser=argparse.ArgumentParser(description='Recompute original and filtered test metrics from genuine evidence; no training.')
parser.add_argument('--root',type=Path,default=Path('.'))
parser.add_argument('--out',type=Path,default=Path('audit_step2_recheck'))
args=parser.parse_args(); P=root=args.root.resolve(); out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
sha=lambda x:hashlib.sha256(x).hexdigest()
z=zipfile.ZipFile(P/'HIGGS_Duplicate_Evidence.zip');assert z.testzip() is None
r=json.loads(z.read('duplicate_audit.json')); ids=np.load(io.BytesIO(z.read('duplicate_test_ids.npy')),allow_pickle=False);assert sha(ids.tobytes())==r['ids_raw_sha256'];assert len(ids)==len(np.unique(ids))==23911
with zipfile.ZipFile(root/'SUBMISSION_XGBoost_ADVANCED_V2.zip') as zz:assert json.loads(zz.read(next(n for n in zz.namelist() if n.endswith('split_fingerprints.json'))))==r['train_val_fingerprints']
rows=[]; expected=[(.684032,.700448),(.823115,.766795),(.823568,.767639),(.857633,.799147)]
for name,exp in zip(['LogisticRegression','LightGBM','XGBoost','DeepMLP'],expected):
 with zipfile.ZipFile(root/f'SUBMISSION_{name}.zip') as zz:
  d=pd.read_csv(io.BytesIO(zz.read(next(n for n in zz.namelist() if n.endswith('test_predictions.csv.gz')))),compression='gzip').sort_values('sample_id')
 assert np.array_equal(d.sample_id,np.arange(10500000,11000000));assert sha(d.y_true.to_numpy(dtype=np.int8).tobytes())==r['test_label_sha256'];assert np.array_equal(d.y_pred,(d.y_prob>=.5).astype(int));mask=d.sample_id.isin(ids);assert mask.sum()==len(ids) and (d.loc[mask,'y_true']==0).all()
 for kind,s in [('original',d),('filtered',d[~mask])]:
  y=s.y_true;p=s.y_prob;pred=s.y_pred;tn,fp,fn,tp=confusion_matrix(y,pred).ravel(); bins=np.minimum((p.to_numpy()*10).astype(int),9);ece=sum((bins==i).mean()*abs(y[bins==i].mean()-p[bins==i].mean()) for i in range(10) if (bins==i).any())
  row=dict(model=name,subset=kind,n=len(s),roc_auc=roc_auc_score(y,p),accuracy=accuracy_score(y,pred),precision=precision_score(y,pred),recall=recall_score(y,pred),f1=f1_score(y,pred),average_precision=average_precision_score(y,p),brier=brier_score_loss(y,p),ece=ece,tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))
  if kind=='filtered':assert (round(row['roc_auc'],6),round(row['f1'],6))==exp
  rows.append(row)
pd.DataFrame(rows).to_csv(out/'filtered_test_metrics.csv',index=False)
# preserve original evidence; separate audit of actual verification
(out/'step2_verification.json').write_text(json.dumps({'evidence_zip_sha256':sha((P/'HIGGS_Duplicate_Evidence.zip').read_bytes()),'id_hash_match':True,'historical_split_fingerprints_match':True,'test_label_hash_matches_all_four':True,'all_removed_labels_background':True,'eight_report_metrics_match_6_decimals':True,'raw_HIGGS_reexecuted_here':False,'raw_HIGGS_run_source':'User-provided Kaggle V3 JSON; count checks passed per JSON','new_training_runs':0},indent=2),encoding='utf8')
# New derivative audit (do not mutate original Kaggle ZIP/JSON).
verified=dict(r)
verified['filtered_metrics_status']='COMPUTED_VERIFIED_FROM_SAVED_TEST_PREDICTIONS'
verified['filtered_metrics_source']='filtered_test_metrics.csv; computed in this script; original Kaggle JSON retained unchanged'
verified['raw_HIGGS_reexecuted_here']=False
verified['original_evidence_zip_sha256']=sha((P/'HIGGS_Duplicate_Evidence.zip').read_bytes())
verified['filtered_metrics_csv_sha256']=sha((out/'filtered_test_metrics.csv').read_bytes())
(out/'duplicate_audit_verified.json').write_text(json.dumps(verified,indent=2),encoding='utf8')
