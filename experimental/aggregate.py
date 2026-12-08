from pathlib import Path
import json, hashlib
import numpy as np,pandas as pd
from benchmark import D,P,metric
O=Path(__file__).resolve().parent/'results'
seeds=[17,29,43];metrics=[];checks=[];ensembles=[]
for prot,(train,test) in P.items():
 frames=[]
 for seed in seeds:
  name=f'{prot}_GRU_seed{seed}';meta=json.loads((O/f'{name}_training.json').read_text());assert meta['train']==train and meta['test']==test and (len(meta['loss'])==16 or meta['status']=='ARCHIVED_WEIGHT_REPLAY');assert not set(train)&set(test)
  d=pd.read_csv(O/f'{name}_pred.csv.gz');recorded=pd.read_csv(O/f'{name}_metrics.csv').set_index('specimen');assert set(d.specimen)==set(test)
  for k in test:
   g=d[d.specimen==k];u,f,uy,fy=D[k];assert len(g)==len(u) and np.array_equal(g.step.to_numpy(),np.arange(1,len(u)+1)) and np.allclose(g.u_mm,u,rtol=0,atol=1e-9) and np.allclose(g.force_N,f,rtol=0,atol=1e-7);assert np.isfinite(g.pred_N).all()
   m=metric(u,f,g.pred_N.to_numpy());err=max(abs(m[q]-recorded.loc[k,q]) for q in m);assert err<1e-5;metrics.append(dict(protocol=prot,specimen=k,model=f'GRU_seed{seed}',**m));checks.append(dict(protocol=prot,specimen=k,seed=seed,n=len(u),max_metric_difference=err,source_alignment=True))
  frames.append(d)
 key=['protocol','specimen','step','u_mm','force_N'];df=frames[0][key].copy();df['pred_N']=np.mean([d.pred_N.to_numpy() for d in frames],axis=0);ensembles.append(df)
 for k in test:
  g=df[df.specimen==k];u,f,_,_=D[k];metrics.append(dict(protocol=prot,specimen=k,model='GRU_ensemble',**metric(u,f,g.pred_N.to_numpy())))
old=pd.read_csv(O/'predictions_gru_completed.csv.gz');new=pd.read_csv(O/'pooled4_fixed_GRU_seed17_pred.csv.gz');assert np.allclose(old.GRU_seed17,new.pred_N,rtol=0,atol=1e-6)
m=pd.DataFrame(metrics);m.to_csv(O/'metrics_gru_all.csv',index=False);pd.DataFrame(checks).to_csv(O/'independent_metric_recheck.csv',index=False);pd.concat(ensembles).to_csv(O/'predictions_gru_ensemble.csv.gz',index=False)
allm=pd.concat([pd.read_csv(O/'metrics_bw.csv'),m],ignore_index=True);allm.to_csv(O/'metrics_all_models.csv',index=False)
cols=['force_NRMSE_pct','path_scale_error_pct'];group=allm.groupby(['protocol','model'])[cols].mean().reset_index();group.to_csv(O/'group_metrics_final.csv',index=False)
seedgroup=group[group.model.str.startswith('GRU_seed')];summary=seedgroup.groupby('protocol')[cols].agg(['mean','std','min','max']);summary.columns=['_'.join(c) for c in summary.columns];summary.to_csv(O/'gru_seed_summary.csv');print(group.to_string(index=False));print('\nSEED SUMMARY\n',summary.to_string());print('\nAUDIT',len(checks),sum(r['n'] for r in checks),'metrics total',len(allm));print('GRU best specimens',m[m.model=='GRU_ensemble'][['protocol','specimen','force_NRMSE_pct']].to_string(index=False))
