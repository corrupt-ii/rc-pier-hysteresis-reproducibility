from pathlib import Path
import hashlib, json, numpy as np, pandas as pd
R=Path(__file__).resolve().parent;O=R/'results'
metrics=pd.read_csv(O/'metrics_all_models.csv'); audit=[]
for (prot,sp,model), row in metrics.set_index(['protocol','specimen','model']).iterrows():
 if model=='GRU_ensemble':file=O/'predictions_gru_ensemble.csv.gz'; col='pred_N'
 elif model.startswith('GRU_seed'):file=O/f'{prot}_{model}_pred.csv.gz';col='pred_N'
 else:file=O/'predictions_bw.csv.gz';col=model
 if 'cache' not in globals():cache={}
 if file not in cache:cache[file]=pd.read_csv(file)
 df=cache[file];df=df[(df.protocol==prot)&(df.specimen==sp)];u=df.u_mm.to_numpy();f=df.force_N.to_numpy();p=df[col].to_numpy();assert len(df)==row.n and np.isfinite(p).all()
 force=100*np.linalg.norm(p-f)/(np.sqrt(len(f))*np.max(abs(f)))
 W=np.dot((f[:-1]+f[1:])*.5,np.diff(u))/1000;Wp=np.dot((p[:-1]+p[1:])*.5,np.diff(u))/1000
 denom=np.dot(abs((f[:-1]+f[1:])*.5),abs(np.diff(u)))/1000;energy=100*abs(Wp-W)/denom
 err=max(abs(force-row.force_NRMSE_pct),abs(energy-row.path_scale_error_pct));assert err<1e-8,(prot,sp,model,err)
 audit.append(dict(protocol=prot,specimen=sp,model=model,n=len(df),force_NRMSE_recomputed_pct=force,path_scale_error_recomputed_pct=energy,max_abs_diff_pct=err,pass_audit=True))
pd.DataFrame(audit).to_csv(O/'final_metric_audit_84.csv',index=False)
print('audited',len(audit),'max delta',max(x['max_abs_diff_pct'] for x in audit))
