"""Reconstruct metrics from frozen model parameters, not fresh model training."""
from gru import *
import hashlib
R=Path(__file__).resolve().parent; O=R/'results'; dest=R/'local_replay';dest.mkdir(exist_ok=True)
torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
ref=pd.read_csv(O/'metrics_all_models.csv').set_index(['protocol','specimen','model']); pars={(x['protocol'],x['model']):np.array(x['parameters']) for x in json.loads((O/'bw_parameters.json').read_text())};rows=[]
for prot,(train,test) in P.items():
 assert not set(train)&set(test);V=max(np.max(abs(D[k][0]/D[k][2])) for k in train);coef=np.load(O/f'{prot}_yield_NR.npy');gm=[]
 for seed in [17,29,43]:
  m=GRU();m.load_state_dict(torch.load(O/f'{prot}_GRU_seed{seed}.pt',map_location='cpu',weights_only=True));gm.append((seed,m))
 for k in test:
  u,f,uy,fy=D[k];pred={'Yield_NR':history(u/uy,V)['NR']@coef*fy,'BW_n1':bw(u/uy,pars[prot,'BW_n1'],False)*fy,'BW_path_degradation':bw(u/uy,pars[prot,'BW_path_degradation'],True)*fy}
  gr={f'GRU_seed{s}':predict_gru(m,k,V) for s,m in gm};pred.update(gr);pred['GRU_ensemble']=np.mean(list(gr.values()),axis=0)
  for name,y in pred.items():
   q=metric(u,f,y);old=ref.loc[(prot,k,name)];err=max(abs(q[x]-old[x]) for x in ['force_NRMSE_pct','path_scale_error_pct']); rows.append(dict(protocol=prot,specimen=k,model=name,**q,delta_max_percentage_points=err,pass_replay=err<=1e-3));print(prot,k,name,err,flush=True)
d=pd.DataFrame(rows);assert len(d)==len(ref)==84 and not d.duplicated(['protocol','specimen','model']).any();d.to_csv(dest/'replay_metrics.csv',index=False);print('PASS',int(d.pass_replay.sum()),'/',len(d),'max delta (percentage points)',d.delta_max_percentage_points.max());assert d.pass_replay.all(),'Numerical replay differs; inspect environment and report discrepancy.'
