from gru import *
torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
prot='pooled4_fixed';train,test=P[prot];V=max(np.max(abs(D[k][0]/D[k][2])) for k in train)
model=GRU();model.load_state_dict(torch.load(O/f'{prot}_GRU_seed17.pt',map_location='cpu',weights_only=True));m=[];p=[]
for k in test:
 u,f,uy,fy=D[k];y=predict_gru(model,k,V);assert np.isfinite(y).all();m.append(dict(protocol=prot,specimen=k,model='GRU_seed17',**metric(u,f,y)));p.append(pd.DataFrame(dict(protocol=prot,specimen=k,step=np.arange(1,len(u)+1),u_mm=u,force_N=f,GRU_seed17=y)));print(k,m[-1]['force_NRMSE_pct'],flush=True)
pd.DataFrame(m).to_csv(O/'metrics_gru_completed.csv',index=False);pd.concat(p).to_csv(O/'predictions_gru_completed.csv.gz',index=False,compression='gzip');print(pd.DataFrame(m)[['force_NRMSE_pct','path_scale_error_pct']].mean());(O/'gru_completed_metadata.json').write_text(json.dumps(dict(torch=torch.__version__,seed=17,epochs=16,hidden_size=24,tbptt=256,lr=.003,training='chronological chunks; only pooled4_fixed seed17 completed; no other seeds or protocols evaluated'),indent=2))
