from benchmark import *
import torch
from torch import nn
class GRU(nn.Module):
 def __init__(self):super().__init__();self.rnn=nn.GRU(2,24,batch_first=True);self.out=nn.Linear(24,1)
 def forward(self,x,h=None):y,h=self.rnn(x,h);return self.out(y).squeeze(-1),h

def features(k,V):
 u,f,uy,fy=D[k];v=u/uy/V;return torch.tensor(np.column_stack([v,np.diff(v,prepend=0.)]),dtype=torch.float32)[None,:,:],torch.tensor(f/fy,dtype=torch.float32)[None,:]

def fit_gru(train,V,seed):
 torch.manual_seed(seed);m=GRU();opt=torch.optim.Adam(m.parameters(),lr=.003);tr={k:features(k,V) for k in train};losslog=[]
 # Fixed training budget; contiguous chronological chunks, no validation or target-force feedback.
 # Each epoch has one optimizer step per chunk group; specimen contributions weighted by total path length.
 for ep in range(16):
  h={k:None for k in train};total=0.
  for i in range(0,max(tr[k][0].shape[1] for k in train),256):
   opt.zero_grad();loss=0.
   for k in train:
    x,y=tr[k];n=x.shape[1]
    if i>=n:continue
    yp,hn=m(x[:,i:i+256],h[k]);h[k]=hn.detach();loss=loss+((yp-y[:,i:i+256])**2).sum()/(n*len(train))
   total+=float(loss.detach());loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5.);opt.step()
  losslog.append(total)
 return m,losslog
@torch.no_grad()
def predict_gru(m,k,V):
 x,_=features(k,V);h=None;out=[];m.eval()
 for i in range(0,x.shape[1],512):
  y,h=m(x[:,i:i+512],h);out.append(y.numpy().ravel())
 return np.concatenate(out).astype(float)*D[k][3]

def main():
 torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.set_num_interop_threads(1)
 mets=[];preds=[];logs=[]
 for prot,(train,test) in P.items():
  V=max(np.max(abs(D[k][0]/D[k][2])) for k in train);gm=[]
  for seed in [17,29,43]:
   m,ls=fit_gru(train,V,seed);gm.append((seed,m));torch.save(m.state_dict(),O/f'{prot}_GRU_seed{seed}.pt');logs.extend(dict(protocol=prot,seed=seed,epoch=i+1,training_online_loss=l) for i,l in enumerate(ls));print(prot,'GRU',seed,ls[-1],flush=True)
  for k in test:
   u,f,uy,fy=D[k];pred={f'GRU_seed{s}':predict_gru(m,k,V) for s,m in gm};pred['GRU_ensemble']=np.mean(list(pred.values()),axis=0)
   for name,yp in pred.items():
    assert np.isfinite(yp).all();mets.append(dict(protocol=prot,specimen=k,model=name,**metric(u,f,yp)))
   preds.append(pd.DataFrame(dict(protocol=prot,specimen=k,step=np.arange(1,len(u)+1),u_mm=u,force_N=f,**pred)))
 m=pd.DataFrame(mets);m.to_csv(O/'metrics_gru.csv',index=False);pd.concat(preds).to_csv(O/'predictions_gru.csv.gz',index=False,compression='gzip');pd.DataFrame(logs).to_csv(O/'gru_training.csv',index=False)
 print(m.groupby(['protocol','model'])[['force_NRMSE_pct','path_scale_error_pct']].mean().to_string())
 (O/'gru_metadata.json').write_text(json.dumps(dict(torch=torch.__version__,seeds=[17,29,43],epochs=16,hidden_size=24,tbptt=256,lr=.003,features=['mu/V','delta_mu/V'],training='chronological chunk group updates; hidden state carried and detached; no early stopping or held-out tuning'),indent=2))
if __name__=='__main__':main()
