from gru import *
import argparse,time

def main():
 ap=argparse.ArgumentParser();ap.add_argument('protocol',choices=P);ap.add_argument('seed',type=int);ap.add_argument('--budget',type=float,default=12);a=ap.parse_args()
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
 prot=a.protocol;seed=a.seed;train,test=P[prot];V=max(np.max(abs(D[k][0]/D[k][2])) for k in train)
 assert not set(train)&set(test)
 t=time.monotonic();name=f'{prot}_GRU_seed{seed}';weight=O/f'{name}.pt';ck=O/f'{name}_checkpoint.pt';meta=O/f'{name}_training.json'
 if meta.exists():return
 torch.manual_seed(seed);m=GRU();opt=torch.optim.Adam(m.parameters(),lr=.003);tr={k:features(k,V) for k in train};ls=[]
 if prot=='pooled4_fixed' and seed==17:
  m.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True));status='ARCHIVED_WEIGHT_REPLAY'
 else:
  if ck.exists():
   state=torch.load(ck,map_location='cpu',weights_only=True);m.load_state_dict(state['model']);opt.load_state_dict(state['opt']);ls=state['loss']
  for ep in range(len(ls),16):
   h={k:None for k in train};total=0.
   for i in range(0,max(tr[k][0].shape[1] for k in train),256):
    opt.zero_grad();loss=0.
    for k in train:
     x,y=tr[k];n=x.shape[1]
     if i>=n:continue
     yp,hn=m(x[:,i:i+256],h[k]);h[k]=hn.detach();loss=loss+((yp-y[:,i:i+256])**2).sum()/(n*len(train))
    total+=float(loss.detach());loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5.);opt.step()
   ls.append(total)
   if time.monotonic()-t>=a.budget and len(ls)<16:
    torch.save(dict(model=m.state_dict(),opt=opt.state_dict(),loss=ls),ck);print(name,'epochs',len(ls),flush=True);return
  torch.save(m.state_dict(),weight);status='TRAINED_THIS_STAGE'
 rows=[];pred=[]
 for k in test:
  u,f,uy,fy=D[k];yp=predict_gru(m,k,V);assert np.isfinite(yp).all();rows.append(dict(protocol=prot,specimen=k,model=f'GRU_seed{seed}',**metric(u,f,yp)));pred.append(pd.DataFrame(dict(protocol=prot,specimen=k,step=np.arange(1,len(u)+1),u_mm=u,force_N=f,pred_N=yp)))
 pd.DataFrame(rows).to_csv(O/f'{name}_metrics.csv',index=False);pd.concat(pred).to_csv(O/f'{name}_pred.csv.gz',index=False);meta.write_text(json.dumps(dict(protocol=prot,seed=seed,status=status,train=train,test=test,V=V,loss=ls,torch=torch.__version__),indent=2));ck.unlink(missing_ok=True);print(name,status,pd.DataFrame(rows).force_NRMSE_pct.mean(),flush=True)
if __name__=='__main__':main()
