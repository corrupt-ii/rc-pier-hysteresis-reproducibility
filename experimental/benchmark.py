from pathlib import Path
import os,json,hashlib,platform,sys
import numpy as np,pandas as pd
from scipy.optimize import least_squares
from scipy.linalg import solve
from numba import njit
R=Path(__file__).resolve().parent; S=R/'source'; O=R/'results'; O.mkdir(exist_ok=True)
sys.path.insert(0,str(S));from model_core import history,metric
old=pd.read_csv(S/'source_observations.csv.gz');new=pd.read_csv(S/'new_observations.csv.gz');a=pd.read_csv(S/'source_anchors.csv').set_index('specimen');b=pd.read_csv(S/'mechanical_anchors.csv').query('anchor=="reported_depth"').set_index('specimen')
D={}
for k,g in old.groupby('specimen',sort=False):
 assert np.all(np.diff(g.step)==1); D[k]=(g.u_mm.to_numpy(),g.force_N.to_numpy(),float(a.loc[k,'u_y_mm']),float(a.loc[k,'F_y_kN'])*1000)
for k,g in new.groupby('specimen',sort=False):
 assert np.all(np.diff(g.step)==1);D[k]=(g.raw_u_mm.to_numpy(),g.raw_force_kN.to_numpy()*1000,float(b.loc[k,'uy_mm']),float(b.loc[k,'Fy_kN'])*1000)
assert len(D)==12 and sum(len(v[0]) for v in D.values())==103864
for k,(u,f,uy,fy) in D.items(): assert np.isfinite(u).all() and np.isfinite(f).all() and uy>0 and fy>0
P={'pooled4_fixed':(['PEER815','PEER1015','TP-021','TP-024'],[f'TP-{i:03d}' for i in range(54,62)]),'PEER_to_Yoneda':(['PEER815','PEER1015'],['TP-021','TP-024']),'Yoneda_to_PEER':(['TP-021','TP-024'],['PEER815','PEER1015'])}
@njit
def bw(mu, p, degrade):
 # Bouc-Wen n=1, A=1, a=beta+gamma, b=beta-gamma; exact monotonic-step integration.
 a,b,elastic,hys=p[:4];z=0.;last=0.;travel=0.;out=np.empty(len(mu))
 for i in range(len(mu)):
  d=mu[i]-last;last=mu[i];s=abs(d);travel+=s
  if s>0:
   sign=1. if d>0 else -1.;w=sign*z
   if w<0:
    crossing=np.log1p(-b*w)/b if b>1e-10 else -w
    if s<=crossing:
     w=w*np.exp(-b*s)-np.expm1(-b*s)/b if b>1e-10 else w+s
     s=0.
    else:w=0.;s-=crossing
   if s>0:w=w*np.exp(-a*s)-np.expm1(-a*s)/a
   z=sign*w
  q=1.
  if degrade:q=p[5]+(1-p[5])*np.exp(-p[4]*travel)
  out[i]=elastic*mu[i]+hys*q*z
 return out

def fit_bw(train,degrade):
 def residual(p):
  return np.concatenate([(bw(D[k][0]/D[k][2],p,degrade)-D[k][1]/D[k][3])/np.sqrt(len(D[k][0])*len(train)) for k in train])
 lo=[.03,0.,0.,0.];hi=[10.,10.,2.,15.]
 if degrade:lo+=[0.,0.];hi+=[2.,1.]
 starts=[[1.,1.,.01,1.],[.4,.2,.02,.6],[2.,.2,.03,2.]]
 if degrade:starts=[x+[.02,.5] for x in starts]
 fits=[least_squares(residual,x,bounds=(lo,hi),max_nfev=250,ftol=1e-9,xtol=1e-9,gtol=1e-9) for x in starts]
 fit=min(fits,key=lambda x:x.cost);return fit.x,dict(cost=float(fit.cost),nfev=int(fit.nfev),success=bool(fit.success),message=str(fit.message),all_start_costs=[float(x.cost) for x in fits])

def main():
 mets=[];preds=[];params=[];splits=[]
 for prot,(train,test) in P.items():
  assert not set(train)&set(test);V=max(np.max(abs(D[k][0]/D[k][2])) for k in train)
  for role,ks in [('train',train),('test',test)]:
   for k in ks:splits.append(dict(protocol=prot,specimen=k,partition=role,n=len(D[k][0]),V=V))
  X=[];Y=[]
  for k in train:
   u,f,uy,fy=D[k];x=history(u/uy,V)['NR'];w=1/np.sqrt(len(u)*len(train));X.append(x*w);Y.append(f/fy*w)
  x=np.vstack(X);y=np.concatenate(Y);coef=solve(x.T@x+1e-4*np.eye(x.shape[1]),x.T@y,assume_a='pos')
  np.save(O/(prot+'_yield_NR.npy'),coef)
  if prot=='pooled4_fixed':
   with np.load(S/'coefficients.npz') as q:diff=np.max(abs(coef-q['pooled4_fixed__yield_NR']));assert diff<1e-7;print('NR replay coefficient max difference',diff,flush=True)
  bp={}
  for name,deg in [('BW_n1',False),('BW_path_degradation',True)]:
   p,stat=fit_bw(train,deg);bp[name]=(p,deg);params.append(dict(protocol=prot,model=name,parameters=p.tolist(),**stat));print(prot,name,p,stat['success'],flush=True)
  for k in test:
   u,f,uy,fy=D[k];mu=u/uy;pred={'Yield_NR':history(mu,V)['NR']@coef*fy}
   for name,(p,deg) in bp.items():pred[name]=bw(mu,p,deg)*fy
   for name,yp in pred.items():
    assert np.isfinite(yp).all();mets.append(dict(protocol=prot,specimen=k,model=name,**metric(u,f,yp)))
   preds.append(pd.DataFrame(dict(protocol=prot,specimen=k,step=np.arange(1,len(u)+1),u_mm=u,force_N=f,**pred)))
 m=pd.DataFrame(mets);m.to_csv(O/'metrics_bw.csv',index=False);pd.concat(preds).to_csv(O/'predictions_bw.csv.gz',index=False,compression='gzip');pd.DataFrame(splits).to_csv(O/'splits.csv',index=False);(O/'bw_parameters.json').write_text(json.dumps(params,indent=2));print(m.groupby(['protocol','model'])[['force_NRMSE_pct','path_scale_error_pct']].mean().to_string())
 (O/'metadata.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [S/'source_observations.csv.gz',S/'new_observations.csv.gz',S/'source_anchors.csv',S/'mechanical_anchors.csv',S/'model_core.py',S/'coefficients.npz']}),indent=2))
if __name__=='__main__':main()
