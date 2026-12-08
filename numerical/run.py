import io,zipfile,time,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
R=Path(__file__).resolve().parent
with zipfile.ZipFile(R/'source_evidence.zip') as z:d=pd.read_csv(io.BytesIO(z.read('final_states.csv.gz')),compression='gzip')
assert len(d)==49902 and not d.duplicated(['case','lateral_step']).any() and d.state_audit.eq('PASS').all() and (~d.experimental_damage_label_available).all()
D={k:g.sort_values('lateral_step').reset_index(drop=True) for k,g in d.groupby('case')}
roles={k:('large' if g.regime.iloc[0]=='large' else ('mixed' if g.protocol.iloc[0]=='mixed' else ('reverse' if g.protocol.iloc[0]=='reverse' else 'original'))) for k,g in D.items()}
base=[k for k in D if roles[k]=='original']; protocols={'path':(base,[k for k in D if k not in base])}
for a in [.625,.75]:protocols[f'axial_{a}']=([k for k in base if D[k].axial_scale.iloc[0]!=a],[k for k in base if D[k].axial_scale.iloc[0]==a])
fractions=np.array([.015625,.03125,.0625,.125,.1875,.25,.375,.5,.625,.75,.875,1.,1.25])
def stops(u,amp):
    r=amp*fractions; state=np.zeros(len(r));out=[]
    for v in np.diff(u,prepend=0.):
        state=np.clip(state+v,-r,r);out.append(state/r)
    return np.asarray(out)
def features(g,amp):
    u=g.top_disp_mm.to_numpy();du=np.diff(u,prepend=0.);direction=np.sign(du); st=np.column_stack([g.axial_scale-.75,(g.confinement_mm-100)/50,g.interface_flag])
    cur=np.column_stack([st,u/amp,du/amp,direction]);past=np.column_stack([g.past_max_positive_mm/amp,g.past_max_negative_abs_mm/amp,g.past_abs_travel_mm/amp,g.reversals,g.last_reversal_mm/amp,g.travel_since_reversal_mm/amp]);return cur,np.column_stack([cur,past]),np.column_stack([cur,stops(u,amp)])
def design(X,stop):
    a,s,b=X[:,:3].T;u=X[:,3];v=np.column_stack([u,np.tanh(u),np.tanh(2*u),X[:,5], X[:,6:] if stop else np.empty((len(X),0))]);stat=np.column_stack([np.ones(len(X)),a,a*a,s,a*s]);return np.concatenate([v*stat[:,j,None]*(1-b)[:,None] for j in range(stat.shape[1])]+[v*stat[:,j,None]*b[:,None] for j in range(stat.shape[1])],axis=1)
from scipy.linalg import solve
from itertools import product
# fixed grid and equal-weight ratio score, evaluated only in inner axial-group folds
GRID=list(product([0.,.0001,.001,.01],[0.,1.,10.,100.]))
COLUMNS=['force_NRMSE_pct_peak','window_abs_error_pct','increment_slope_RMSE_N_mm']
def arrays(k,amp):
    g=D[k];u=g.top_disp_mm.to_numpy();du=np.diff(u,prepend=0.);f=g.lateral_force_N.to_numpy();direction=np.sign(du); st=np.column_stack([g.axial_scale-.75,(g.confinement_mm-100)/50,g.interface_flag]); cur=np.column_stack([st,u/amp,du/amp,direction]); x=design(np.column_stack([cur,stops(u,amp)]),True);c=g.max_abs_curvature_per_mm.to_numpy();xc=np.column_stack([x,abs(x)])
    return x,xc,u,du,f,c
def stats(train, amp_override=None):
    amp=max(abs(D[k].top_disp_mm).max() for k in train) if amp_override is None else amp_override;fs=max(abs(D[k].lateral_force_N).max() for k in train);cs=max(D[k].max_abs_curvature_per_mm.max() for k in train)
    a={k:arrays(k,amp) for k in train};p=a[train[0]][0].shape[1];F=np.zeros((p,p));T=F.copy();B=F.copy();fy=np.zeros(p);ty=fy.copy();by=fy.copy();C=np.zeros((2*p,2*p));cy=np.zeros(2*p)
    for x,xc,u,du,f,c in a.values():
        y=f/fs;n=len(y);F+=x.T@x;fy+=x.T@y;C+=xc.T@xc;cy+=xc.T@(c/cs)
        dx=np.diff(x,axis=0,prepend=np.zeros((1,p)));dy=np.diff(y,prepend=0.);ok=abs(du)>1e-9;dx=dx[ok]*(amp/du[ok,None]);dy=dy[ok]*(amp/du[ok]);T+=n*(dx.T@dx)/len(dx);ty+=n*(dx.T@dy)/len(dx)
        wx=.5*(x+np.vstack([np.zeros((1,p)),x[:-1]]))*du[:,None];wy=.5*(y+np.r_[0.,y[:-1]])*du
        for size in (50,200,n):
            st=np.arange(0,n,size);den=np.add.reduceat(abs(du),st);ok=den>1e-12;xx=np.add.reduceat(wx,st,axis=0)[ok]/den[ok,None];yy=np.add.reduceat(wy,st)[ok]/den[ok];B+=n/3*(xx.T@xx)/len(xx);by+=n/3*(xx.T@yy)/len(xx)
    return amp,fs,cs,F,fy,T,ty,B,by,C,cy
def fit(st,k,w):
    amp,fs,cs,F,fy,T,ty,B,by,C,cy=st;return solve(F+k*T+w*B+.1*np.eye(len(fy)),fy+k*ty+w*by,assume_a='pos')
def eval_force(u,du,f,p):
    e=p-f;ww=.5*(f+np.r_[0.,f[:-1]])*du/1000;wp=.5*(p+np.r_[0.,p[:-1]])*du/1000;path=np.sum(abs(ww));net=ww.sum();starts=np.arange(0,len(f),100);ok=abs(du)>1e-9;rev=np.r_[0,np.flatnonzero(np.sign(du[1:])!=np.sign(du[:-1]))+1]
    return dict(force_NRMSE_pct_peak=100*np.sqrt(np.mean(e**2))/max(abs(f)),force_RMSE_N=np.sqrt(np.mean(e**2)),net_work_J=net,pred_net_work_J=wp.sum(),net_work_error_J=wp.sum()-net,path_scale_error_pct=100*abs(wp.sum()-net)/path,window_abs_error_pct=100*np.sum(abs(np.add.reduceat(wp,starts)-np.add.reduceat(ww,starts)))/path,branch_work_error_pct=100*np.sum(abs(np.add.reduceat(wp,rev)-np.add.reduceat(ww,rev)))/path,increment_slope_RMSE_N_mm=np.sqrt(np.mean((np.diff(e,prepend=0.)[ok]/du[ok])**2)))
with zipfile.ZipFile(R/'v85_evidence.zip') as z:
    q=pd.read_csv(io.BytesIO(z.read('inputs/v85_mesh_detail.csv.gz')),compression='gzip'); va=pd.read_csv(io.BytesIO(z.read('inputs/v85_run_audit.csv')))
fq=q[q.metric.eq('force_N')].reset_index(drop=True); cq=q[q.metric.eq('sampled_max_curvature')].reset_index(drop=True)
assert len(fq)==6338 and fq[['branch','disp_mm']].equals(cq[['branch','disp_mm']]) and not fq.duplicated(['branch','disp_mm']).any()
assert np.isfinite(fq[['coarse','medium','fine']]).all().all() and np.isfinite(cq[['coarse','medium','fine']]).all().all()
u=fq.disp_mm.to_numpy(); du=np.diff(u,prepend=0.); work=lambda f: np.sum(.5*(f+np.r_[0.,f[:-1]])*du)/1000
vrows=[]
for level,col in [('BASE','coarse'),('M16','medium'),('M32','fine')]:
    f=fq[col].to_numpy(); c=cq[col].to_numpy(); ref=va.loc[va.run.eq(level),'net_work_J'].iloc[0]; vrows.append(dict(mesh=level,n=len(f),branches=fq.branch.nunique(),max_abs_disp_mm=abs(u).max(),max_abs_force_N=abs(f).max(),net_work_J=work(f),archived_work_J=ref,work_diff_J=work(f)-ref,curvature_peak=abs(c).max()))
pd.DataFrame(vrows).to_csv(R/'v85_recovery_audit.csv',index=False)
# V85 BASE: FIXED625 (from archived summary), 100mm confinement assumed matched to original FIXED625; diagnostic only, not training.
vkey='V85_BASE_FIXED625'; D[vkey]=pd.DataFrame(dict(top_disp_mm=u,lateral_force_N=fq.coarse,max_abs_curvature_per_mm=abs(cq.coarse),axial_scale=.625,confinement_mm=100,interface_flag=0,lateral_step=np.arange(1,len(u)+1)));roles[vkey]='v85_diagnostic'
# Prespecified candidate: amplitude-weighted cumulative path exposure (not material damage).
thresholds=np.array([0.,.25,.5,.75]); decay=4.
def exposure(u,amp):
    v=np.asarray(u)/amp
    P=np.sign(v[:,None])*.5*np.maximum(abs(v[:,None])-thresholds,0.)**2
    A=np.cumsum(abs(np.diff(P,axis=0,prepend=np.zeros((1,len(thresholds))))),axis=0)
    return -np.expm1(-A/decay)
original_arrays=arrays
use_d=False
def arrays(k,amp):
    x,xc,u,du,f,c=original_arrays(k,amp)
    if use_d:
        g=D[k];z=stops(u,amp);h=exposure(u,amp);gates=np.column_stack([u/amp,z[:,[0,4,8,12]]]);new=(h[:,:,None]*gates[:,None,:]).reshape(len(u),-1)
        st=np.column_stack([g.axial_scale-.75,(g.confinement_mm-100)/50,g.interface_flag]);cur=np.column_stack([st,u/amp,du/amp,np.sign(du)])
        x=design(np.column_stack([cur,z,new]),True)
        xc=np.column_stack([x,abs(x)])
    return x,xc,u,du,f,c
large=[k for k in D if roles[k]=='large'];smalltests=[k for k in D if roles[k] in ('mixed','reverse')]; folds=[]
for k in large+[vkey]:
    a=D[k].axial_scale.iloc[0];folds.append(('large_'+k,[j for j in base+large if D[j].axial_scale.iloc[0]!=a],[k]))
for name in ['path_holdout','path_and_axial075_holdout']:
    folds.append((name,[k for k in base+large if name=='path_holdout' or D[k].axial_scale.iloc[0]!=.75],smalltests))
from itertools import combinations
from functools import lru_cache
AMP=53.6
# New amplitude-envelope exposure and repeat exposure, independently bounded.
def split_exp(u,amp):
    v=np.asarray(u)/amp; P=np.sign(v[:,None])*.5*np.maximum(abs(v[:,None])-thresholds,0.)**2
    A=np.cumsum(abs(np.diff(P,axis=0,prepend=np.zeros((1,4)))),axis=0)
    N=np.maximum.accumulate(np.maximum(P,0),axis=0)+np.maximum.accumulate(np.maximum(-P,0),axis=0)
    R=np.maximum(A-N,0.)
    return A,N,R,-np.expm1(-N/decay),-np.expm1(-R/decay)
def branches(k):
    br=fq.branch.to_numpy() if k==vkey else D[k].target_mm.to_numpy();a=np.r_[0,np.flatnonzero(br[1:]!=br[:-1])+1];b=np.r_[a[1:],len(br)];return [(i+1,int(s),int(e)) for i,(s,e) in enumerate(zip(a,b))]
@lru_cache(None)
def pairs(k):
    u=D[k].top_disp_mm.to_numpy();z=stops(u,AMP);du=np.diff(u,prepend=0.);res=[]
    for (i,a,b),(j,c,e) in combinations(branches(k),2):
        if b-a!=e-c or not np.allclose(u[a:b],u[c:e],atol=1e-9,rtol=0):continue
        if np.max(abs(z[a:b]-z[c:e]))>1e-10 or np.max(abs(du[a:b]-du[c:e]))>1e-9:continue
        res.append((i,j,np.arange(a,b),np.arange(c,e)))
    return res
@lru_cache(None)
def xd(k,kind):
    g=D[k];u=g.top_disp_mm.to_numpy();du=np.diff(u,prepend=0.);z=stops(u,AMP);st=np.column_stack([g.axial_scale-.75,(g.confinement_mm-100)/50,g.interface_flag]);cur=np.column_stack([st,u/AMP,du/AMP,np.sign(du)]);gate=np.column_stack([u/AMP,z[:,[0,4,8,12]]]);parts=[cur,z]
    if kind=='D':parts.append((exposure(u,AMP)[:,:,None]*gate[:,None,:]).reshape(len(u),-1))
    if kind=='NR':
        _,_,_,hn,hr=split_exp(u,AMP)
        for h in [hn,hr]:parts.append((h[:,:,None]*gate[:,None,:]).reshape(len(u),-1))
    return design(np.column_stack(parts),True),u,du,g.lateral_force_N.to_numpy()
@lru_cache(None)
def suff(k,kind):
    x,u,du,f=xd(k,kind);n,p=x.shape;dx=np.diff(x,axis=0,prepend=np.zeros((1,p)));dy=np.diff(f,prepend=0.);ok=abs(du)>1e-9;dx=dx[ok]*(AMP/du[ok,None]);dy=dy[ok]*(AMP/du[ok]);F=x.T@x;fy=x.T@f;T=n*(dx.T@dx)/len(dx);ty=n*(dx.T@dy)/len(dx);P=np.zeros_like(F);py=np.zeros(p);ps=pairs(k)
    for _,_,a,b in ps:
        xx=x[b]-x[a];yy=f[b]-f[a];P+=n/len(ps)*(xx.T@xx)/len(xx);py+=n/len(ps)*(xx.T@yy)/len(xx)
    return F,fy,T,ty,P,py
def stat2(keys,kind):return [sum(a) for a in zip(*(suff(k,kind) for k in keys))]
def fit2(st,kind,lp=0.,rr=.1):
    F,fy,T,ty,P,py=st;reg=np.full(len(fy),.1)
    if kind=='NR':reg.reshape(10,-1)[:,-20:]=rr
    return solve(F+.01*T+lp*P+np.diag(reg),fy+.01*ty+lp*py,assume_a='pos')
def ev(k,kind,b):
    x,u,du,f=xd(k,kind);p=x@b;m=eval_force(u,du,f,p);ps=pairs(k);m['pair_count']=len(ps);m['pair_delta_RMSE_N']=np.mean([np.sqrt(np.mean(((p[j]-p[i])-(f[j]-f[i]))**2)) for _,_,i,j in ps]) if ps else np.nan
    return m,p
# Choose weights only on large-case inner axial-group holdouts. Same four-metric score for every candidate.
grid=[('D',p,.1) for p in (0.,.1,1.,10.)]+[('NR',p,r) for p in (0.,.1,1.,10.) for r in (.1,1.,10.)]
cols=['force_NRMSE_pct_peak','branch_work_error_pct','increment_slope_RMSE_N_mm','pair_delta_RMSE_N'];floors=np.array([.1,.1,50.,50.]);inner=[];im=[];sel=[];out=[];pred=[];pr=[];bw=[];aud=[];manifest=[];coef={}
for k in D:
    u=D[k].top_disp_mm.to_numpy();A,N,rep,hn,hr=split_exp(u,AMP);h=np.column_stack([hn,hr]);mid=np.column_stack([(np.r_[0.,u[:-1]]+u)/2,u]).ravel();_,_,_,a,b=split_exp(mid,AMP);cut=len(u)//2;_,_,_,c,d=split_exp(u[:cut],AMP);aud.append(dict(case=k,n=len(u),decomposition_max_error=np.max(abs(A-N-rep)),min_repeat_increment=np.min(np.diff(rep,axis=0)),prefix_max_error=np.max(abs(h[:cut]-np.column_stack([c,d]))),subdivision_max_error=np.max(abs(h-np.column_stack([a,b])[1::2])),min_state=h.min(),max_state=h.max(),n_equal_stop_pairs=len(pairs(k))))
for fold,keys,tests in folds:
    assert max(abs(D[k].top_disp_mm).max() for k in keys)==AMP and not set(keys)&set(tests) and vkey not in keys
    for k in keys+tests:manifest.append(dict(fold=fold,case=k,partition='train' if k in keys else 'test',n=len(D[k]),axial_scale=D[k].axial_scale.iloc[0]))
    for val in [k for k in keys if roles[k]=='large']:
        a=D[val].axial_scale.iloc[0];tr=[k for k in keys if D[k].axial_scale.iloc[0]!=a];va=[k for k in keys if D[k].axial_scale.iloc[0]==a];assert val in va and max(abs(D[k].top_disp_mm).max() for k in tr)==AMP and not set(tr+va)&set(tests)
        for k in tr+va:im.append(dict(fold=fold,inner_axial=a,case=k,partition='train' if k in tr else 'validation',scored=k==val))
        st={kind:stat2(tr,kind) for kind in ['D','NR']};ref,_=ev(val,'D',fit2(st['D'],'D'));den=np.maximum(np.array([ref[c] for c in cols]),floors);assert np.isfinite(den).all()
        for kind,p,r in grid:
            m,_=ev(val,kind,fit2(st[kind],kind,p,r));score=np.mean(np.array([m[c] for c in cols])/den);inner.append(dict(fold=fold,inner_axial=a,val_case=val,kind=kind,lambda_pair=p,repeat_ridge=r,score=score,**{c:m[c] for c in cols}))
    t=pd.DataFrame(inner);t=t[t.fold==fold];s=t.groupby(['kind','lambda_pair','repeat_ridge']).score.mean().reset_index();best={kind:s[s.kind==kind].sort_values(['score','lambda_pair','repeat_ridge']).iloc[0] for kind in ['D','NR']}
    for kind,r in best.items():sel.append(dict(fold=fold,kind=kind,lambda_pair=r.lambda_pair,repeat_ridge=r.repeat_ridge,mean_inner_score=r.score,n_inner_folds=t.inner_axial.nunique()))
    st={kind:stat2(keys,kind) for kind in ['S','D','NR']};bcfg=[('Stop_K','S',0.,.1),('Stop_D_K','D',0.,.1),('Stop_D_Pair','D',best['D'].lambda_pair,.1),('Stop_NR_K','NR',0.,.1),('Stop_NR_Selected','NR',best['NR'].lambda_pair,best['NR'].repeat_ridge)]
    for model,kind,p,r in bcfg:
        b=fit2(st[kind],kind,p,r);coef[fold+'__'+model]=b
        for k in tests:
            m,y=ev(k,kind,b);x,u,du,f=xd(k,kind);g=D[k];out.append(dict(fold=fold,test_case=k,role=roles[k],interface='fixed' if g.interface_flag.iloc[0]==0 else 'nonlinear',model=model,n=len(u),lambda_pair=p,repeat_ridge=r,**m));pred.append(pd.DataFrame(dict(fold=fold,test_case=k,model=model,lateral_step=g.lateral_step,u_mm=u,force_N=f,pred_force_N=y)))
            for i,j,a,c in pairs(k):
                fd=f[c]-f[a];pd_=y[c]-y[a];pr.append(dict(fold=fold,test_case=k,model=model,branch1=i,branch2=j,n=len(a),ref_delta_RMSE_N=np.sqrt(np.mean(fd**2)),pred_delta_RMSE_N=np.sqrt(np.mean(pd_**2)),delta_error_RMSE_N=np.sqrt(np.mean((pd_-fd)**2))))
            if k==vkey:
                w=.5*(f+np.r_[0.,f[:-1]])*du/1000;wp=.5*(y+np.r_[0.,y[:-1]])*du/1000
                for i,a,c in branches(k):bw.append(dict(model=model,branch=i,reference_work_J=w[a:c].sum(),pred_work_J=wp[a:c].sum(),error_J=(wp-w)[a:c].sum()))
    print(fold,'done',[(k,v.lambda_pair,v.repeat_ridge) for k,v in best.items()],flush=True)
m=pd.DataFrame(out);m['group']=np.where(m.role.eq('large'),'large_axial',np.where(m.role.eq('v85_diagnostic'),'v85',m.fold+'_'+m.interface));cols=['force_NRMSE_pct_peak','path_scale_error_pct','window_abs_error_pct','branch_work_error_pct','increment_slope_RMSE_N_mm','pair_delta_RMSE_N'];sm=m.groupby(['group','model'])[cols].mean().reset_index()
for name,df in [('metrics',m),('group_metrics',sm),('inner_validation',pd.DataFrame(inner)),('inner_manifest',pd.DataFrame(im)),('selected_weights',pd.DataFrame(sel)),('state_audit',pd.DataFrame(aud)),('repeated_pairs',pd.DataFrame(pr)),('v85_branch_work',pd.DataFrame(bw)),('split_manifest',pd.DataFrame(manifest))]:df.to_csv(R/(name+'.csv'),index=False)
pd.concat(pred).to_csv(R/'predictions.csv.gz',index=False,compression='gzip');np.savez_compressed(R/'coefficients.npz',**coef)
print(sm.to_string(index=False));print(m[m.role.eq('v85_diagnostic')][['model','net_work_J','pred_net_work_J']].to_string(index=False))
