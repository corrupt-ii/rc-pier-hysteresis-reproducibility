import numpy as np
from scipy.optimize import brentq
fr=np.array([.015625,.03125,.0625,.125,.1875,.25,.375,.5,.625,.75,.875,1,1.25]);qs=np.array([0,.25,.5,.75])
def history(u,amp):
 v=u/amp;du=np.diff(v,prepend=0.);z=[];p=np.zeros(13)
 for d in du:p=np.clip(p+d,-fr,fr);z.append(p/fr)
 z=np.array(z);G=np.sign(v[:,None])*.5*np.maximum(abs(v[:,None])-qs,0)**2
 A=np.cumsum(abs(np.diff(G,axis=0,prepend=np.zeros((1,4)))),axis=0)
 N=np.maximum.accumulate(np.maximum(G,0),axis=0)+np.maximum.accumulate(np.maximum(-G,0),axis=0)
 rep=np.maximum(A-N,0);gate=np.column_stack([v,z[:,[0,4,8,12]]]);core=np.column_stack([v,np.tanh(v),np.tanh(2*v),np.sign(du)])
 inter=lambda h:(h[:,:,None]*gate[:,None,:]).reshape(len(v),-1)
 return {'Current':core,'Stop':np.column_stack([core,z]),'D':np.column_stack([core,z,inter(-np.expm1(-A/4))]),'NR':np.column_stack([core,z,inter(-np.expm1(-N/4)),inter(-np.expm1(-rep/4))])}
# Section: positive compression; concrete parabola up to .002, plateau afterwards; no tension.
# Ideal perfectly plastic steel, Es=200 GPa. Concrete displaced by bars subtracted.
def section(d,fc,P,fy,nb,As,r,n):
 rad=d/2;y=np.linspace(-rad,rad,n+1);yc=(y[:-1]+y[1:])/2
 def prim(x):return x*np.sqrt(np.maximum(rad**2-x*x,0))+rad**2*np.arcsin(np.clip(x/rad,-1,1))
 ac=np.diff(prim(y));ys=r*np.cos(np.arange(nb)*2*np.pi/nb);Es=200000.;ey=fy/Es
 def sc(e):
  x=np.clip(e/.002,0,1);return fc*(2*x-x*x)
 def res(k):
  e0=k*max(abs(ys))-ey; c=sc(e0+k*yc);s=np.clip(Es*(e0+k*ys),-fy,fy)-sc(e0+k*ys)
  return (ac@c+As/nb*s.sum(),(ac*yc)@c+As/nb*(ys@s),e0)
 k=brentq(lambda k:res(k)[0]-P,0,.01,xtol=1e-16);ax,m,e=res(k)
 return k,m,ax-P,e,e+k*rad
def metric(u,f,p):
 w=.5*(f[1:]+f[:-1])*np.diff(u)/1000;wp=.5*(p[1:]+p[:-1])*np.diff(u)/1000;e=p-f
 return dict(n=len(f),force_RMSE_kN=np.sqrt(np.mean(e**2))/1000,force_NRMSE_pct=100*np.sqrt(np.mean(e**2))/max(abs(f)),ref_peak_kN=max(abs(f))/1000,pred_peak_kN=max(abs(p))/1000,net_work_J=w.sum(),pred_net_work_J=wp.sum(),net_work_bias_pct=100*(wp.sum()-w.sum())/abs(w.sum()),path_scale_error_pct=100*abs(wp.sum()-w.sum())/np.sum(abs(w)))
