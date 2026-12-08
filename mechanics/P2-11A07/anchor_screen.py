"""P2-11A07 offline evidence: report component observations and monotonic straight anchorage.
No OpenSees calculations. N, mm, MPa. Tail stress=0; tail slip is continuation parameter.
"""
from pathlib import Path
import json, numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent
OUT=HERE/'results'; OUT.mkdir(exist_ok=True)
D=15.9; LBAR=546.1; ES=200000.; FY=471.6013988412; B=.01; P=653.86
AREA=np.pi*D**2/4; DIAM_BARS=542.9
OBS={'815':(4876.8,[3.5,5.25,7,10.5,17.5],[23,28,30,29,28]),'1015':(6096.,[5,7.5,10,15,25],[24,29,31,28,26])}

def tau(s):
    return np.where(s<.2,31*s,np.where(s<.4,6.2,np.where(s<1,6.2-8*(s-.4),1.4)))
def strain(sig):
    return np.sign(sig)*(np.minimum(np.abs(sig),FY)/ES + np.maximum(np.abs(sig)-FY,0)/(ES*B))
def rhs(s,sig): return strain(sig),4/D*tau(s)
def integrate(tail,n):
    s=tail.copy(); sig=np.zeros_like(s); h=LBAR/n; integral=np.zeros_like(s)
    for i in range(n):
        a,b=rhs(s,sig); c,d=rhs(s+h*a/2,sig+h*b/2); e,f=rhs(s+h*c/2,sig+h*d/2); g,j=rhs(s+h*e,sig+h*f)
        snew=s+h*(a+2*c+2*e+g)/6; signew=sig+h*(b+2*d+2*f+j)/6
        integral += np.pi*D*h*(tau(s)+tau(snew))/2
        s,sig=snew,signew
    return s,sig,integral

def main():
    obs=[]; pars={}
    for spec,(H,targets,slip) in OBS.items():
        d=pd.read_csv(HERE/'inputs'/f'PEER_LEHMAN_{spec}_typeIII_Ltop0_scenario.csv');u=d.displacement_mm.to_numpy(); raw=d.force_reported_kN.to_numpy(); a=np.arctan(u/(H+450)); cor=raw-P*np.sin(a)
        assert np.max(np.abs(cor-d.net_horizontal_shear_kN_Ltop0_scenario))<1e-8
        # Same-elevation, constant vertical P model moment proxy, not measured bending moment.
        mom=(cor*H+P*u)/1000
        rows=[]
        for level,(target,pct) in enumerate(zip(targets,slip),1):
            U=target*25.4; tol=max(2.,.015*U); pos=np.flatnonzero((u>0)&(abs(u-U)<=tol)); neg=np.flatnonzero((u<0)&(abs(u+U)<=tol)); assert len(pos) and len(neg)
            ip=int(pos[np.argmax(mom[pos])]); im=int(neg[np.argmin(mom[neg])]); M=(mom[ip]-mom[im])/2; theta=(pct/100)*U/H
            assert M>0 and theta>0
            rows.append(dict(specimen=spec,level=level,target_in=target,target_mm=U,slip_pct_reported=pct,slip_displacement_mm=U*pct/100,theta_proxy_rad=theta,differential_bar_slip_mm=theta*DIAM_BARS,conditional_moment_proxy_kNm=M,Ksec_proxy_kNm_per_rad=M/theta,positive_source_index=ip+1,negative_source_index=im+1,positive_source_u_mm=u[ip],negative_source_u_mm=u[im],window_mm=tol,source='PEER Report Table 3.7/3.8 + SPD raw path; windowed moment proxy, not synchronous measured M-theta'))
        obs+=rows
        pars[spec]={'elastic_K_Nmm_per_rad':float(np.median([r['Ksec_proxy_kNm_per_rad'] for r in rows])*1e6),'points_M_Nmm_theta_rad':[[float(rows[k]['conditional_moment_proxy_kNm']*1e6),float(rows[k]['theta_proxy_rad'])] for k in [0,2,4]],'source':'training specimen only: Table 3.7/3.8 target levels 1,3,5; symmetric moment proxy; not direct bar law'}
    pd.DataFrame(obs).to_csv(OUT/'slip_observations.csv',index=False,encoding='utf-8-sig')
    (OUT/'spring_candidates.json').write_text(json.dumps(pars,indent=2),encoding='utf-8')
    tail=np.unique(np.r_[0,np.geomspace(1e-6,20,601),np.linspace(.1,1.2,221)])
    data={'tail_slip_mm':tail}; stats=[]
    for n in (200,400,800):
        s,sig,Fbond=integrate(tail,n); F=sig*AREA
        data.update({f'interface_slip_{n}_mm':s,f'interface_stress_{n}_MPa':sig,f'interface_force_{n}_N':F,f'bond_integral_{n}_N':Fbond,f'force_residual_{n}_N':F-Fbond})
        stats.append({'segments':n,'n_states':len(tail),'max_stress_MPa':float(sig.max()),'max_force_kN':float(F.max()/1000),'max_abs_force_residual_N':float(np.max(abs(F-Fbond))),'max_interface_slip_mm':float(s.max()),'negative_interface_slip_increment_count':int((np.diff(s)<0).sum())})
    df=pd.DataFrame(data);df.to_csv(OUT/'straight_anchor_paths.csv',index=False,encoding='utf-8-sig')
    stats[-1]['max_stress_difference_400_800_MPa']=float(np.max(abs(df.interface_stress_800_MPa-df.interface_stress_400_MPa)))
    stats[-1]['max_slip_difference_400_800_mm']=float(np.max(abs(df.interface_slip_800_mm-df.interface_slip_400_mm)))
    pd.DataFrame(stats).to_csv(OUT/'anchor_numerical_summary.csv',index=False,encoding='utf-8-sig')
    fig,ax=plt.subplots(figsize=(8,5));ax.plot(df.interface_slip_800_mm,df.interface_stress_800_MPa);ax.axhline(FY,ls='--',label='Reported longitudinal yield');ax.set(xlabel='Interface slip (mm)',ylabel='Bar stress (MPa)',title='Straight anchorage continuation (free end, monotonic envelope)');ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(OUT/'straight_anchor_continuation.png',dpi=180);plt.close(fig)
    print(pd.DataFrame(obs)[['specimen','target_mm','slip_pct_reported','theta_proxy_rad','conditional_moment_proxy_kNm','Ksec_proxy_kNm_per_rad']].to_string(index=False)); print(pd.DataFrame(stats).to_string(index=False)); print(json.dumps(pars,indent=2))
if __name__=='__main__':main()
