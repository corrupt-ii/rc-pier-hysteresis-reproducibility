from pathlib import Path
import pandas as pd, numpy as np, json, zipfile, argparse
HERE=Path(__file__).resolve().parent
K=6.894757293
E=200000.
FY=68.4*K
FC=4.9*K
EPS0=2*FC/(4700*np.sqrt(FC))

def branch(g):
    g=g.sort_values('point_order')
    g=g.iloc[:np.argmax(g.y_value.to_numpy())+1]
    # small backward drawing movements and duplicate x: median of coordinates at same strain
    return g.groupby('x_value',as_index=False).y_value_MPa.median().sort_values('x_value')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--archive',type=Path,default=HERE/'outputs_P2-11A04.zip');args=ap.parse_args()
    out=HERE/'screen_results';out.mkdir(exist_ok=True)
    d=pd.read_csv(HERE/'material_curves.csv'); rows=[]; predictions=[]; cases=[dict(case='BASE',b=.01,eps_co=None,fyh=96.9*K,fy=FY,changed='none')]
    for cid in ['LS_A','LS_B','LS_C']:
        q=branch(d[d.curve_id==cid]); x=np.linspace(.02,.10,161); assert x.min()>=q.x_value.min() and x.max()<=q.x_value.max()
        y=np.interp(x,q.x_value,q.y_value_MPa); v=E*(x-FY/E)
        b=max(0.,float(np.dot(v,y-FY)/np.dot(v,v)))
        for label,bv in [('baseline',.01),('fitted',b)]:
            yh=FY+bv*v;err=yh-y
            rows.append(dict(curve=cid,model='bilinear monotonic proxy',variant=label,b=bv,fy_MPa=FY,E_assumed_MPa=E,window='0.02–0.10',n=len(x),RMSE_MPa=np.sqrt(np.mean(err**2)),MAE_MPa=np.mean(abs(err))))
            predictions.extend(dict(curve=cid,variant=label,strain=a,digitized_MPa=c,prediction_MPa=f) for a,c,f in zip(x,y,yh))
        cases.append(dict(case='B_'+cid,b=b,eps_co=None,fyh=96.9*K,fy=FY,changed='steel hardening b only; derived from bilinear proxy'))
    conc=[]
    for cid in ['PC_A','PC_B']:
        q=branch(d[d.curve_id==cid]); ep=float(q.loc[q.y_value_MPa.idxmax(),'x_value']); x=np.linspace(.0001,min(ep,EPS0),100); y=np.interp(x,q.x_value,q.y_value_MPa)
        for label,e in [('baseline',EPS0),('digitized_peak_strain',ep)]:
            yh=FC*(2*x/e-(x/e)**2); err=yh-y
            conc.append(dict(curve=cid,variant=label,fc_report_MPa=FC,eps_peak=e,implied_E_MPa=2*FC/e,RMSE_MPa=np.sqrt(np.mean(err**2)),window_max_strain=x.max(),note='Concrete02 ascending parabola only; no post-peak/cyclic fit'))
        cases.append(dict(case='C_'+cid,b=.01,eps_co=ep,fyh=96.9*K,fy=FY,changed='cover peak strain and dependent core peak strain; fc fixed'))
    cases.append(dict(case='H_88ksi',b=.01,eps_co=None,fyh=88*K,fy=FY,changed='spiral strength/confinement only'))
    pd.DataFrame(rows).to_csv(out/'steel_screen.csv',index=False,encoding='utf-8-sig');pd.DataFrame(predictions).to_csv(out/'steel_predictions.csv',index=False);pd.DataFrame(conc).to_csv(out/'concrete_screen.csv',index=False,encoding='utf-8-sig');(HERE/'cases.json').write_text(json.dumps(cases,indent=2),encoding='utf-8')
    # Recalculate all baseline metrics independently from original pointwise data.
    if args.archive.exists():
        bas=[]
        with zipfile.ZipFile(args.archive) as z:
            assert z.testzip() is None
            for n in z.namelist():
                if not n.endswith('_pointwise_comparison.csv'): continue
                a=pd.read_csv(z.open(n));u=a.target_displacement_mm.to_numpy();p=a.model_base_shear_kN.to_numpy();raw=a.force_reported_kN.to_numpy();cor=a.force_Ltop0_scenario_kN.to_numpy();ph=raw-cor
                for name,yt,yp in [('raw_direct_diagnostic',raw,p),('TypeIV_Ltop0_conditional',cor,p),('raw_reconstructed_conditional',raw,p+ph)]:
                    err=yp-yt; work=lambda f: float(np.sum((f[1:]+f[:-1])*.5*np.diff(u)))
                    bas.append(dict(specimen=str(a.specimen.iloc[0]),mesh=a.mesh_label.iloc[0],channel=name,n=len(a),RMSE_kN=np.sqrt(np.mean(err**2)),MAE_kN=np.mean(abs(err)),R2=1-np.sum(err**2)/np.sum((yt-yt.mean())**2),positive_peak_error_pct=100*abs(yp.max()-yt.max())/abs(yt.max()),negative_peak_error_pct=100*abs(yp.min()-yt.min())/abs(yt.min()),target_signed_work_J=work(yt),model_signed_work_J=work(yp),max_axial_error_pct=a.axial_equilibrium_error_pct.abs().max(),max_horizontal_residual_kN=a.lateral_equilibrium_residual_kN.abs().max()))
        pd.DataFrame(bas).to_csv(out/'baseline_recomputed.csv',index=False,encoding='utf-8-sig')
    print(pd.DataFrame(rows).to_string(index=False));print(pd.DataFrame(conc).to_string(index=False));print(pd.DataFrame(cases).to_string(index=False))
if __name__=='__main__':main()
