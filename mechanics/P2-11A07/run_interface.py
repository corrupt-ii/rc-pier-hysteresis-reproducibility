"""Frozen materials; compare fixed, elastic and nonlinear interface proxies.
Only training specimen observations determine spring parameters. Both specimens historically accessed.
OpenSees 3.8.0 required. No prefilled solver results.
"""
from pathlib import Path
import argparse, json, traceback, hashlib, copy
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
HERE=Path(__file__).resolve().parent
EXPECTED={'815':2509,'1015':1955}; LENGTH={'815':4876.8,'1015':6096.}; P=653.86

def metrics(y,x):
    err=x-y; return {'RMSE_kN':float(np.sqrt(np.mean(err**2))),'MAE_kN':float(np.mean(abs(err))),'R2':float(1-np.sum(err**2)/np.sum((y-y.mean())**2)),'positive_peak_error_pct':float(100*abs(x.max()-y.max())/abs(y.max())),'negative_peak_error_pct':float(100*abs(x.min()-y.min())/abs(y.min()))}
def work(u,f): return float(np.sum(np.diff(u)*(f[1:]+f[:-1])/2))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--train',choices=['815','1015'],default='815');ap.add_argument('--output',default='outputs_P2-11A07');args=ap.parse_args()
    import peer_model as mod
    version=str(mod.ops.version()); assert version=='3.8.0',f'Expected 3.8.0, got {version}'
    root=HERE/args.output/f'calibration_{args.train}';root.mkdir(parents=True,exist_ok=False)
    cand=HERE/'results'/'spring_candidates.json'; c=json.loads(cand.read_text())[args.train]
    obs=pd.read_csv(HERE/'results'/'slip_observations.csv',dtype={'specimen':str})
    base=next(q for q in json.loads((HERE/'cases.json').read_text()) if q['case']=='BASE')
    mod.COMMON['steel_b']=base['b'];mod.COMMON['fy_long_MPa']=base['fy'];fys=base['fyh']
    cases={'A0_FIXED':None,'A1_ELASTIC':c['elastic_K_Nmm_per_rad'],'A2_FULL':{'points_M_Nmm_theta_rad':c['points_M_Nmm_theta_rad'],'pinchX':1.,'pinchY':1.},'A3_PINCH':{'points_M_Nmm_theta_rad':c['points_M_Nmm_theta_rad'],'pinchX':.5,'pinchY':.5}}
    freeze={'train':args.train,'heldout':'1015' if args.train=='815' else '815','version':version,'spring_source_sha256':hashlib.sha256(cand.read_bytes()).hexdigest(),'model_source_sha256':hashlib.sha256((HERE/'peer_model.py').read_bytes()).hexdigest(),'material':base,'interface_candidates':cases,'scope':'Retrospective mechanism comparison, not a prospective blind test or cyclic interface calibration. A3 pinching parameters assumed. All candidates frozen before evaluating either specimen.'}
    (root/'frozen_config.json').write_text(json.dumps(freeze,indent=2),encoding='utf-8')
    rows=[]; targets=[]
    for specimen in (args.train,freeze['heldout']):
        H=LENGTH[specimen];mod.SPECIMENS[specimen]['n_ele']=8 if specimen=='815' else 10
        src=pd.read_csv(HERE/'inputs'/mod.SPECIMENS[specimen]['input_csv']); role='calibration' if specimen==args.train else 'heldout'
        for case,spring in cases.items():
            path=root/role/specimen/case;path.mkdir(parents=True)
            res={'specimen':specimen,'role':role,'case':case,'status':'FAIL','eligible':False,'rows':0}
            try:
                summary=mod.run_case(specimen_key=specimen,fy_case=case,fyh=fys,input_dir=HERE/'inputs',output_dir=path,max_du_mm=2.,max_recursion=7,model_variant=case,slip_spring_k=spring)
                d=pd.read_csv(next(path.rglob('*_pointwise_comparison.csv'))); n=len(d)
                u=d.model_top_displacement_mm.to_numpy(float); target=d.target_displacement_mm.to_numpy(float); raw=d.force_reported_kN.to_numpy(float); cor=d.force_Ltop0_scenario_kN.to_numpy(float); f=d.model_base_shear_kN.to_numpy(float); theta=d.base_interface_rotation_rad.to_numpy(float); moment=d.base_support_moment_kNm.to_numpy(float)
                align=bool(n<=len(src) and np.array_equal(d.point_index,np.arange(1,n+1)) and np.allclose(target,src.displacement_mm.iloc[:n],rtol=0,atol=1e-8) and np.allclose(raw,src.force_reported_kN.iloc[:n],rtol=0,atol=1e-8) and np.allclose(cor,src.net_horizontal_shear_kN_Ltop0_scenario.iloc[:n],rtol=0,atol=1e-8))
                ax=float(d.axial_equilibrium_error_pct.abs().max()); hor=float(d.lateral_equilibrium_residual_kN.abs().max()); disp=float(np.max(abs(u-target))); mom_res=moment-(f*H+P*u)/1000; mr=float(np.max(abs(mom_res)))
                finite=bool(np.isfinite(d.select_dtypes(include='number').to_numpy()).all())
                ok=bool(summary['status']=='COMPLETED' and n==EXPECTED[specimen] and summary['convergence_failures']==0 and align and finite and ax<=1 and hor<=.001 and disp<=1e-6 and mr<=.01)
                # theta sign convention: global positive Rz gives negative horizontal rigid-body tip displacement.
                d['interface_equiv_top_disp_signed_mm']=-theta*H;d['base_moment_equilibrium_residual_kNm']=mom_res;d['raw_force_reconstructed_conditional_kN']=f+raw-cor
                d.to_csv(path/'audited_path.csv',index=False,encoding='utf-8-sig')
                res.update(status=summary['status'],eligible=ok,rows=n,alignment=align,axial_error_pct=ax,horizontal_residual_kN=hor,displacement_error_mm=disp,moment_residual_kNm=mr,max_abs_interface_rotation_rad=float(np.max(abs(theta))),net_work_model_kNmm=work(u,f),net_work_target_conditional_kNmm=work(u,cor))
                for key,y,x in [('raw_direct',raw,f),('TypeIV_conditional',cor,f),('raw_reconstructed_conditional',raw,f+raw-cor)]:res.update({key+'_'+k:v for k,v in metrics(y,x).items()})
                errors=[]
                for _,q in obs[obs.specimen==specimen].iterrows():
                    ip,im=int(q.positive_source_index)-1,int(q.negative_source_index)-1
                    if max(ip,im)>=n:continue
                    # fixed row identities selected from measurement moment windows; no nearest predicted-peak substitution.
                    frac=float(100*H*(abs(theta[ip])+abs(theta[im]))/2/q.target_mm)
                    err=frac-q.slip_pct_reported;errors.append(err)
                    targets.append({'specimen':specimen,'role':role,'case':case,'level':int(q.level),'target_mm':q.target_mm,'report_slip_pct':q.slip_pct_reported,'model_slip_pct_proxy':frac,'difference_percentage_points':err,'positive_source_index':ip+1,'negative_source_index':im+1,'case_eligible':ok,'note':'Report slip fractions and force-window rows are not proven synchronous; diagnostic comparison only.'})
                res['slip_levels_compared']=len(errors);res['slip_proxy_MAE_percentage_points']=float(np.mean(abs(np.asarray(errors)))) if errors else None
                if isinstance(spring,dict):res['fraction_abs_theta_beyond_last_backbone_point']=float(np.mean(abs(theta)>spring['points_M_Nmm_theta_rad'][-1][1]))
            except Exception as e:
                res['error']=str(e);(path/'traceback.txt').write_text(traceback.format_exc(),encoding='utf-8')
            finally:mod.ops.wipe()
            rows.append(res);(path/'audit.json').write_text(json.dumps(res,indent=2,allow_nan=False),encoding='utf-8');print(specimen,case,res['status'],res['eligible'],res.get('TypeIV_conditional_RMSE_kN'))
            pd.DataFrame(rows).to_csv(root/'interface_metrics.csv',index=False,encoding='utf-8-sig');pd.DataFrame(targets).to_csv(root/'slip_component_comparison.csv',index=False,encoding='utf-8-sig')
    print('Finished. Incomplete or equilibrium-failed cases are not comparable as full-path results.')
if __name__=='__main__':main()
