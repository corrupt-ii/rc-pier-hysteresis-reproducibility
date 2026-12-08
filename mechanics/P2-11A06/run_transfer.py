# -*- coding: utf-8 -*-
"""Retrospective specimen-level transfer; selection uses training specimen only.
Candidate cases fixed before member fitting. No test force used for selection.
"""
from pathlib import Path
import argparse, copy, json, sys, hashlib, traceback
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
HERE=Path(__file__).resolve().parent
import A7_7_35_PATCH01_support_reaction_fix as mod
BASE=copy.deepcopy(mod.COMMON)
ORIGINAL_PROPS=mod.section_properties
CASES=json.loads((HERE/'cases.json').read_text(encoding='utf-8'))
BY={c['case']:c for c in CASES}
MESH={'815':8,'1015':10}
EXPECTED={'815':2509,'1015':1955}

def run(spec,c,root):
    mod.COMMON.clear();mod.COMMON.update(copy.deepcopy(BASE))
    mod.COMMON['steel_b']=c['b'];mod.COMMON['fy_long_MPa']=c['fy']
    mod.SPECIMENS[spec]['n_ele']=MESH[spec]
    def props(fyh):
        q=ORIGINAL_PROPS(fyh)
        if c['eps_co'] is not None:
            old=q['eps_co_assumed'];new=c['eps_co'];q['eps_co_assumed']=new
            q['Ec_assumed_MPa']=2*q['fc_unconfined_MPa']/new
            q['eps_cc_Mander']*=new/old
        return q
    mod.section_properties=props
    p=root/spec/c['case'];p.mkdir(parents=True,exist_ok=True)
    result={'specimen':spec,'case':c['case'],'status':'FAIL','eligible':False,'parameters':c}
    try:
        s=mod.run_case(specimen_key=spec,fy_case=c['case'],fyh=c['fyh'],input_dir=HERE/'inputs',output_dir=p,max_du_mm=2.,max_recursion=7,model_variant='A0',slip_spring_k=None)
        a=pd.read_csv(next(p.rglob('*_pointwise_comparison.csv')))
        source=pd.read_csv(HERE/'inputs'/mod.SPECIMENS[spec]['input_csv'])
        u=a.target_displacement_mm.to_numpy(float); pred=a.model_base_shear_kN.to_numpy(float); raw=a.force_reported_kN.to_numpy(float); cor=a.force_Ltop0_scenario_kN.to_numpy(float)
        assert len(a)<=len(source)
        alignment=np.allclose(u,source.displacement_mm.iloc[:len(a)],rtol=0,atol=1e-8) and np.allclose(raw,source.force_reported_kN.iloc[:len(a)],rtol=0,atol=1e-8) and np.allclose(cor,source.net_horizontal_shear_kN_Ltop0_scenario.iloc[:len(a)],rtol=0,atol=1e-8)
        ax=float(a.axial_equilibrium_error_pct.abs().max());hr=float(a.lateral_equilibrium_residual_kN.abs().max());du=float((a.model_top_displacement_mm-a.target_displacement_mm).abs().max())
        eligible=bool(s['status']=='COMPLETED' and s['convergence_failures']==0 and len(a)==EXPECTED[spec] and alignment and np.isfinite(a.select_dtypes(include='number').to_numpy()).all() and ax<=1 and hr<=.001 and du<=1e-6)
        def metrics(y,x):
            e=x-y; return dict(RMSE_kN=float(np.sqrt(np.mean(e**2))),MAE_kN=float(np.mean(abs(e))),R2=float(1-np.sum(e**2)/np.sum((y-y.mean())**2)),positive_peak_error_pct=float(100*abs(x.max()-y.max())/abs(y.max())),negative_peak_error_pct=float(100*abs(x.min()-y.min())/abs(y.min())))
        result.update(status=s['status'],eligible=eligible,rows=len(a),alignment=bool(alignment),axial_error_pct=ax,horizontal_residual_kN=hr,max_displacement_error_mm=du,raw_direct=metrics(raw,pred),TypeIV_conditional=metrics(cor,pred),raw_reconstructed_conditional=metrics(raw,pred+raw-cor))
    except Exception as e:
        result['error']=str(e);(p/'traceback.txt').write_text(traceback.format_exc(),encoding='utf-8')
    finally:
        mod.ops.wipe();mod.section_properties=ORIGINAL_PROPS
        mod.COMMON.clear();mod.COMMON.update(copy.deepcopy(BASE))
    (p/'audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--train',choices=['815','1015'],default='815');ap.add_argument('--criterion',choices=['TypeIV_conditional','raw_direct'],default='TypeIV_conditional');ap.add_argument('--output',default='outputs_P2-11A06');args=ap.parse_args()
    version=str(mod.ops.version());assert version=='3.8.0',f'Required OpenSees 3.8.0, got {version}'
    test='1015' if args.train=='815' else '815'; root=HERE/args.output/f'train_{args.train}_{args.criterion}'
    if root.exists(): raise SystemExit(f'Output exists: {root}; choose a new --output to avoid overwriting frozen results.')
    root.mkdir(parents=True)
    source_hash=hashlib.sha256((HERE/'cases.json').read_bytes()).hexdigest()
    results=[run(args.train,c,root/'training') for c in CASES]
    good=[r for r in results if r['eligible']]
    (root/'training_results.json').write_text(json.dumps(results,indent=2,allow_nan=False),encoding='utf-8')
    if not good: raise SystemExit('No eligible training candidates; stop transfer.')
    winner=min(good,key=lambda r:(r[args.criterion]['RMSE_kN'],r['case']))
    freeze={'train':args.train,'test':test,'criterion':args.criterion,'winner':winner['case'],'parameters':winner['parameters'],'candidate_file_sha256':source_hash,'OpenSees_version':version,'scope':'retrospective transfer, both specimens historically accessed; not prospective blind test'}
    (root/'frozen_selection.json').write_text(json.dumps(freeze,indent=2),encoding='utf-8')
    # Only winner and fixed baseline evaluated in held-out specimen after selection.
    test_results=[run(test,BY[k],root/'heldout') for k in dict.fromkeys(['BASE',winner['case']])]
    (root/'heldout_results.json').write_text(json.dumps(test_results,indent=2,allow_nan=False),encoding='utf-8')
    rows=[]
    for role,rr in [('training',results),('heldout',test_results)]:
        for r in rr:
            row={k:r.get(k) for k in ('specimen','case','status','eligible','rows','axial_error_pct','horizontal_residual_kN','max_displacement_error_mm')};row['role']=role
            for ch in ('raw_direct','TypeIV_conditional','raw_reconstructed_conditional'):
                row.update({f'{ch}_{k}':v for k,v in r.get(ch,{}).items()})
            rows.append(row)
    pd.DataFrame(rows).to_csv(root/'transfer_metrics.csv',index=False,encoding='utf-8-sig');print('Frozen selection:',winner['case']);print(pd.DataFrame(rows).to_string(index=False))
if __name__=='__main__':main()
