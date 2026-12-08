"""Local-only importer: manually obtained PEER TXT, mm/kN, two header lines."""
from pathlib import Path
import hashlib,json,argparse
import numpy as np,pandas as pd
R=Path(__file__).resolve().parent
S=R/'experimental'/'source'
def digest(a):return hashlib.sha256(''.join(f'{u:.9f},{f:.9f}\n' for u,f in a).encode()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--input-dir',type=Path,default=R/'private_inputs');a=p.parse_args()
 m=json.loads((S/'expected_observations.json').read_text());frames=[];tables={}
 k=pd.read_csv(S/'kawashima_old_observations.csv.gz');new=pd.read_csv(S/'new_observations.csv.gz')
 assert new.groupby('specimen').size().to_dict()==m['new_counts']
 for s in m['order']:
  if s.startswith('PEER'):
   j=s[4:];src=a.input_dir/f'leh{j}.txt'
   x=np.loadtxt(src,skiprows=2);assert x.shape==(m['old'][s]['n'],2) and np.isfinite(x).all(),f'Invalid record {s}'
   u,f=x.T;fN=f*1000;g=pd.DataFrame(dict(specimen=s,step=np.arange(1,len(u)+1),u_mm=u,force_N=fN));H={'815':4876.8,'1015':6096.}[j];alpha=np.arctan(u/(H+450.));ph=653.86*np.sin(alpha)
   tables[j]=pd.DataFrame(dict(displacement_mm=u,force_reported_kN=f,drift_pct=u/H*100,alpha_rad_Ltop0_scenario=alpha,alpha_deg_Ltop0_scenario=np.degrees(alpha),P_horizontal_kN_Ltop0_scenario=ph,net_horizontal_shear_kN_Ltop0_scenario=f-ph,correction_status='DERIVED_TYPE_IV_LTOP0_CONDITIONAL',source_file=f'Lehman_{j}_leh{j}.txt'))
  else:g=k[k.specimen==s].copy()
  assert len(g)==m['old'][s]['n'] and digest(g[['u_mm','force_N']].to_numpy())==m['old'][s]['sha256_canonical_mm_N'],f'Source mismatch: {s}. Do not bypass; check original source and units.'
  frames.append(g);print(s,len(g),'canonical fingerprint matched')
 for j,d in tables.items():
  for name in ['P2-11A04_model_reconstruction_bundle','P2-11A06','P2-11A07']:
   out=R/'mechanics'/name/'inputs';out.mkdir(parents=True,exist_ok=True);d.to_csv(out/f'PEER_LEHMAN_{j}_typeIII_Ltop0_scenario.csv',index=False,encoding='utf-8-sig')
 pd.concat(frames,ignore_index=True).to_csv(S/'source_observations.csv.gz',index=False,compression='gzip');print('Local inputs prepared: 12 specimens, 103864 rows. Do not commit local inputs.')
if __name__=='__main__':main()
