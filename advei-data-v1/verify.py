"""Verify this public summary release and calculate selected summary statistics."""
from pathlib import Path
from collections import Counter
from math import isclose
import csv,hashlib,json,runpy
if not __debug__:raise SystemExit('Run without -O to enable assertions')
root=Path(__file__).resolve().parent
def read(name):
    with (root/name).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
lines=(root/'SHA256SUMS').read_text().splitlines()
for line in lines:
    digest,name=line.split('  ',1)
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest,name
print('SHA-256 OK:',len(lines),'files')
graph=json.loads((root/'S2/topology.jsonld').read_text(encoding='utf-8'))['@graph']
nodes={a['@id'] for a in graph if a['@type']!='bp:Relationship'}
edges=[a for a in graph if a['@type']=='bp:Relationship']
assert len(nodes)==240 and len(edges)==481
assert all(a[k]['@id'] in nodes for a in edges for k in ('source','target'))
assert Counter(a['status'] for a in read('S2/rules_v17_2.csv'))=={'PASS':15,'PASS_METADATA_ONLY':3,'INSUFFICIENT_EVIDENCE':2}
mut=read('S2/mutation_summary.csv')
assert sum(int(a['mutations']) for a in mut)==27 and all(a['detected']==a['mutations'] for a in mut)
ids=read('S3/identity_summary.csv')[0]
assert sum(int(a['records']) for a in read('S3/source_counts.csv'))==int(ids['records'])==380
cyc=read('S4/cyclic_summary.csv')[0]
assert int(cyc['protocols'])==27 and int(cyc['simulated_states'])==81582
comp={a['model']:float(a['mean_NRMSE_pct']) for a in read('S4/history_comparison.csv')}
reduction=100*(1-comp['ExtraTrees_history']/comp['ExtraTrees_current'])
assert isclose(reduction,59.31745,abs_tol=0.0001)
print('Relative reduction in mean peak-normalized RMSE (%):',reduction)
mesh=read('S4/mesh_intervals.csv')
assert all(float(a['upper_inclusive_mm'])==float(b['lower_exclusive_mm']) for a,b in zip(mesh,mesh[1:]))
eligible=sum(int(a['eligible']) for a in mesh)
total=sum(int(a['stations']) for a in mesh)
maximum=max(float(a['max_GCI_pct']) for a in mesh)
assert (eligible,total)==(570,571) and isclose(maximum,0.006134326,abs_tol=1e-9)
print('Conditional GCI coverage:',eligible,'of',total,'maximum (%):',maximum)
# Algebraic unit tests on arbitrary numbers. No study paths are used.
f=runpy.run_path(str(root/'S5/metrics.py'))
assert f['external_work']([0,1,0],[0,1000,0])==(0.,1.)
assert f['nrmse_pct']([1,1],[0,0])==100
assert f['conditional_gci_pct'](2,1,2) is None
assert isclose(f['conditional_gci_pct'](1,3,4),31.25)
print('Public summary checks passed.')
