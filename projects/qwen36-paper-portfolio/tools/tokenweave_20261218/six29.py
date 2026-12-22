"""Run inside tw19wd with the absolute parent directory of D as the argument."""
from pathlib import Path
import json,sys,hashlib,itertools
r=Path(sys.argv[1])
p=['tw28-open.bvBpsSm4/Bobs','tw28-match.5OrVm6Kt/Aobs','tw28-repeat.6SLmOLxG/Aobs','tw29-pack.ouL2C3X6/Aobs','tw29-combo.VqjBmL3F/Bobs','tw29-both.iU4MMSPo/Bobs']
def load(x):
 f=r/x/'q38_observe/sample-0.jsonl'; data=f.read_bytes()
 assert hashlib.sha256(data).hexdigest()+'  ./'+x.split('/')[1]+'/q38_observe/sample-0.jsonl' in Path(x.split('/')[0]+'.evidence').read_text().splitlines()
 a=[json.loads(i) for i in data.splitlines()[1:]]
 return [(l['step'],l['rows'],l['results']) for l in a], [(l['step'],x) for l in a if l['trace26'] for x in l['trace26']['scores']]
o=[load(x) for x in p]
assert all(a==o[0][0] and len(b)==512 for a,b in o)
for i,j in itertools.combinations(range(len(p)),2):
 print(i,j,[[k+1 for k,((_,u),(_,v)) in enumerate(zip(o[i][1],o[j][1])) if u[field]!=v[field]] for field in ('hidden','logits','top')])
