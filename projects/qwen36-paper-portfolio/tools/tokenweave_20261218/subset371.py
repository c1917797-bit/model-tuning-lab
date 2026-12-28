"""Small visibility check within the existing yyp lease only. No weights."""
from pathlib import Path
import sys,subprocess as sp, json, os
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/"tw363"))
import resume363 as base
r=base.load()
w,stamp=base.scope(r,root,sys.argv[1])
t=r.n.score.context(r.q.D,32)
label="tw371-subset-"+sys.argv[2][:8]
wheel=root/"portable371"/"q38_weave-0.3.0-py3-none-any.whl"
base.require(base.digest(wheel)==sys.argv[2],"wheel")
base.require(sorted(p.name for p in Path("/dev").glob("davinci[0-9]*"))==
             ["davinci2","davinci3","davinci4","davinci5"],"isolation")
if len(sys.argv)==3:
    base.remaining(r,w,root,"wait")
    base.require(not list(root.glob(label+".*")),"duplicate")
    cmd=[sys.executable,"-B",str(r.q.MAIN),"--config",str(root/"YYP_LEASE_CONFIG.json"),"--wait-seconds","60",
         "tp4",label,"--","timeout","-k","15s","90s",sys.executable,"-B",*sys.argv,"child"]
    sp.run(cmd,check=True)
    print(base.terminal(r,root,label,w))
else:
    owner=t.h.owner_dir()
    base.require(owner.parent==root and owner.name.startswith(label+".") and r.n.lease.live(t,owner)[0]==stamp,"owner")
    base.remaining(r,w,root,"run")
    code="""import sys,os,torch,torch_npu,json
sys.path.insert(0,sys.argv[1])
from q38_weave.device import physical
n=torch.npu.device_count()
print('Q38_VISIBILITY count',n,flush=True)
if n!=2:raise RuntimeError('unexpected logical count')
torch.npu.init()
devices=[physical(i) for i in range(n)]
print('Q38_VISIBILITY mapping',devices,flush=True)
if len(set(devices))!=2 or not set(devices)<={2,3,4,5}:raise RuntimeError('unexpected mapping')
from q38_weave.device import ensure_current
from q38_weave.tw_lean import indices
for i in range(n):
    with torch.npu.device(i):
        d=torch.device('npu',i)
        ensure_current(torch,i,d)
        tensors=indices(torch,d,7170,2304)
        if not tensors or not all(a.device.index==i for a in tensors):raise RuntimeError('unexpected allocation')
        torch.npu.synchronize()
        print('Q38_VISIBILITY tensors',i,devices[i],len(tensors),flush=True)"""
    sp.run([t.original[0],"-B","-c",code,str(wheel)],env=dict(t.env,ASCEND_RT_VISIBLE_DEVICES="1,3"),check=True,timeout=70)
