"""Standalone replica of the yyp oval2..4 screen. Use inside nk-sweep.
Run under MAIN with the correct single-card ordinal, passing a unique output
directory and a seed of 50000, 50001 or 50002. Requires the frozen sweep.
"""
import sys
import json
import hashlib
from pathlib import Path

root=Path.cwd()
pins={"xy_linear30.py":"838bedaecfa04c9ed61ec04a27f574f5e0c1fb45d652776125a6e9bea7f4f912",
      "xy_sweep30.py":"e050c3444a1b8249876b122e410448497c5959c6b49d28d981784f46e77ce484"}
if not all(hashlib.sha256((root/name).read_bytes()).hexdigest()==sha for name,sha in pins.items()):
    raise ValueError("unapproved sweep sources")
if len(sys.argv)!=3 or int(sys.argv[2]) not in (50000,50001,50002):
    raise ValueError("expected output directory and one of three registered seeds")
sys.path.insert(0,str(root))
import torch,torch_npu,xy_linear30 as k,xy_sweep30 as x
torch.npu.set_device(0)
gen=torch.Generator(device='cpu')
s=int(sys.argv[2])
out=[]
with torch.no_grad(),torch.npu.stream(torch.npu.Stream()):
 w=torch.randn((5120,1536),dtype=torch.bfloat16,generator=gen.manual_seed(s)).to('npu:0')
 for m in (4081,4096,2346,2610):
  a=torch.randn((m,1536),dtype=torch.bfloat16,generator=gen.manual_seed(s+m)).to('npu:0')
  row=dict(seed_w=s,seed_x=s+m,m=m,n=5120,k=1536,cases={})
  x._case(k,torch_npu,a,w,[4],20,row)
  v=row["cases"]["4"]
  print(m,v["exact"],v.get("delta_pct"))
  out.append(row)
with (Path(sys.argv[1])/"screen.json").open("x") as f:json.dump(out,f,allow_nan=False)
