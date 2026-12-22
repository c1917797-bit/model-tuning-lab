"""On the owner node only, verify the recorded 32K and 64K projection cuts."""
from pathlib import Path
from collections import Counter
import json,sys,hashlib
EXPECTED={32768:["737dd0e71471dedd9ee8957bfa656e078876c38d042af755db4f9da3755057d0","8f0e59feea72a14f9517c5e983b8cce988440bf14ab8b1ea8ba8d7491aaba295","b2b6dbac50c11bb65e1e4d0e95f6ac342c1d719a3d273019855cd99bded07fdc","90ff1bc1eea0d6eaacc66b0acf129344303315279b193bb52a1ea62c8102569f"],
          65536:["2fcc80069b2efa9f9185e864d41899ebd9d6076e8365cbe266dff08e75a5c0b1","8da80d77e9cb0d272e24234eff81f9f1c64256d9a7e6ffc82f5e003191c256e7","5bca85ea9dcea1b2582c4fa3c619d21e4910a25cd5808de114844826a9feff05","cad9ffb78cd63e066bfa6db03c209934e077f458c0c0d7536e6271019515d2d1"]}
if not __debug__:raise SystemExit("use normal interpreter flags")
r=Path(sys.argv[1])
for ctx,tag in [(32768,"tw26-cv.9PbeK9jV"),(65536,"tw26-lv.wqyNUjTF")]:
 root=r/tag
 profiles=[]
 for rank in range(4):
  f=root/'candidate/q38_weave'/f'rank-{rank}.jsonl'
  b=f.read_bytes();s=hashlib.sha256(b).hexdigest()
  if s!=EXPECTED[ctx][rank]:raise ValueError("unbound source")
  headers=[json.loads(line) for line in b.splitlines()]
  assert headers[0]['rank']==rank and headers[0]['physical']==rank+2
  rows=headers[1:]
  assert all(q['calls']==63 and q['checks']==189 and not q['failed'] and q['input_checks']==189 and not q['input_failed'] for q in rows)
  profiles.append([(q['n'],q['k']) for q in rows])
  print(rank,s)
 assert profiles[0]==profiles[1]==profiles[2]==profiles[3]
 h=Counter(m for n,k in profiles[0] for m in (k,k,n-2*k))
 print(ctx,len(rows),len(h),h.most_common(26),[h[i] for i in [2304,2688,2576,2592,2346,2610,4081,4096]])
 print("sum",sum(h.values()),sum(m*h[m] for m in h))
 print("whole frame counts", {n:Counter(x[0] for x in profiles[0])[n] for n in (7184,7200,7722,7218)})
