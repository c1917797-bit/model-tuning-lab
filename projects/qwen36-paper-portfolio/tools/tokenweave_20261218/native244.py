import json
import queue202 as q
from queue202 import check,digest,score,runner,read
from pathlib import Path
assert Path.cwd()==q.HERE
pin="8f10598920f0bf346cca573f34c2b9045620d8bc29028e54df3954c8d74b9a24"
q.guard(pin)
saved=q.HERE/"report64.json"
check(digest(saved)=="6010c1af44e6a98e7e42869cda0d5c3e43b3253bbbd03aa0a824f6883e3c5f6c","A archive")
t=score.context(q.D,64)
t.unified=True
p=q.PROOFS[64]
plan=runner.client.qualification(t,q.PLAN,q.Q/"proof64.json",p)
slot,=[s for s in plan["slots"] if s["key"]=="q64-r1-a"]
a,_=runner.inspect(t,plan,slot,q.owner(slot["key"]),p)
check(a==read(saved)["pairs"][0][0],"A replay")
print(json.dumps(a,sort_keys=True,allow_nan=False))
