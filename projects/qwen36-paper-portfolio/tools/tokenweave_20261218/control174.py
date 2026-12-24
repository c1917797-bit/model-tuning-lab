"""What C1 actually selected at the first split of a matched C32 pilot.
No voting, no grading changes, no exported request or answer bytes.
"""
from collections import Counter
import json
from pathlib import Path
import sys

from serial172 import relative
from drift172 import difference
from read170 import manifest,require,digest,JOB,KEY


def classify(a,b,c):
    return dict(pos=difference(a,b),same_as_c1=[a==c,b==c],choice=relative(c,a,b))


def cross(base,path):
    require(base.name==JOB and base.resolve(strict=True)==base,"job")
    sys.path.insert(0,str(base))
    import batch170 as batch
    batch.guard(KEY)
    from contextlib import ExitStack
    from unittest.mock import patch
    b=batch
    k=32
    b.r.check(b.CODE,k)
    import full151 as f
    t,data=b.series.selected(f.setup(),14)
    check_list,read=t.q.audit.check_list,t.q.audit.read
    proof=read(path)["proof"]
    require(proof["profile"]==k and proof["index"]==14 and proof["count"]==384,"profile")
    root=base/str(k)/"part-014"
    owners=[x["owner"] for x in proof["clock"]]
    require(manifest(root,owners)==proof["receipt"],"pair")
    scores=[read(root/(a+".score.json"))["scored"] for a in "AB"]
    folder=b.r.HOME[k]/"part-014"
    ref=read(folder/"A.score.json")
    owner=b.q.R/ref["owner"]
    check_list(owner,folder/(owner.name+".evidence"),full=True)
    with ExitStack() as stack:
        for obj,attr,value in ((b.series.s,"make",f.deploy.make),(b.series.s,"MEASURE",f.deploy.S26),
                               (b.series,"SMOKE",f.SMOKE),(b.series,"SCOPE","Q32-S151-frozen-full")):
            stack.enter_context(patch.object(obj,attr,value))
        plan,cases,_=b.series.reopen(t,"A",owner,data)
    require(plan["concurrency"]==1 and len(cases)==128 and plan["generation"]==
            read(root/"plan.json")["generation"],"generation")
    arms=[]
    for arm,name in zip("AB",owners,strict=True):
        parent=b.r.N/name
        check_list(parent,root/(name+".evidence"),full=True)
        rows=[]
        for packet,items,body in b.groups(data):
            d=parent/b.ROLES[arm]/packet
            require(read(d/"REQUEST.json")==body,"prompt")
            rows.extend(x[0] for x in b.parse(body,read(d/"RESPONSE.json")))
        arms.append(rows)
    changed=[]
    for j,((row,serial,_),a,z) in enumerate(zip(cases,*arms,strict=True)):
        if a==z:
            continue
        n=row["ordinal"]
        require(n==scores[0][j]["ordinal"]==scores[1][j]["ordinal"],"index")
        entry=dict(ordinal=n,**classify(a,z,serial))
        if n in proof["auxiliary"]["lost"]:
            entry.update(last=[v[j]["last"] for v in scores],finish=[v[j]["finish"] for v in scores],
                         missing=[v[j]["missing"] for v in scores],lengths=[len(a),len(z),len(serial)])
        changed.append(entry)
    require([v["ordinal"] for v in changed]==[i for i in proof["different_ids"] if i<1739],"differences")
    return dict(control=owner.name,control_n=len(cases),source=digest(path),
                first=Counter(v["choice"] for v in changed),changed=changed,formal=False)


if __name__=="__main__":
    print(json.dumps(cross(*map(Path,sys.argv[1:])),sort_keys=True,allow_nan=False))
