"""Cross-check first divergent positions against earlier C1 native results.

Use only the original yyp response ledgers. Never serve or rescore requests.
"""
from pathlib import Path
import json
import sys
from drift172 import require, difference, manifest, digest
from read170 import KEY, JOB


def relative(serial, left, right):
    pos = difference(left, right)
    if pos is None:
        return "agreed"
    if pos > min(len(serial),len(left),len(right)):
        return "ended"
    if serial[:pos-1] != left[:pos-1]:
        return "different_prefix"
    if serial[pos-1] == left[pos-1]:
        return "native"
    if serial[pos-1] == right[pos-1]:
        return "candidate"
    return "neither"


def read(base,path):
    require(base.resolve(strict=True)==base and base.name==JOB,"job")
    sys.path.insert(0,str(base))
    import batch170 as b
    b.guard(KEY)
    k=64
    b.r.check(b.CODE,k)
    i=13
    proof=json.loads(path.read_bytes())["proof"]
    require(proof["profile"]==k and proof["index"]==i,"profile")
    folder=base/str(k)/"part-013"
    owners=[x["owner"] for x in proof["clock"]]
    require(manifest(folder,owners)==proof["receipt"],"receipt")
    series=b.series
    t,data=series.selected(series.catalog_for(b.q.D),i)
    old=b.r.HOME[k]/"part-013"
    owner=b.q.R/b.q.read(old/"A.score.json")["owner"]
    t.q.audit.check_list(owner,old/(owner.name+".evidence"),full=True)
    plan,answers,checks=series.reopen(t,"A",owner,data)
    require(plan["concurrency"]==1 and len(answers)==128,"native control")
    trial=[]
    for arm,name in zip("AB",owners,strict=True):
        here=b.r.N/name
        t.q.audit.check_list(here,folder/(name+".evidence"),full=True)
        root=here/b.ROLES[arm]
        rows=[]
        for packet,items,body in b.groups(data):
            require(b.q.read(root/packet/"REQUEST.json")==body,"prompt")
            rows.extend(x[0] for x in b.parse(body,b.q.read(root/packet/"RESPONSE.json")))
        trial.append(rows)
    diffs=[]
    exact=[0,0]
    for (row,seq,_),x,y in zip(answers,*trial,strict=True):
        exact[0]+=int(seq==x)
        exact[1]+=int(seq==y)
        if x!=y:
            diffs.append(dict(ordinal=row["ordinal"],position=difference(x,y),
                              c1=relative(seq,x,y)))
    require([w["ordinal"] for w in diffs]==proof["different_ids"],"changed cases")
    return dict(control=owner.name,n=len(answers),exact_against_c1=exact,diffs=diffs,
                evidence=digest(old/(owner.name+".evidence")),formal=False)


if __name__=="__main__":
    print(json.dumps(read(*map(Path,sys.argv[1:])),sort_keys=True,allow_nan=False))
