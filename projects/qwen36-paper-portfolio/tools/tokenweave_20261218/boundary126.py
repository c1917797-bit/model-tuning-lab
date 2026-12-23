"""Compare step 822 writes across nine existing rank-zero recipients on yyp.

Report fields together at the earliest differing layer. Physical page equality,
other-rank equality and equality of reads inside a kernel do not follow.
"""
from pathlib import Path
import json
import sys
from types import FunctionType

import read125 as r


ARMS = dict(r.ARMS, B126=("tw126-cycle.IgrlOrWq/Bobs",
          "tw126-cycle.xRa1gixe/evidence",
          "054aa89e6b5ef48eea5d5de0ffa188f0cd5de515393cd3aa7774de64eab2846e",
          "7e49d64767e79cec4ca851e28f19f272cfd36a0445d99aeb38ffca3abab18756",None))
acquire = FunctionType(r.load.__code__,dict(vars(r), ARMS=ARMS, STEPS={822}))
PAIRS = (("A60","B126"),("B123","B126"),("A69","B126"),("R72","B126"),
         ("A69","R72"),("A60","A69"),("A64","A69"))


def compare(rows):
    a=rows["A60"]
    r.need(tuple(rows)==tuple(ARMS) and a["cache"]["mode"]=="NONE"
           and [v[2] for v in a["frame"]["rows"]]==[2]*12+[1],"ragged batch")
    r.need(all(r.geometry(x["cache"])==r.geometry(a["cache"]) and x["prefix"]==a["prefix"]
               for x in rows.values()),"layout or event prefix")
    first={}
    views=[]
    for j,(i,k) in enumerate(r.FIELDS):
        groups={}
        values={}
        for name,x in rows.items():
            l,f,size,h=x["cache"]["states"][j]
            r.need((i,k)==(l,f) and size==a["cache"]["states"][j][2] and r.pin(h),"field binding")
            groups.setdefault(h,[]).append(name)
            values[name]=h
        for left,right in PAIRS:
            key=left+"_"+right
            if values[left]!=values[right]:
                hit=first.setdefault(key,dict(layer=i,fields=[]))
                if hit["layer"]==i:
                    hit["fields"].append(k)
        if i in (3,4,11,12,15,16):
            views.append(dict(layer=i,field=k,groups=list(groups.values())))
    return dict(rank=0,step=822,views=views,first={u+"_"+v:first.get(u+"_"+v) for u,v in PAIRS},
                scope="active target writes, one step, same rank and logical geometry",
                causal_attribution=False,kernel_inputs_verified=False,row_attribution=False,
                numerical_gate_passed=False,formal=False)


if __name__=="__main__":
    d=Path(sys.argv[1]).resolve(strict=True)
    print(json.dumps(compare({n:acquire(d,n)[822] for n in ARMS}),sort_keys=True,allow_nan=False))
