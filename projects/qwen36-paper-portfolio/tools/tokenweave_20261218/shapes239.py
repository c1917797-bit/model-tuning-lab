"""Count free MMLU disagreements where the three-piece path could not run."""
import json
from collections import Counter
from pathlib import Path
import sys
from witness231 import batches, signature
from intake220 import check, digest, read, STAGES, FINAL


def possible(steps):
    # Necessary only. Ignore the maximum query length, leaving a superset.
    return any(p and d and 7168 <= c + g <= 8064 and (c + g) % 2 == 0
               for p,c,d,g in steps)


def inspect(l, report):
    check(digest(report)==FINAL, "audit")
    profiles=read(report)["profiles"]
    out={}
    for k in ("32","64"):
        profile=profiles[k]
        check(profile["indices"]==list(STAGES), "stages")
        cases={}
        losses=[]
        for i,pin in zip(STAGES,profile["receipts"],strict=True):
            for a,b in zip(*batches(l,k,i,pin),strict=True):
                check(a[:2]==b[:2],"request")
                flags=[possible(t[2]) for t in (a,b)]
                key="B_possible" if flags[1] else "A_only_shape" if flags[0] else "neither_shape"
                c=cases.setdefault(key,Counter())
                c["packs"]+=1
                c["rows"]+=len(a[4])
                c["different_steps"]+=int(a[2]!=b[2])
                for x,y in zip(a[4],b[4],strict=True):
                    check(x["ordinal"]==y["ordinal"],"identity")
                    check(all(isinstance(t["ids"],str) and len(t["ids"])==64 for t in (x,y)), "id digest")
                    same=signature(x)==signature(y)
                    check(same==(x["ids"]==y["ids"]),"score or serialization")
                    if same:
                        continue
                    c["different"]+=1
                    if x["correct"] and not y["correct"]:
                        losses.append((x["ordinal"],key))
                        c["lost"]+=1
        check(sum(c["packs"] for c in cases.values())==439 and
              sum(c["rows"] for c in cases.values())==14042 and
              sum(c["different"] for c in cases.values())==14042-profile["exact"] and
              [r[0] for r in losses]==profile["frozen"]["lost"],"frozen totals")
        out[k]=dict(cases=cases,losses=losses)
    return dict(profiles=out,formal=False,lossless=False)


if __name__=="__main__":
    print(json.dumps(inspect(*map(Path,sys.argv[1:])),sort_keys=True))
