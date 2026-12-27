"""Aggregate only S211/S212 free diagnostics, independently of release scores."""
import json
from pathlib import Path
import sys
from q64_audit import check,digest,read

CROSS="ad9afedf38ad6359a2b379bef99e98ad013c12e651552d2891b8f3f080622c97"
FIRST="3bc5125c69af3bce6a4da85c8cb49b8929302c5189c915342014e9c3d945978c"
ORDER=((32,122),(32,14),(32,71),(32,116),(64,116))


def summarize(rows):
    check(len(rows)==7 and len({(t["k"],t["i"]) for t in rows})==7 and
          {(t["k"],t["i"]) for t in rows}==set(ORDER)|{(32,17),(64,17)},"profile coverage")
    out={}
    for k in (32,64):
        group=[t for t in rows if t["k"]==k]
        totals={key:sum(t[key] for t in group) for key in ("count","old","recovered","introduced","unresolved","different")}
        for t in group:
            check(t["count"]==(90 if t["i"]==122 else 384) and
                  t["old"]==t["recovered"]+t["unresolved"] and
                  t["different"]==t["introduced"]+t["unresolved"] and
                  t["old"]+t["introduced"]<=t["count"] and
                  all(type(t[key]) is int and t[key]>=0 for key in totals) and
                  len(set(t["lost"]))==len(t["lost"])<=t["different"],"migration")
        totals["lost"]=sorted(j for t in group for j in t["lost"])
        totals["exact"]=totals["count"]-totals["different"]
        out[k]=totals
    return dict(profiles=out,formal=False,lossless=False)


def inspect(l):
    cross=l/"tw215-check.GyBahmu2/cross.json"
    first=l/"tw212-analysis.uBZQ9a7P/report.json"
    check(digest(cross)==CROSS and digest(first)==FIRST,"frozen checks")
    rows=[]
    for k,item in read(first)["deployments"].items():
        path=l/"tw211-burst.2ZaRLL1N"/f"audit{k}.json"
        check(digest(path)==item["digest"],"first")
        record=read(path)
        a,b=record["versus_AB"]
        check(item["exact"]==a["exact"]==384 and not a["different"] and not a["frozen_lost"] and
              len(b["different"])==item["removed"] and b["exact"]+item["removed"]==384 and
              item["unresolved"]==item["new"]==0,"first outputs")
        rows.append(dict(k=int(k),i=17,count=384,old=item["removed"],recovered=item["removed"],
                         introduced=0,unresolved=0,different=0,lost=[]))
    for (k,i),x in zip(ORDER,read(cross)["rows"],strict=True):
        path=l/"tw212-burst.DpDhqtQl"/f"audit{k}-{i}.json"
        check((x["profile"],x["index"])==(k,i) and digest(path)==x["receipt"],"trial")
        record=read(path)
        a=record["versus_AB"][0]
        gone,new,left=[set(x[key]) for key in ("recovered","introduced","unresolved")]
        check(not gone&new and not gone&left and not new&left and new|left==set(a["different"])
              and a["exact"]==x["exact"][f"{k}A"] and set(a["frozen_lost"])<=new|left,"sets")
        rows.append(dict(k=k,i=i,count=x["count"],old=len(gone|left),recovered=len(gone),
                         introduced=len(new),unresolved=len(left),different=x["count"]-a["exact"],
                         lost=a["frozen_lost"]))
    return summarize(rows)


if __name__=="__main__":
    print(json.dumps(inspect(Path(sys.argv[1])),sort_keys=True))
