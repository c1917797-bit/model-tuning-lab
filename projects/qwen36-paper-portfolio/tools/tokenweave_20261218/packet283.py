"""Observed frame lengths and FIFO estimates. Run on yyp after audit283.py."""
import json
import sys
from pathlib import Path
from cross213 import read,rows,first_diff,check
from trace271 import estimate,possible


if __name__=="__main__":
    l,n,j1,j2=map(Path,sys.argv[1:])
    for k,i,w,t in [(32,14,j1,1731),(64,17,j2,2122)]:
        part=l/"tw200-fill.Sf0MITCl"/str(k)/f"part-{i:03d}";old=read(part/"A.score.json");b=read(w/"B1.json");a=read(w/"A1.json")
        roots=[n/old["owner"]/"native",l/a["owner"]/"native",l/b["owner"]/"candidate"]
        p=[rows(x) for x in roots];check(p[1]==p[2],"service difference")
        out=[]
        for f1,f in zip(p[0][0],p[1][0],strict=True):
            start=f["first"];ids=range(start,start+32)
            if t not in ids and not any(possible(s) for s in f["prefill"]): continue
            rec=dict(first=start,old=f1["prefill"],steps=f["prefill"],new_exact=sum(p[1][1][i]==p[2][1][i] for i in ids),vs_original=sum(p[0][1][i]==p[2][1][i] for i in ids))
            if t in ids:
                check(not f["gap"],"gap")
                lengths=list(map(len,read(roots[1]/("batch-%05d"%start)/"REQUEST.json")["prompt"]))
                rec.update(selected=t,fifo_estimate=estimate(lengths,f)[t-start],lengths=[len(h[1][t][0]) for h in p],old_first=first_diff(p[0][1][t][0],p[1][1][t][0]))
            out.append(rec)
        print(json.dumps(dict(profile=k,details=out),sort_keys=True))
