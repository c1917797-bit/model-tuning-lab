"""Count measured engine iteration times, never replace client wall time."""
import json
from pathlib import Path
import re
import sys
import risk138
import run162
from q64_audit import check,read,closed

PAT=re.compile(risk138.PAT.pattern+r", iteration elapsed time: ([\d.]+) ms")


def summarize(job,k,r):
    result=[]
    for arm in "ab":
        key=f"q{k}-r{r}-{arm}"
        rec=read(job/(key+".json"))
        owner=job.parent/rec["owner"]
        closed(owner)
        root=owner/("native" if arm=="a" else "candidate")
        check(rec["profile"]==k and rec["round"]==r and rec["arm"]==arm.upper()
              and run162.tree(root)==rec["tree"] and owner.name.startswith("tw-"+key+"."),"binding")
        text=(root/"server.stdout").read_text(errors="replace")
        rows=PAT.findall(text)
        check(len(rows)==text.count("Iteration(") and [int(t[0]) for t in rows]==list(range(len(rows))),"iteration")
        steps=rows[-rec["steps"]:]
        check(len(steps)==rec["steps"] and sum(int(t[2]) for t in steps)==k*32768-rec["apc_hit_tokens"],"rows")
        times={name:[] for name in ("prefill","mixed","decode")}
        for i,p,c,d,g,ms in steps:
            times[("mixed" if int(d) else "prefill") if int(p) else "decode"].append(round(float(ms)*1000))
        check(len(times["mixed"])==rec["mixed_steps"],"mixture")
        decode=[(int(g),round(float(ms)*1000)) for _,p,c,d,g,ms in steps if int(p)==0]
        groups={}
        for g in sorted({s[0] for s in decode}):
            values=sorted(v for n,v in decode if n==g)
            groups[g]=[len(values),sum(values),values[len(values)//2],max(values)]
        result.append(dict(by_rows=groups,slowest=sorted(decode,key=lambda x:-x[1])[:6],
                           owner=owner.name,wall_ns=rec["metrics"]["wall_ns"],
                           steps={key:len(v) for key,v in times.items()},
                           duration_us={key:sum(v) for key,v in times.items()}))
    return result


if __name__=="__main__":
    print(json.dumps([summarize(Path(sys.argv[1]),int(sys.argv[2]),r)
                      for r in range(1,int(sys.argv[3])+1)],sort_keys=True))
