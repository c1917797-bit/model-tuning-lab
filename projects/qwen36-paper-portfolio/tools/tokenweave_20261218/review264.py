"""Read the protected QA outputs and rejoin per-packet shape, IDs and frozen grades."""
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sys
from unittest.mock import patch

PIN="b01ea31ddaa10d72477fe8bbe876417a7531cbeba5d3e35349b4e9b914884af9"


def compare(rows,candidate,frames,actual):
    if (len(rows)!=384 or len(candidate)!=384 or len(frames)!=12 or len(actual)!=12 or
            len({r["ordinal"] for r in rows})!=384):
        raise ValueError("coverage")
    coverage={key:dict(packets=0,questions=0,changed=0) for key in ("same","different")}
    cases=[]
    exact=0
    alternative_losses=[]
    for j,(f,g) in enumerate(zip(frames,actual,strict=True)):
        if (f["request"],f["first"])!=(g["request"],g["first"]):
            raise ValueError("prompt binding")
        same=(f["prefill"],f["gap"])==(g["prefill"],g["gap"])
        bucket=coverage["same" if same else "different"]
        bucket["packets"]+=1
        for offset in range(32):
            a,c=rows[32*j+offset],candidate[32*j+offset]
            idx=f["first"]+offset
            if idx!=a["ordinal"] or idx!=c["ordinal"]:
                raise ValueError("order")
            bucket["questions"]+=1
            if a==c:
                exact+=1
                continue
            if a["ids"]==c["ids"]:
                raise ValueError("same tokens inconsistent metadata")
            bucket["changed"]+=1
            if a["last"] and not c["last"]:
                alternative_losses.append(idx)
            if bool(a["correct"])!=bool(c["correct"]):
                cases.append(dict(ordinal=idx,before=a["correct"],after=c["correct"],
                    missing=c["missing"],finish=c["finish"],lengths=[a["length"],c["length"]],
                    same_prefill=same,shapes=[f["prefill"],g["prefill"]],gap=[f["gap"],g["gap"]]))
    return dict(coverage=coverage,exact=exact,grades=cases,alternate_losses=alternative_losses)


def read_job(job,i):
    sys.path.insert(0,str(job))
    import trial264 as r
    r.need(r.HERE==job.resolve(strict=True) and i in r.STAGES,"scope")
    result={}
    original=r.report
    def verify(t,data,k,idx,key,part):
        out=job/f"result{idx}.json"
        stream=StringIO()
        with redirect_stdout(stream):
            original(t,data,k,idx,key,part)
        r.need(stream.getvalue().encode()==out.read_bytes(),"receipt changed")
        rec=r.q.read(out)
        owner=r.r.N/rec["owner"]
        score=r.s.audit173.audit(t,data,k,owner,key)
        actual=r.geometry(owner/"candidate")
        for arm,folder,v in zip(("A","B"),("native","candidate"),rec["versus_AB"],strict=True):
            ref=r.q.read(part/(arm+".score.json"))
            source=(r.host.OLD if idx==17 and arm=="A" else r.r.N)/ref["owner"]/folder
            frames=r.geometry(source)
            comp=compare(ref["scored"],score["scored"],frames,actual)
            r.need(comp["exact"]==v["exact"] and [x["ordinal"] for x in comp["grades"] if x["before"]]
                   ==v["frozen_lost"] and [x["ordinal"] for x in comp["grades"] if x["after"]]
                   ==v["frozen_gain"] and comp["alternate_losses"]==v["last_lost"],"side check")
            result[arm]=dict(comp,owner=source.parent.name)
        result.update(index=idx,launch=key,owner=owner.name,wheel=rec["wheel"],correct=rec["correct"],
                      audit=sha256(out.read_bytes()).hexdigest(),lost_restored=rec["targets_exact"],
                      formal=False,lossless=False,full_complete=False)
    with patch.object(r,"report",verify):
        r.main("audit",PIN,i)
    return result


if __name__=="__main__":
    print(json.dumps(read_job(Path(sys.argv[1]),int(sys.argv[2])),sort_keys=True,allow_nan=False))
