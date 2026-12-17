"""Estimate operation occupancy & exposed gaps in short, explicitly bounded traces."""
from collections import Counter
import csv
from decimal import Decimal
import gzip
import json
from pathlib import Path
import re
import sys


def require(cond, label):
    if not cond:
        raise ValueError(label)


def columns(record):
    return {re.sub("[^a-z0-9]", "", k.lower()): str(v).strip() for k,v in record.items() if k}


def duration(rows):
    end = None
    busy = 0
    gaps = []
    for left,right in sorted(rows):
        if end is None:
            end=left
        if left>end:
            gaps.append(left-end)
        busy+=max(0,right-max(end,left))
        end=max(end,right)
    return busy,gaps


def inspect(path, steps):
    files={}
    for name in ("kernel_details.csv","op_statistic.csv","api_statistic.csv"):
        f=path/name
        require(f.exists() and f.stat().st_size>0, str(f))
        with f.open(encoding="utf-8-sig", newline="") as stream:
            files[name]=sum(1 for _ in csv.reader(stream))-1
            require(files[name]>0, "empty "+name)
    traces=[p for p in (path/"trace_view.json",path/"trace_view.json.gz") if p.is_file()]
    require(len(traces)==1, "trace not present")
    trace=traces[0]
    with (gzip.open if trace.suffix==".gz" else open)(trace,"rt",encoding="utf-8") as f:
        timeline=json.load(f)
    if isinstance(timeline,dict):
        timeline=timeline["traceEvents"]
    require(isinstance(timeline,list) and len(timeline)>0, "timeline empty")
    trace_events=len(timeline)
    del timeline
    time_by_type=Counter()
    calls=Counter()
    streams=Counter()
    intervals=[]
    compute=[]
    with (path/"kernel_details.csv").open(encoding="utf-8-sig",newline="") as src:
        for record in csv.DictReader(src):
            r=columns(record)
            start=int(Decimal(r["starttimeus"])*1000)
            span=int(Decimal(r["durationus"])*1000)
            require(span>=0, "negative duration")
            op=(r.get("type") or r.get("optype") or r.get("name") or r.get("kernelname") or "unknown")
            time_by_type[op]+=span
            calls[op]+=1
            streams[r.get("streamid","unknown")]+=1
            intervals.append((start,start+span))
            if not any(w in op.lower() for w in ("hccl","notify","eventwait","allreduce","allgather","wait")):
                compute.append((start,start+span))
    busy,gaps=duration(intervals)
    width=max(t[1] for t in intervals)-min(t[0] for t in intervals)
    require(width==busy+sum(gaps) and width>0, "timeline accounting")
    divisor=steps*1e6
    return dict(records=files, trace_events=trace_events, stream_count=len(streams), steps=steps,
                window_per_step_ms=round(width/divisor,3), recorded_union_ms=round(busy/divisor,3),
                gaps_ms=round(sum(gaps)/divisor,3),
                largest_gap_ms=round(max(gaps,default=0)/1e6,3),
                gap_over_50us_ms=round(sum(g for g in gaps if g>=50000)/divisor,3),
                noncomm_union_ms=round(duration(compute)[0]/divisor,3),
                top_ms_per_step=[[k,calls[k],round(t/divisor,3)] for k,t in time_by_type.most_common(14)])


def analyze(root):
    results={}
    for name,n in (("mixed",2),("decode",3)):
        found=sorted((root/name).rglob("ASCEND_PROFILER_OUTPUT"))
        require(len(found)==4, "require all four ranks for "+name)
        ranks={}
        for d in found:
            match=re.search(r"bound-rank([0-3])",d.as_posix())
            require(match and match[1] not in ranks, "profile rank identity")
            rank=match[1]
            rows=list(map(json.loads,(root/f"window-{rank}.jsonl").read_text().splitlines()))
            active=[r for r in rows if r["window"]==name]
            require(len(active)==n+1 and active[-1]["event"]=="closed" and
                    all(r["rank"]==int(rank) and r["event"]=="record" and r["phase"]==name
                        for r in active[:-1]), "incomplete window")
            report=inspect(d,n)
            report["geometry"]=[[r["batch"],r["rows"],r["spec"]] for r in active[:-1]]
            ranks[rank]=report
        require(all(r["geometry"]==ranks["0"]["geometry"] for r in ranks.values()), "different geometry")
        results[name]=ranks
    return results


def test():
    assert duration([(3,7),(4,6),(8,9),(9,14),(12,19)])==(15,[1])
    assert duration([(1,4),(1,4),(1,4)])==(3,[])
    assert columns({"Start Time(us)":" 12.5\t"})=={"starttimeus":"12.5"}
    print("PASS union, overlap, concurrent duplicates, time columns")


if __name__=="__main__":
    if sys.argv[1:]==["--self-test"]:
        test()
    else:
        print(json.dumps(analyze(Path(sys.argv[1])),indent=2))
