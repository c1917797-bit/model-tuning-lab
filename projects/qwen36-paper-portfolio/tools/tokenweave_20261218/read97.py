"""S97 read-only check. Reuse S79's Q32 sampler, cache and APC validators."""
from collections import Counter
import json
from math import fsum, isfinite
from pathlib import Path
import sys
import read79 as old
from read79 import need, file_sha, decode, pin

STAGE = "tw97-trace.NrxtMQtc"
OWNER = "tw97-shadow.F0xQenji"
LAUNCH = "46fede20298850622c3b55c62c4a66abf6b57534f95bfd6137a10d64504858d6"
LAYERS = list(range(3,64,4))
TAGS = [("AA",0,3),("AB",0,1),("BB",1,2),("DC",3,2)]


def markers(full=True):
    seq=[(-1,"M0")]
    for i in range(64):
        labels=("G0","C0","C1","G1") if i%4!=3 else ("F0","F1")
        seq.extend((i,s) for s in labels if full or s[0]!="G")
    return seq+[(-1,"M1")]


def spans(line):
    full=any(r[1].startswith("G") for r in line["spans"])
    seq=markers(full)
    parts={name:[] for name in ("core","pre","post","attn","rest")}
    if not full:
        del parts["pre"],parts["post"]
    names={"C0":"core","G0":"pre","C1":"post","F0":"attn"}
    if not full:
        names.pop("C1")
    need(len(line["spans"])==len(seq)-1,"incomplete layers")
    for row,a,b in zip(line["spans"],seq,seq[1:]):
        need(len(row)==6 and tuple(row[:4])==a+b and
             all(type(t) in (float,int) and isfinite(t) and t>=0 for t in row[4:]),
             "anchor order or duration")
        parts[names.get(a[1],"rest")].append(row[4:])
    out={}
    for i,key in enumerate(("device","host")):
        total=line["us" if not i else "host_us"]
        numbers={k:fsum(v[i] for v in x) for k,x in parts.items()}
        need(old.duration(total) and abs(fsum(numbers.values())-total)<max(5,total*.002),
             "elapsed sum")
        if full:
            numbers["gdn"]=fsum(numbers[k] for k in ("core","pre","post"))
        out[key]=dict(numbers,forward=total)
    return out


def checks(record, width):
    need("skipped" not in record and len(record["rows"])==5 and
         all(len(x)==width and all(pin(v) for v in x) for x in record["rows"]),
         "missing shadow rows")
    for tag,i,j in TAGS:
        left,right=(record["rows"][k] for k in (i,j))
        rows=[n for n in range(width) if left[n]!=right[n]]
        count,first=record[tag]["count"],record[tag]["first"]
        need(type(count) is int and len(rows)<=count<=len(rows)*1536 and
             ((not rows and first is None) or
              (bool(rows) and old.ints(first) and len(first)==3 and
               first[0]==rows[0] and 0<=first[1]<6 and 0<=first[2]<256)),
             "score or first offset")
    return record


def lines(file):
    data=file.read_bytes()
    need(data.endswith(b"\n"),"partial file")
    return [decode(x) for x in data.splitlines()]


def worker(root,audit,rank):
    head,*cache=lines(root/"q38_cache41"/f"rank-{rank}.jsonl")
    sampler,*frames=lines(root/"q38_observe"/f"sample-{rank}.jsonl")
    trace=root/f"split97-r{rank}.jsonl"
    pid=head["pid"]
    base=dict(rank=rank,logical=rank,physical=rank+2,length=32768,pid=pid,
              source=audit["source_pair"][1])
    need(head==dict(base,schema=41,candidate=True) and all(sampler[k]==v for k,v in base.items())
         and len(cache)==len(frames)>0 and file_sha(trace)==audit["timing97"][rank],
         "worker identity")
    if not rank:
        old.progress(frames)
    warm=list(dict.fromkeys(row[0] for fr in frames for row in fr["rows"]))[:2]
    ctxs=[]
    windows=[]
    trace=iter(lines(trace))
    for step,(rec,frame) in enumerate(zip(cache,frames),1):
        ctx=old.cache(rec,frame,step,rank)
        ctxs.append(ctx)
        if rank:
            need(frame["results"] is None,"worker role")
        widths=[x[2] for x in frame["rows"]]
        if ctx[1]!="NONE" or min(x[1] for x in frame["rows"])<32768 or 1 not in widths:
            continue
        ev=next(trace,None)
        test=len(widths)>1 and widths==[2]*(len(widths)-1)+[1]
        need(ev and [ev[k] for k in ("rank","pid","step","layout","widths","shadow")]==
             [rank,pid,step,ctx[0],widths,test] and
             [v["layer"] for v in ev["calls"]]==(LAYERS if test else []),
             "window identity or coverage")
        windows.append(dict(step=step,warm=all(row[0] in warm for row in frame["rows"]),shadow=test,clocks=spans(ev),width=sum(widths),
                            calls=[checks(x,sum(widths)) for x in ev["calls"]]))
    need(next(trace,None) is None and windows,"unexpected trace")
    return pid,ctxs,windows


def times(group):
    need(len(group)>0,"no timing group")
    result=dict(steps=len(group))
    for clock in ("device","host"):
        series=[[w["clocks"][clock] for w in step] for step in group]
        need(all(set(x)==set(series[0][0]) for s in series for x in s),"mixed coverage")
        by_rank=[{k:fsum(m[k] for m in r)/1e6 for k in r[0]} for r in zip(*series)]
        original=fsum(max(r["forward"] for r in s) for s in series)
        scenario={}
        for key in (("core","gdn") if "gdn" in by_rank[0] else ("core",)):
            after=fsum(max(r["forward"]-r[key] for r in s) for s in series)
            scenario[key]=dict(remaining_s=after/1e6,delta_s=(original-after)/1e6)
        result[clock]=dict(rank_s=by_rank,sum_of_step_max_s=original/1e6,delete=scenario)
    return result


def compare(batch):
    stats={k:dict(calls=0,scalars=0,changed_calls=0,changed_scalars=0,first=None)
           for k,_,_ in TAGS}
    hits=[]
    for group in batch:
        for rank,step in enumerate(group):
            for call in step["calls"]:
                for k,_,_ in TAGS:
                    c=stats[k]
                    c["calls"]+=1
                    c["scalars"]+=step["width"]*1536
                    if call[k]["count"]:
                        c["changed_calls"]+=1
                        c["changed_scalars"]+=call[k]["count"]
                        where=dict(step=step["step"],rank=rank,layer=call["layer"],
                                   first=call[k]["first"],count=call[k]["count"])
                        if c["first"] is None:
                            c["first"]=where
                        if len(hits)<16:
                            hits.append(dict(where,tag=k))
    return dict(stats=stats,examples=hits)


OLD = {
    "A":("tw69-fia.vaTsC2S9/Aobs.json","tw69-f1a.DwFzXn27",
         "5c54ff64717cbfa0db9e3bfcb5e187957f7fe10ab95dc33b912847257e05c88d"),
    "R":("tw72-check.KfPX3HKt/R.json","tw72-p32.IxvGtXJx",
         "3409d34aad057e5767097ec64cda66cc2c37979164ae7c51e99618026f71ad76")}


def historical(d,rank,role):
    f,owner,h=OLD[role]
    p=d/f
    need(file_sha(p)==h,"prior receipt")
    raw=decode(p.read_bytes())
    doc=raw.get("observations",raw)
    x=d.parent/owner/"Aobs"/"q38_tap69"/f"rank-{rank}.jsonl"
    need(file_sha(x)==doc["tap69"]["trace_sha256"][x.name],"tap identity")
    one,=lines(x)
    need(one["mode"]=="NONE" and one["replay"]==0 and one["rank"]==rank
         and one["candidate"] is False and [c["layer"] for c in one["calls"]]==[3,11],
         "prior frame")
    return one


def align(d,root):
    # This compares output digests at matched layout and Q only. No inference
    # that the historical KV values and actual kernel inputs were identical.
    hits={}
    for role in OLD:
        n=Counter()
        entries=[]
        for rank in range(4):
            one=historical(d,rank,role)
            matches=[x for x in lines(root/f"split97-r{rank}.jsonl")
                     if x["layout"]==one["layout"] and x["step"]==one["step"]
                     and x["widths"]==[2]*12+[1] and x["shadow"]]
            if not matches:
                n["missing_ranks"]+=1
                continue
            live,=matches
            for old_call in one["calls"]:
                layer=old_call["layer"]
                lookup,=[c for c in live["calls"] if c["layer"]==layer]
                for field,values in zip(("A0","B0","B1","A1","Q"),lookup["rows"]):
                    key="query" if field=="Q" else "score"
                    ref=[x for slot in old_call["slots"] for x in slot[key]]
                    need(len(ref)==len(values)==25,"prior row count")
                    diff=[i for i,(a,b) in enumerate(zip(ref,values)) if a!=b]
                    n[field]+=len(diff)
                    if diff:
                        entries.append([rank,layer,field,diff])
                n["rows"]+=25
        hits[role]=dict(different_rows=dict(n),indices=entries[:16])
    return hits


def read(d):
    stage=d/STAGE
    owner=d.parent/OWNER
    root=owner/"Bobs"
    need(file_sha(stage/"launch.sha256")==LAUNCH and (owner/"exit_code").read_bytes()==b"0\n",
         "original service")
    audit=decode((stage/"audit.json").read_bytes())
    need(audit["owner"]==OWNER and audit["formal"] is False and
         not audit["timing_authorized"] and not audit["numerical_gate_passed"] and
         file_sha(stage/"evidence")==audit["inventory"] and
         file_sha(root/"site/tw_observe.py")==audit["source_pair"][1],
         "audit identity")
    workers=[worker(root,audit,r) for r in range(4)]
    need(len({p for p,_,_ in workers})==4 and all(c==workers[0][1] for _,c,_ in workers),
         "four peers")
    sets=list(zip(*(w for _,_,w in workers),strict=True))
    shadow=[s for s in sets if s[0]["shadow"]]
    clocks=[s for s in sets if not s[0]["shadow"] and not s[0]["warm"]]
    warm=[s for s in sets if s[0]["warm"]]
    return dict(owner=OWNER,formal=False,numerical_gate_passed=False,throughput_claim=False,
                steps_per_rank=len(workers[0][1]),all_windows=len(sets),
                shadow_steps=[s[0]["step"] for s in shadow],
                warmup=times(warm),ordinary=times(clocks),with_shadow=times(shadow),
                coverage=compare(shadow),prior=align(d,root),focus=compare([s for s in shadow if s[0]["width"]==25]),
                warning="Only A0 entered live execution. A1 is another native call, B0 and B1 "
                        "are six-head splits with shared KV. Device events include host delays, "
                        "rank waits and active probes. Deletions are counterfactual sums only.")


if __name__=="__main__":
    print(json.dumps(read(Path(sys.argv[1])),sort_keys=True,allow_nan=False))
