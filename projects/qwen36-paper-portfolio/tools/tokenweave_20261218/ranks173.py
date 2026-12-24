"""Audit model and plugin receipts independently from HTTP success."""
import json
import re


def check(ok,why):
    if not ok:
        raise ValueError(why)


def verify_steps(events,projections,layers,i,mode="verify"):
    check(mode in ("verify","measure"),"mode")
    for j,e in enumerate(events,1):
        hits=e["hits"]
        check(e["rank"]==i and e["event"]=="mixed" and e["step"]==j
              and e["calls"]==layers and not e["failed"] and e["checked"]==(len(hits) if mode=="verify" else 0)
              and len(hits)==len(set(hits)) and set(hits)<=set(layers)
              and all(type(n) is int and n>=0 for n in e["fallback"].values())
              and len(hits)+sum(e["fallback"].values())==len(layers),"mixed coverage")
    check(mode=="verify" or len(projections)<=1,"measure logs only the first projection")
    for j,e in enumerate(projections,1):
        check(e["step"]==j and e["calls"]==63 and 7168<=e["n"]<=8064
              and e["n"]%2==0 and e["k"]==((e["n"]+576)//1152)*384,"projection checks")
        if mode=="verify":
            check(e["checks"]==e["input_checks"]==189 and not e["failed"]
                  and not e["input_failed"],"projection verification")
        else:
            check(set(e)=={"step","n","k","calls"},"unexpected measurement fields")
    return [[{k:v for k,v in e.items() if k!="rank"} for e in events],projections]


def workers(root,k,hashes,mode="verify"):
    log="\n".join((root/("server."+x)).read_text(errors="replace") for x in ("stdout","stderr"))
    folder=root/"q38_weave"
    pids=[]
    steps=None
    layers=[j for j in range(64) if j%4!=3]
    limit=k*1024+512
    resident=root/"q38_resident38"
    check(k in (32,64) and resident.exists()==(k==64),"layout")
    def src(name):
        return hashes["q38_weave/"+name+".py"]
    for i in range(4):
        head,bound,*events=map(json.loads,(folder/"vtc22"/f"vtc22-{i}.jsonl").read_bytes().splitlines())
        pid=head["pid"]
        check(head["event"]=="init" and head["mode"]==mode and head["rank"]==head["logical"]==i
             and head["physical"]==i+2 and head["sha"]==src("vtc22")
             and re.search(r"Worker_TP%d pid=%d\b"%(i,pid),log) and
             f"q38_weave 0.2.0 max_model_len={limit} pid={pid} dir={folder}" in log
             and bound==dict(event="bound",rank=i,layers=layers),"worker")
        pids.append(pid)
        if k==64:
            m=json.loads((resident/f"rank-{i}.json").read_bytes())
            check(m["source"]==src("tw_live") and m["mode"]==mode and
                  m["rank"]==i and m["pid"]==pid and m["physical"]==i+2 and m["packer"]==src("pack38")
                  and m["tp"]==4 and m["versions"]==["0.30.0","0.30.0"] and m["dtype"]=="bfloat16"
                  and m["weights"]==m["exact_roundtrips"]==m["restored_storages_released"]==
                  m["source_storages_released"]==len(m["proof"])==173 and m["checked_aliases"],"weights")
        path=folder/f"rank-{i}.jsonl"
        projections=[]
        if path.exists():
            meta,*projections=map(json.loads,path.read_bytes().splitlines())
            check(meta["pid"]==pid and meta["rank"]==i and meta["physical"]==i+2 and meta["verify"] is (mode=="verify")
                  and meta["source"]==src("tw_live") and meta["reference"]==src("tw_stream")
                  and meta["capture"]==src("tw_capture") and meta["core"]==src("tw_lean")
                  and projections,"projection")
        result=verify_steps(events,projections,layers,i,mode)
        check(steps is None or steps==result,"cross-rank events")
        steps=result
    check(len(set(pids))==4,"rank coverage")
    return dict(pids=pids,mixed_events=len(events),direct_calls=4*sum(len(x["hits"]) for x in events),
                projection_rows=[x["n"] for x in projections],resident=692 if k==64 else 0,
                input_checks=4*sum(x.get("input_checks",0) for x in projections),
                output_checks=4*sum(x.get("checks",0) for x in projections),scored_case_attribution=False)
