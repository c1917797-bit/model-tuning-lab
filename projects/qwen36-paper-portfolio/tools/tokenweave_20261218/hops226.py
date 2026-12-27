"""Bind two monotonic clock traces to the actual EngineCore queue polls."""
from hashlib import sha256
import json
from pathlib import Path
from probe226 import LIMIT,ROW


def check(ok,label):
    if not ok:
        raise ValueError(label)


def decode(buf):
    check(len(buf)==ROW.size*LIMIT,"length")
    events=[]
    for row in ROW.iter_unpack(buf):
        if not row[1]:
            break
        tag,pid,tid,start,edge,end,cpu,last=row
        check(tid>0 and 0<start<=edge<=end and 0<cpu<=last,"clock")
        if events:
            prev=events[-1]
            check(prev[1:3]==row[1:3] and prev[5]<=start and prev[7]<=cpu,"writer")
        events.append(row)
    check(events and not any(buf[len(events)*ROW.size:]) and
          len({e[0] for e in events})==len(events),"occupied prefix")
    return events


def summarize(api,core,trace,sizes):
    events=[(x["step"],p) for x in trace for p,_ in x["arrivals"]]
    end={x["step"]:x["end"] for x in trace}
    count=sum(sizes)
    check(len(end)==len(trace) and len(api)==len(core)==count+1 and
          len(events) in (count,count+1),"coverage")
    check(api[0][1]!=core[0][1] and {x["pid"] for x in trace}=={core[0][1]},"process")
    for a,c in zip(api,core,strict=True):
        check(a[0]==c[0] and a[4]<=c[3],"wire order")
    for i,(_,put) in enumerate(events):
        check(core[i][5]<=put and (i+1==len(core) or put<=core[i+1][3]),"queue order")
    waves=[]
    offset=0
    for n in sizes:
        ia=api[offset:offset+n]
        ic=core[offset:offset+n]
        ie=events[offset:offset+n]
        offset+=n
        cut=end[ie[0][0]+1]
        submit=[x[4] for x in ia]
        decoded=[x[3] for x in ic]
        puts=[x[1] for x in ie]
        to_send=sum(t<=cut for t in submit)
        at_core=sum(t<=cut for t in decoded)
        ready=sum(t<=cut for t in puts)
        taken=sum(s<=ie[0][0]+1 for s,_ in ie)
        check(1<=taken<=ready<=at_core<=to_send<=n,"frontier")
        waves.append(dict(size=n,taken=taken,ready=ready,submitted=to_send,decoded=at_core,
            api_remaining=n-to_send,in_transit=to_send-at_core,after_decode=at_core-ready,
            edge_overlap=ready-taken,submit_span=submit[-1]-submit[0],decode_span=decoded[-1]-decoded[0],
            enqueue_span=puts[-1]-puts[0],max_send_to_decode=max(y-x for x,y in zip(submit,decoded)),
            max_decode_to_queue=max(y-x for x,y in zip(decoded,puts)),
            submit_thread_cpu=ia[-1][7]-ia[0][6],decode_thread_cpu=ic[-1][7]-ic[0][6],
            last_endpoint_ns=[x-cut for x in (submit[-1],decoded[-1],puts[-1])]))
    return waves


def inspect(root,summary):
    files=[root/p for p in ("submit.bin","decoded.bin","arrival.jsonl")]
    check(all(f.is_file() and not f.is_symlink() for f in files),"files")
    raw=[f.read_bytes() for f in files]
    trace=list(map(json.loads,raw[-1].splitlines()))
    packets=summary["packets"]
    waves=summarize(decode(raw[0]),decode(raw[1]),trace,[p["size"] for p in packets])
    for w,p in zip(waves,packets,strict=True):
        check(w["taken"]==p["cumulative_second"] and w["ready"]==p["visible_by_return"]
              and w["enqueue_span"]==p["enqueue_span_ns"]
              and w["last_endpoint_ns"][-1]==p["last_put_minus_return_ns"],"poll match")
        w["first"]=p["first"]
    return dict(waves=waves,hashes={f.name:sha256(x).hexdigest() for f,x in zip(files,raw)})
