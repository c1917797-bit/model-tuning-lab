"""Independently join the API, receipt, actual FIFO and dispatch by per-ADD instance."""
from collections import Counter
import json
from hashlib import sha256
from pathlib import Path
import struct
import subprocess as sp
import sys

ROW = struct.Struct("<16sII6Q")
WIDTHS = (32,32,26,1)
PIN = "b1b59a6b65a6cc65e15c7e607c94cf34ae5ef2007224a6339320da35de71186e"
PROBE = "81e61bb0e9690f807605ad5c10509b61284142edc5d3b1ffe4a605e73d769912"


def need(ok,why):
    if not ok:
        raise ValueError(why)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    data = path.read_bytes()
    need(len(data)==1024*ROW.size, "file size")
    seq = []
    for t,pid,tid,*values in ROW.iter_unpack(data):
        if not pid:
            need(not any(data[len(seq)*ROW.size:]), "hole or dirty tail")
            break
        need(t!=bytes(16) and tid>0, "identity")
        seq.append((t,pid,tid,*values))
    need(seq and len({r[0] for r in seq})==len(seq) and len({r[1:3] for r in seq})==1,
         "unexpected duplicate or thread")
    return seq


def ms(dt):
    return round(dt*1e-6,4)


def summarize(api,recv,pop,step,prefill):
    order = [x[0] for x in recv]
    need(len(order)==sum(WIDTHS) and len(set(order))==len(order) and
         order==[x[0] for x in pop]==[x[0] for x in sorted(api,key=lambda x:x[4])],
         "ADD path reordered")
    need({x[1] for x in recv+step+pop}=={pop[0][1]} and
         step[0][2]==pop[0][2]!=recv[0][2] and api[0][1]!=pop[0][1], "thread binding")
    tx = {x[0]:x[3:] for x in api}
    fifo = {x[0]:x[3:] for x in pop}
    rx = {x[0]:x[3:] for x in recv}
    for key in order:
        enter,send,returned,done,finish,pad = tx[key]
        start,end,decode,prepared,put,route = rx[key]
        need(0<enter<=send<=returned<=finish and done in (0,1,2) and pad==0, "send")
        need(0<start<=end<=decode<=prepared<=put<=fifo[key][0] and send<=decode
             and route in (0,1,2), "receive")
    groups={}
    for key in order:
        groups.setdefault(fifo[key][1],[]).append(key)
    need(list(groups)==sorted(groups)==[x[3] for x in step],"groups")
    steps={x[3]:x[4:] for x in step}
    for t,_,_,s,enter,leave,start,finish,n in step:
        members=groups[s]
        need(t==members[0] and n==len(members) and
             enter<=fifo[t][0]<=fifo[members[-1]][0]<=leave<=start<=finish,
             "drain or execute")
    result=[]
    cursor=0
    for width,widths in zip(WIDTHS,[*prefill,[1]],strict=True):
        keys=order[cursor:cursor+width]
        cursor+=width
        need(sum(widths)==width,"scheduler coverage")
        phases=list(dict.fromkeys(fifo[x][1] for x in keys))
        need([x for s in phases for x in groups[s]]==keys,"cross packet")
        head=phases[0]
        phase=steps[head]
        pending=keys[len(groups[head]):]
        mark=phase[3]
        submit=[tx[x] for x in pending]
        routes=[rx[x][-1] for x in pending]
        report=dict(count=width,drained=[len(groups[s]) for s in phases],scheduled=widths,
             completed_on_return=dict(Counter(x[3] for x in submit)),
             route_histogram=dict(Counter(routes)),again=[j for j,v in enumerate(routes,1) if v==2],
             hit=[j for j,v in enumerate(routes,1) if v==1],
             first_step_ms=ms(mark-phase[2]),
             awake_at_step_exit=dict(
                 transmit_returned=sum(x[2]<=mark for x in submit),
                 await_returned=sum(x[4]<=mark for x in submit),
                 decoded=sum(rx[x][2]<=mark for x in pending),
                 enqueued=sum(rx[x][4]<=mark for x in pending)))
        if pending:
            second=steps[phases[1]]
            need(phase[3]<=second[0],"step overlap")
            report.update(before_second=sum(rx[x][4]<=second[0] for x in pending),
                          last_queue_margin_ms=ms(second[0]-max(rx[x][4] for x in pending)),
                          last_api_margin_ms=ms(second[0]-max(tx[x][4] for x in pending)),
                          max_poll_ms=ms(max(rx[x][1]-rx[x][0] for x in pending)),
                          max_await_ms=ms(max(tx[x][4]-tx[x][2] for x in pending)))
        result.append(report)
    return dict(observed_instances=len(order),packets=result,formal=False,lossless=False)


def audit(job):
    need(digest(job/"launch.sha256")==PIN and digest(job/"only/q333_probe.py")==PROBE,"launch")
    sp.run(["sha256sum","--quiet","-c","launch.sha256"],cwd=job,check=True)
    ref=read(job/"result122.json")
    need(digest(job/"result122.json")==read(job/"terminal.json")["audit"]
         and ref["launch"]==PIN and ref["count"]==90 and ref["diagnostic_only"],"terminal")
    owner=job.parent/ref["owner"]
    root=owner/"candidate"
    need(read(owner/"exit_code")==0 and digest(owner/"candidate.sha256")==ref["manifest"],"owner")
    sp.run(["sha256sum","--quiet","-c","candidate.sha256"],cwd=owner,check=True)
    plan=read(root/"ENTRY_PLAN.json")
    need(plan["diagnostic_only"] and plan["observer"]==PROBE and plan["wheel"]==ref["wheel"]
         and plan["plugin_env"]["Q333_TRACE"]==str(root),"trace path")
    seq=[]
    for name in ("api","recv","pop","step"):
        path=root/("q333_"+name+".bin")
        need(digest(path)==ref["trace"][path.name],"trace digest")
        seq.append(rows(path))
    need([seq[1][0][1]]==ref["proof"]["core"] and seq[0][0][1]==read(root/"pid.json")["pid"],
         "service pid")
    report=summarize(*seq,ref["prefill"])
    report.update(owner=owner.name,reference=ref["reference"],score=ref["correct"],
                  original=ref["versus_AB"][0],launch=PIN,trace=ref["trace"])
    return report


if __name__=="__main__":
    print(json.dumps(audit(Path(sys.argv[1])),sort_keys=True))
