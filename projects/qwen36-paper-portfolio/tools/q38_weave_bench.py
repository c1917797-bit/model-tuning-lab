"""Standalone loopback-only replication aid for q38_weave. Python 3.11+."""
import argparse
from contextlib import ExitStack
from urllib.request import Request
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from http.client import HTTPConnection
import json
import os
from pathlib import Path
from statistics import fmean, median
import threading
import time

PARAMS = dict(ignore_eos=True, max_tokens=512, min_tokens=512, model="qwen38-27b", n=1,
              return_token_ids=True, seed=0, stream=True, stream_options={"include_usage":True},
              temperature=0, top_p=1)
METRICS = ("output_tok_s","ttft_ms","tpot_ms","e2e_ms")
TRANSPORTS = ("threads","burst","split","bounded","overlap")


def check(ok, label):
    if not ok:
        raise ValueError(label)


def encode(data):
    return json.dumps(data,sort_keys=True,allow_nan=False,separators=(",",":")).encode()


def save(file, data):
    with file.open("xb") as f:
        f.write(encode(data)+b"\n")


def packet(prompt, length):
    check(length in (32768,65536) and isinstance(prompt,list) and len(prompt)==length
          and all(type(t) is int and t>=0 for t in prompt),"prompt length or token ID")
    return encode(dict(PARAMS,prompt=prompt))


def parse(wire):
    # The OpenAI completion endpoint sends one JSON object per SSE data line.
    rid,finish,usage,chunks = set(),[],[],[]
    done=False
    for line in wire.splitlines():
        if not line.strip() or line.startswith(b":"):
            continue
        check(not done and line.startswith(b"data:"),"invalid SSE or trailing data")
        payload=line[5:].strip()
        if payload==b"[DONE]":
            done=True
            continue
        e=json.loads(payload)
        check("error" not in e and isinstance(e.get("choices"),list),"server error")
        if e.get("id") is not None:
            rid.add(e["id"])
        if e.get("usage") is not None:
            usage.append(e["usage"])
        for c in e["choices"]:
            check(c["index"]==0 and not finish,"choice order")
            if c.get("token_ids"):
                chunks.append(c["token_ids"])
            if c.get("finish_reason"):
                finish.append(c["finish_reason"])
    check(done and finish==["length"] and len(rid)==len(usage)==1 and
          all(isinstance(s,str) and s for s in rid),"incomplete SSE")
    check(chunks and len(chunks[0])==1 and all(isinstance(x,list) and len(x) in (1,2) for x in chunks),
          "unexpected token packetization")
    ids=[t for chunk in chunks for t in chunk]
    check(len(ids)==512 and all(type(t) is int and t>=0 for t in ids),"incomplete output")
    return rid.pop(),ids,usage[0],chunks


def sample(wire, clocks, length, measured):
    rid,ids,usage,chunks=parse(wire)
    cached=(usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    check(usage["prompt_tokens"]==length and usage["completion_tokens"]==512 and
          (not measured or type(cached) is int and 0<=cached<=length),"usage")
    start,end=clocks["start"],clocks["end"]
    stamps=clocks["tokens"]
    check(len(stamps)==len(chunks) and all(type(x) is int for x in [start,end,*stamps]) and
          sorted(stamps)==stamps and start<stamps[0]<stamps[-1]<=end,"clock")
    return dict(response_id=rid,cached=cached,start=start,end=end,ttft=stamps[0]-start,
                tpot=(stamps[-1]-stamps[0])/511,output_sha256=sha256(encode(ids)).hexdigest())


def result(rows, release):
    check(len(rows)==34 and len({x["response_id"] for x in rows})==34,"distinct requests")
    check(rows[0]["end"]<=rows[1]["start"]<rows[1]["end"]<=release,"warmups")
    measured=rows[2:]
    check(0<release<=min(x["start"] for x in measured) and
          max(x["start"] for x in measured)<min(x["end"] for x in measured),"BS32 overlap")
    wall=max(x["end"] for x in measured)-release
    return dict(wall_ns=wall,output_tok_s=16384*1e9/wall,ttft_ms=fmean(x["ttft"] for x in measured)/1e6,
                tpot_ms=fmean(x["tpot"] for x in measured)/1e6,
                e2e_ms=fmean(x["end"]-x["start"] for x in measured)/1e6,
                apc_hit_tokens=sum(x["cached"] for x in measured))


def fetch(port,body,gate,folder,i,sender=None):
    managed=ExitStack()
    if sender is None:
        conn=HTTPConnection("127.0.0.1",port,timeout=1500)
        managed.callback(conn.close)
    else:
        sender.thread.key=i
        req=Request(f"http://127.0.0.1:{port}/v1/completions",data=body,method="POST")
    chunks=[]
    stamps=[]
    try:
        if gate:
            gate.wait(timeout=45)
        start=time.perf_counter_ns()
        if sender is None:
            conn.request("POST","/v1/completions",body,{"Content-Type":"application/json"})
            response=conn.getresponse()
        else:
            response=managed.enter_context(sender.open(req,timeout=1500))
        check(response.status==200 and response.headers.get_content_type()=="text/event-stream","HTTP status or MIME")
        while True:
            line=response.readline()
            if not line:
                break
            now=time.perf_counter_ns()
            chunks.append(line)
            if line.startswith(b"data:") and line[5:].strip()!=b"[DONE]":
                event=json.loads(line[5:])
                if any(c.get("token_ids") for c in event.get("choices",[])):
                    stamps.append(now)
            check(now-start<1500*10**9,"deadline")
        end=time.perf_counter_ns()
    finally:
        managed.close()
        with (folder/f"{i:02}.sse").open("xb") as out:
            out.writelines(chunks)
    return dict(start=start,end=end,tokens=stamps,sse_sha256=sha256(b"".join(chunks)).hexdigest())


def audit(folder):
    run=json.loads((folder/"run.json").read_bytes())
    check(run["arm"] in ("A","B") and run["round"] in (1,2,3) and run["length"] in (32768,65536)
          and len(run["requests"])==len(run["clocks"])==34 and run["params"]==PARAMS,"configuration")
    rows=[]
    for i,clocks in enumerate(run["clocks"]):
        wire=(folder/f"{i:02}.sse").read_bytes()
        check(sha256(wire).hexdigest()==clocks["sse_sha256"],"stream digest")
        rows.append(sample(wire,clocks,run["length"],i>=2))
    mode=run.get("transport","threads")
    check(mode in TRANSPORTS and (mode!="threads")==("dispatch" in run),"transport")
    metrics=result(rows,run["release"])
    if mode!="threads":
        if mode=="overlap":
            from tokenweave_20261218.overlap267 import verify
        elif mode=="split":
            from tokenweave_20261218.split234 import verify
        else:
            from tokenweave_20261218.burst230 import verify
            check(all("head" not in x for x in run["dispatch"]),"unexpected split timestamps")
        receipts=[dict(key=i,request_sha256=run["requests"][i],submit_ns=c["start"],done_ns=c["end"])
                  for i,c in enumerate(run["clocks"][2:],2)]
        span=verify(run["dispatch"],range(2,34),receipts,run["release"])
        metrics["last_write_ms"]=span/1e6
        if mode=="split":
            metrics["final_bytes_ms"]=(run["dispatch"][-1]["end"]-run["dispatch"][0]["begin"])/1e6
    return run,rows,metrics


def run(args):
    with args.inputs.open(encoding="utf-8") as f:
        bodies=[packet(json.loads(line),args.length) for line in f]
    check(len(bodies)==34 and 1<=args.port<=65535,"need 2 warmups + 32 requests and a local port")
    folder=args.out
    folder.mkdir(mode=0o700,parents=True,exist_ok=False)
    info=dict(length=args.length,arm=args.arm,round=args.round,params=PARAMS,
              requests=[sha256(b).hexdigest() for b in bodies])
    try:
        clocks=[]
        for i in range(2):
            stamp=fetch(args.port,bodies[i],None,folder,i)
            sample((folder/f"{i:02}.sse").read_bytes(),stamp,args.length,False)
            clocks.append(stamp)
        mode=getattr(args,"transport","threads")
        check(mode in TRANSPORTS,"transport")
        info["transport"]=mode
        sender=None
        if mode!="threads":
            if mode=="overlap":
                from tokenweave_20261218.overlap267 import Overlap as Burst
            elif mode=="split":
                from tokenweave_20261218.split234 import Split as Burst
            elif mode=="bounded":
                from tokenweave_20261218.bound235 import Bounded as Burst
            else:
                from tokenweave_20261218.burst230 import Burst
            sender=Burst(args.port,range(2,34),None,time.perf_counter_ns)

        def release():
            info["release"]=time.perf_counter_ns()

        gate=threading.Barrier(33,action=release)
        try:
            with ThreadPoolExecutor(max_workers=32) as pool:
                jobs=[pool.submit(fetch,args.port,bodies[i],gate,folder,i,sender) for i in range(2,34)]
                try:
                    gate.wait(timeout=45)
                    clocks.extend(job.result() for job in jobs)
                finally:
                    gate.abort()
            if sender is not None:
                info["dispatch"]=sender.report()
        finally:
            if sender is not None:
                sender.close()
        save(folder/"run.json",dict(info,clocks=clocks))
        metrics=audit(folder)[2]
        save(folder/"verified.json",metrics)
        return dict(metrics,formal=False)
    except BaseException as e:
        save(folder/"failed.json",dict(info,error=type(e).__name__))
        raise


def checked(path):
    check(not (path/"failed.json").exists(),"failed arm")
    run,rows,metrics=audit(path)
    check(json.loads((path/"verified.json").read_bytes())==metrics,"run changed")
    return run,rows,metrics


def check_pair(left,right,*,native=False):
    """Check independent A/A cold starts or one free A/B pair."""
    a,x,m=checked(left)
    b,y,n=checked(right)
    roles=(b["arm"]=="A" and a["round"]!=b["round"] if native else
           b["arm"]=="B" and a["round"]==b["round"])
    check(a["arm"]=="A" and roles
          and a["length"]==b["length"] and a["requests"]==b["requests"]
          and a.get("transport","threads")==b.get("transport","threads")
          and [p["cached"] for p in x]==[p["cached"] for p in y]
          and not {p["response_id"] for p in x}&{p["response_id"] for p in y},"pair identity")
    changes=[]
    for j,(p,q) in enumerate(zip(x,y,strict=True)):
        if p["output_sha256"]!=q["output_sha256"]:
            check(j>=2,"different warmups")
            ids=[parse((f/f"{j:02}.sse").read_bytes())[1] for f in (left,right)]
            first=next(i for i,(l,r) in enumerate(zip(*ids,strict=True),1) if l!=r)
            changes.append(dict(request=j-2,first_token=first))
    def order(rows):
        stamps=[p["start"]+p["ttft"] for p in rows[2:]]
        return sorted(range(32),key=stamps.__getitem__) if len(set(stamps))==32 else None
    same_order=order(x) is not None and order(x)==order(y)
    def widths(folder,j):
        return list(map(len,parse((folder/f"{j:02}.sse").read_bytes())[3]))
    changed_widths=[i-2 for i in range(2,34) if widths(left,i)!=widths(right,i)]
    details=dict(formal=False,transport=a.get("transport","threads"),length=a["length"],
                 free_exact_of_32=32-len(changes),different=changes,
                 same_http_rank=same_order,changed_widths=changed_widths)
    if native:
        return dict(details,rounds=[a["round"],b["round"]],
                    repeatable=not changes and same_order and not changed_widths,A1=m,A2=n)
    return dict(details,round=a["round"],A=m,B=n,
                delta={k:n[k]-m[k] for k in METRICS},
                improvement_pct={k:100*(n[k]/m[k]-1)*(1 if k=="output_tok_s" else -1) for k in METRICS})


def compare(runs):
    common=None
    seen=set()
    pairs={}
    for run,rows,metrics in runs:
        key=(run["round"],run["arm"])
        ident=(run["length"],run["requests"],[x["cached"] for x in rows],run.get("transport","threads"))
        if common is None:
            common=ident
        ids={x["response_id"] for x in rows}
        check(ident==common and key not in pairs and not ids&seen, "duplicate, input or cache mismatch")
        pairs[key]=(rows,metrics)
        seen.update(ids)
    check(len(pairs)==6,"three independent pairs")
    rounds=[]
    for i in (1,2,3):
        x,a=pairs[i,"A"]
        y,b=pairs[i,"B"]
        exact=sum(p["output_sha256"]==q["output_sha256"] for p,q in zip(x[2:],y[2:],strict=True))
        gains={k:100*(b[k]/a[k]-1)*(1 if k=="output_tok_s" else -1) for k in METRICS}
        rounds.append(dict(round=i,A=a,B=b,delta={k:b[k]-a[k] for k in METRICS},
                           improvement_pct=gains,free_exact_of_32=exact))
    return dict(length=common[0],pairs=rounds,formal=False,
                median_improvement_pct={k:median(r["improvement_pct"][k] for r in rounds) for k in METRICS})


if __name__=="__main__":
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    modes=p.add_subparsers(dest="action",required=True)
    job=modes.add_parser("run")
    job.add_argument("--arm",choices=["A","B"],required=True)
    job.add_argument("--round",type=int,choices=[1,2,3],required=True)
    job.add_argument("--port",type=int,required=True)
    job.add_argument("--length",type=int,choices=[32768,65536],required=True)
    job.add_argument("--inputs",type=Path,required=True)
    job.add_argument("--out",type=Path,required=True)
    job.add_argument("--transport",choices=TRANSPORTS,default="threads",
                     help="diagnostics: burst for ordered POSTs, split for two writes, "
                          "bounded for 8 KiB send buffers, overlap for parallel prefixes on Linux")
    modes.add_parser("compare").add_argument("folders",type=Path,nargs=6)
    modes.add_parser("check-pair").add_argument("folders",type=Path,nargs=2,metavar="DIR")
    modes.add_parser("check-native").add_argument("folders",type=Path,nargs=2,metavar="DIR")
    args=p.parse_args()
    if args.action=="run":
        report=run(args)
    elif args.action=="check-native":
        report=check_pair(*args.folders,native=True)
    elif args.action=="check-pair":
        report=check_pair(*args.folders)
    else:
        report=compare(map(checked,args.folders))
    print(json.dumps(report,indent=2,allow_nan=False))
