"""Independently verify one fresh burst series and its client-side submission times."""
import json
from pathlib import Path
import math
import subprocess as sp
import sys
import tempfile

from recheck226 import bench,read,digest,check
from burst230 import verify

JOB="tw202-pairs.ingress230.oK3c2ldf"
PIN="212cb7970fde5acc207c5cd1defc5ddaad9803a8630bf12d6967c5a76103211d"


def read_arm(e,k,arm,tmp,*,folder=JOB,pin=PIN,mode="burst"):
    job=e/folder
    if mode=="split":
        from split234 import verify as check_writes
        label=f"split234-{k}-{arm}-rsti4pxv"
        control="control234.py"
    elif mode=="bounded":
        check_writes=verify
        label=f"bound235-{k}-{arm}-mtmlt88t"
        control="control235.py"
    else:
        check(mode=="burst","mode")
        check_writes=verify
        label=f"ingress230-{k}-{arm}-ok3c2ldf"
        control="control230.py"
    p=job/(label+".json")
    raw=sp.check_output(["python3.11","-B",control,"audit",pin,str(k),label],
                        cwd=job,timeout=420)
    check(read(p)==json.loads(raw),"on-host audit")
    x=read(p)
    root=e/x["owner"]/("native" if arm.startswith("a") else "candidate")
    check(x["arm"]==arm and x["profile"]==k and x["launch"]==pin and not x["formal"]
          and x["owner"].startswith("tw-"+label+".") and x["direct"]>=int(arm=="b1"),"arm")
    client=root/"client"
    result=read(client/"CLIENT_RESULT.json")
    out=tmp/arm
    out.mkdir(mode=0o700)
    rows=[]
    requests=[]
    trace=read(root/"dispatch.json")
    clocks=[]
    wire=[]
    for i,item in enumerate(result["warmups"]+result["measured"]):
        name=item["key"]
        check(name==(f"warmup-{i:02}" if i<2 else f"request-{i-2:02}"),"key")
        path=client/name
        receipt=read(path/"receipt.json")
        check(digest(path/"request.json")==receipt["request_sha256"] and
              digest(path/"response.sse")==receipt["sse_sha256"],"bindings")
        body=read(path/"request.json")
        check(body==json.loads(bench.packet(body["prompt"],k*1024)),"params")
        requests.append(receipt["request_sha256"])
        data=(path/"response.sse").read_bytes()
        (out/f"{i:02}.sse").write_bytes(data)
        clock=dict(start=receipt["submit_ns"],end=receipt["done_ns"],sse_sha256=receipt["sse_sha256"],
                   tokens=[z["received_ns"] for z in receipt["events"] if z["token_ids"]])
        row=bench.sample(data,clock,k*1024,i>=2)
        check(row["response_id"]==receipt["response_id"] and
              row["output_sha256"]==bench.sha256(bench.encode(receipt["output_token_ids"])).hexdigest(),"IDs")
        rows.append(row)
        clocks.append(clock)
        wire.append(receipt)
    span=check_writes(trace,[q["key"] for q in wire[2:]],wire[2:],result["release_ns"])
    check(span==x["release_to_last_write_ns"] and len(wire)==34,"writes")
    bench.save(out/"run.json",dict(length=k*1024,params=bench.PARAMS,transport=mode,
               round=int(arm[1]),arm=arm[0].upper(),requests=requests,clocks=clocks,
               dispatch=[dict(r,key=i) for i,r in enumerate(trace,2)],release=result["release_ns"]))
    m=bench.audit(out)[2]
    check(m["apc_hit_tokens"]==x["apc"] and all(math.isclose(m[y],x["metrics"][y],rel_tol=1e-12)
          for y in ("wall_ns",*bench.METRICS)),"metrics")
    bench.save(out/"verified.json",m)
    return dict(owner=x["owner"],audit=digest(p),direct=x["direct"],steps=x["steps"],
                order=x["order"],metrics=m),rows,requests


def inspect(e,k,arms):
    job=e/JOB
    check(digest(job/"launch.sha256")==PIN and read(job/"identity.json")==read(e/"tw230-claim.json")
          and arms in (2,3) and k in (32,64),"series")
    with tempfile.TemporaryDirectory(dir=e,prefix="tw230-local-review.") as d:
        path=Path(d)
        runs=[read_arm(e,k,arm,path) for arm in ("a1","a2","b1")[:arms]]
        check(len({x["response_id"] for _,rows,_ in runs for x in rows})==34*arms
              and all(t[2]==runs[0][2] for t in runs),"independent requests")
        a,r=runs[:2]
        same=sum(p["output_sha256"]==q["output_sha256"] for p,q in zip(a[1][2:],r[1][2:],strict=True))
        out=dict(profile=k,native_exact=same,runs=[x[0] for x in runs],formal=False)
        if arms==3:
            pair=bench.check_pair(path/"a1",path/"b1")
            check(same==32 and pair["free_exact_of_32"]==read(job/f"ingress230-{k}-b1-ok3c2ldf.json")["comparison"]["matched"],"match")
            out.update(pair=pair)
        return out


if __name__=="__main__":
    print(json.dumps(inspect(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3])),sort_keys=True,allow_nan=False))
