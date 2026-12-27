"""Summarize numerical coverage without exporting any user tensor or output."""
from collections import Counter
import json
from pathlib import Path
import subprocess as sp
import sys
import control251 as source
from control251 import PIN, SOURCE, VERIFY, check, digest, read, q


def summary():
    pin=digest(source.HERE/"launch.sha256")
    check(pin=="69834ff653081ba026bd811cb68f4c2193e7334a6421065ad76324cd4b1eda88","audit")
    source.fixed(pin)
    spec=read(source.HERE/"source.json")
    path=SOURCE/"result.json"
    check(spec["sha"]==digest(path) and spec["terminal"]==digest(SOURCE/"terminal.json"),"original")
    raw=sp.check_output([sys.executable,"-B","control245.py","audit",PIN,"64",VERIFY],cwd=SOURCE,timeout=420)
    check(raw==path.read_bytes(),"independent long readback")
    record=read(path)
    root=q.E/record["owner"]/"candidate"
    proof=record["proof"]
    result=[]
    for rank,pid in enumerate(proof["pids"]):
        logs=root/"q38_weave"
        head,bind,*events=map(json.loads,(logs/"vtc22"/f"vtc22-{rank}.jsonl").read_bytes().splitlines())
        info,*points=map(json.loads,(logs/f"rank-{rank}.jsonl").read_bytes().splitlines())
        check(info["pid"]==head["pid"]==pid and head["rank"]==rank and head["physical"]==rank+2,"map")
        calls=Counter()
        fallback=Counter()
        for e in events:
            check(not e["failed"] and e["checked"]==len(e["hits"]),"VTC check")
            calls.update(e["hits"])
            fallback.update(e["fallback"])
        check(sum(calls.values())+sum(fallback.values())==len(events)*48 and set(calls)==set(bind["layers"]),
              "layer or fallback coverage")
        inputs=sum(x["input_checks"] for x in points)
        outputs=sum(x["checks"] for x in points)
        check(inputs==outputs==len(points)*189 and all(not x["failed"] and not x["input_failed"] for x in points),
              "projection")
        result.append(dict(rank=rank,physical=rank+2,pid=pid,events=len(events),layers=len(calls),
             checked=sum(calls.values()),fallback=dict(fallback),steps=len(points),inputs=inputs,outputs=outputs))
    check(len(result)==4 and sum(x["checked"] for x in result)==proof["direct_calls"]
          and sum(x["inputs"] for x in result)==proof["input_checks"]
          and sum(x["outputs"] for x in result)==proof["output_checks"],"totals")
    return dict(result=spec["sha"],owner=record["owner"],client=record["client"],manifest=record["manifest"],
       pool=record["pool"],warmups=2,measured=32,output_tokens=32*512,unique_rows=sorted(set(proof["projection_rows"])),
       free_historical_exact=record["vs_native"]["measured_exact"],ranks=result,coverage=record["coverage"],
       resident=proof["resident"],formal=False,lossless=False,internal_cache_state_witness=False)


if __name__=="__main__":
    print(json.dumps(summary(),sort_keys=True,allow_nan=False))
