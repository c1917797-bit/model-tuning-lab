"""Verify the FX takeover separately from the free-order HTTP comparison."""
import json
from pathlib import Path
import sys
import re
from hashlib import sha256


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def inspect(stage,report):
    b=stage/"candidate"
    plan=read(b/"ENTRY_PLAN.json")
    spec=plan["spec"]["plugins"]
    require(read(stage/"exit_code")==0 and read(b/"cleanup.json")["server_exit"]==0 and
            len(spec)==1 and spec[0]["key"]=="q38_weave" and plan["simultaneous"] is True
            and plan["baseline"]=="ppas-q32-A-probe02.zpMY6PPS","owner")
    mode=spec[0]["env"]["Q38_WEAVE_MODE"]
    verify=mode=="verify"
    require(verify or mode=="measure","mode")
    require(report["plugins"]==["q38_weave"] and report["graph_logs_present"] and
            report["formal_comparison"] is False and 0<=report["measured_exact"]<=32,"general audit")
    pins=plan["plugin_hashes"]
    require(set(pins)=={"tw_live.py","tw_stream.py","tw_capture.py"} and
            all(digest(b/"site"/k)==pin==digest(Path(__file__).with_name(k)) for k,pin in pins.items()),
            "deployment")
    logs="\n".join((b/f"server.{k}").read_text(errors="replace") for k in ("stdout","stderr"))
    pat=(r"Iteration\((\d+)\): (\d+) context requests, (\d+) context tokens, "
         r"(\d+) generation requests, (\d+) generation tokens, iteration elapsed time:")
    iterations=[tuple(map(int,m)) for m in re.findall(pat,logs)]
    require(all(b[0]==a[0]+1 for a,b in zip(iterations,iterations[1:])),"iteration gap")
    mixed=[q+e for _,p,q,d,e in iterations if p and d]
    # After preemption the engine may count an already-generating request
    # as generation while the worker is replaying its prompt. Ordinary MTP1
    # decode cannot submit thousands of rows. Require a matching trace for
    # every such eligible frame in exact service order, on each rank.
    selected=[]
    extra=[]
    for step,p,c,d,g in iterations:
        n=c+g
        if not (7168<=n<=8064 and n%2==0):
            continue
        if p and d:
            selected.append(n)
        elif not p and c==0 and 1<d<=32 and g>2*d and g-2*(d-1)>=7168:
            extra.append((step,d,g))
            selected.append(n)
    require(len(mixed)==70 and len(selected)>=1,"missing mixed batches")
    pids=set()
    for rank in range(4):
        rows=[json.loads(line) for line in (b/"q38_weave"/f"rank-{rank}.jsonl").read_bytes().splitlines()]
        head=rows.pop(0)
        require(head["rank"]==rank and head["physical"]==rank+2 and head["verify"] is verify and
                head["source"]==pins["tw_live.py"] and head["core"]==pins["tw_stream.py"],"rank identity")
        pids.add(head["pid"])
        expected=selected if verify else selected[:1]
        require(len(rows)==len(expected),"coverage")
        for i,(r,n) in enumerate(zip(rows,expected),1):
            require(r["step"]==i and r["n"]==n and r["k"]==((n+23)//24)*12 and
                    r["calls"]==63,"shape or layers")
            if verify:
                require(r["checks"]==189 and r["failed"]==[],"mismatch")
    require(len(pids)==4,"worker identity")
    return dict(mode=mode,selected_rows=sorted(set(selected)),structural_hits_per_rank=len(expected)*63,eligible_steps=len(selected),
                total_mixed=len(mixed),generation_replays=extra,measured_http_exact=report["measured_exact"],
                boundary_checks=len(expected)*189*4 if verify else 0,
                true_same_input_check=verify,formal=False,pins=pins)


if __name__=="__main__":
    # Rebuild from this owner's SSE, inputs and launcher. A different B report
    # cannot authorize this owner even when plugin hashes and shapes agree.
    import subprocess
    owner=Path(sys.argv[1]).resolve(strict=True)
    rep=read(Path(sys.argv[2]))
    outcome=inspect(owner,rep)
    here=Path(__file__).resolve().parent
    probe=subprocess.run([sys.executable,"-B",str(here/"audit_mix.py"),
                          str(here.parent/"pressure02"),str(here/(outcome["mode"]+".json")),
                          str(owner)],stdout=subprocess.PIPE,check=False)
    require(probe.returncode in (0,2) and json.loads(probe.stdout)==rep,"owner/report drift")
    outcome.update(owner=owner.name, report_sha256=digest(Path(sys.argv[2])))
    print(json.dumps(outcome,sort_keys=True))
