"""Recheck both original BS32 timings without opening a service.

Use a separate Python interpreter for each length. This entry never promotes
a historical diagnostic. The same timing calculations accept verified rows
from fresh paired runs, without importing candidates into the parent.
"""
from fractions import Fraction
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median, fmean
import sys
import subprocess as sp
import score142
from types import SimpleNamespace as NS

import q64_audit as qa
import q64_live as q
import smoke150 as deploy
import wheel150 as release
from q64_audit import check, digest, read

HERE=Path(__file__).resolve().parent
A={32:"ppas-q32-A-probe02.zpMY6PPS",64:qa.BASELINE}
TOTAL=32*512
KEYS=("ttft_ms","tpot_ms","e2e_ms")
WHEELS={32:deploy.WHEEL,64:"6cd56206429ec025efa5e0bdcf72b7a0f867e283ed11c15d8e6a015ac1874cd9"}


def metrics(rows,release_ns):
    check(len(rows)==34 and len({r["response_id"] for r in rows})==34 and
          rows[0]["done_ns"]<=rows[1]["submit_ns"]<rows[1]["done_ns"]<=release_ns,
          "warmup separation")
    data=rows[2:]
    first=min(r["submit_ns"] for r in data)
    last=max(r["submit_ns"] for r in data)
    check(0<release_ns<=first<=last<min(r["done_ns"] for r in data),"simultaneous release")
    wall=max(r["done_ns"] for r in data)-release_ns
    times=[[r["ttft_ns"],float(r["tpot_ns"]),r["done_ns"]-r["submit_ns"]] for r in data]
    check(all(all(math.isfinite(x) and x>0 for x in t) and t[0]<=t[2] for t in times),"latency")
    cols=dict(zip(KEYS,zip(*times),strict=True))
    return dict(wall_ns=wall,output_tok_s=TOTAL*1e9/wall,release_spread_ms=(last-first)/1e6,
                **{k:fmean(v)/1e6 for k,v in cols.items()},
                p95={k:sorted(v)[math.ceil(.95*len(v))-1]/1e6 for k,v in cols.items()})


def three(pairs,*,unified=False):
    """Timing only. Use exact integer walls and six distinct closed runs."""
    check(len(pairs)==3,"three rounds")
    if unified:
        from long174 import WHEEL
    runs=set()
    receipts=set()
    gain=[]
    per=[]
    binding=None
    for i,(a,b) in enumerate(pairs,1):
        for arm,r in zip("AB",(a,b),strict=True):
            check(r["round"]==i and r["arm"]==arm and r["eligible"] is True and
                  r["diagnostic"] is False and r["owner"] not in runs and
                  r["receipt"] not in receipts and r["output_tokens"]==TOTAL and
                  r["profile"] in (32,64) and r["wheel"]==((WHEEL if unified else WHEELS[r["profile"]]) if arm=="B" else None),
                  "invalid or repeated measurement")
            runs.add(r["owner"])
            receipts.add(r["receipt"])
            ref=(r["profile"],r["protocol"],r["inputs"],r["base_env"],r["argv"])
            check(all(ref) and (binding is None or ref==binding),"different conditions")
            binding=ref
            m=r["metrics"]
            check(type(m["wall_ns"]) is int and m["wall_ns"]>0 and
                  math.isclose(m["output_tok_s"],TOTAL*1e9/m["wall_ns"],rel_tol=1e-12),"volume")
        x,y=a["metrics"],b["metrics"]
        gain.append(Fraction(x["wall_ns"],y["wall_ns"])-1)
        per.append(dict(round=i,A=x,B=y,changes=qa.changes(x,y)))
    middle=median(gain)
    return dict(profile=binding[0],rounds=per,median_gain_pct=float(100*middle),
                range_gain_pct=[float(100*v) for v in (min(gain),max(gain))],
                throughput_threshold=middle>=Fraction(1,10),
                at_least_30_pct=middle>=Fraction(3,10),lossless=False)


def context(d,k):
    helper=d/"pressure02"
    mp=q.load(d/"tw38-oracle.PYEzbwtI/site/mp_run.py",q.MP)
    h,probe=mp.helpers(helper)
    cap=q.load(helper/"capacity_q64.py",q.CAP)
    original,prompts=h.inputs()
    wire,v=probe.load_transport()
    if k==64:
        prompts=cap.frozen(d/"natural-q64.QArrOr70/private/frozen.json")
        cap.adapt(wire,v,h.ALIAS,prompts)
    else:
        check(k==32,"profile")
    old,files=release.payload(d,k)
    package=d/deploy.PACK
    checked=release.checked(package/f"wheels/q38_weave-0.1-{k}-py3-none-any.whl",WHEELS[k])
    check(release.wheel(files,k)==checked,"wheel")
    for name,value in files.items():
        check(release.checked(package/f"site{k}"/name,sha256(value).hexdigest())==value,"install")
    env=h.environment()
    check(q.sha_env(env)==old["base_env_sha"] and env["VLLM_PLUGINS"]==h.BASE and
          "PYTHONPATH" not in env and v.INPUT==k*1024,"environment")
    return NS(**locals())


def projection(head,hit,pins,rank,pid,n):
    # S26/S53 have a three-way selector and a lean core. The legacy Q64
    # inspector expects an earlier two-way selector and another core.
    check(head["rank"]==rank and head["physical"]==rank+2 and head["pid"]==pid and
          head["verify"] is False and head["core"]==pins["tw_lean.py"] and
          head["reference"]==pins["tw_stream.py"] and head["capture"]==pins["tw_capture.py"]
          and head["source"]==pins["tw_live.py"],"projection worker")
    check(7168<=n<=8064 and n%2==0 and
          hit==dict(step=1,n=n,k=((n+576)//1152)*384,calls=63),"S26 split or timing mode")


def readback(t,root,arm,*,unified=False):
    c=root/"client"
    result=read(c/"CLIENT_RESULT.json")
    check(result["arm"]==root.name and not result["error"] and result["concurrency"]==32
          and len(result["warmups"])==2 and len(result["measured"])==32,"client")
    raw=[]
    rows=[]
    apc=[]
    for key,p,z in zip(t.h.KEYS,t.prompts,result["warmups"]+result["measured"],strict=True):
        row=t.v.exact_request(c,key,p,t.h.ALIAS,z)
        r=read(c/key/"receipt.json")
        ids=r["output_token_ids"]
        check(z["ok"] and not r["error"] and r["http_status"]==200 and r["key"]==key
              and r["response_id"]==row["response_id"] and r["finish_reasons"]==["length"]
              and len(ids)==512 and all(type(i) is int and i>=0 for i in ids) and
              digest(c/key/"response.sse")==r["sse_sha256"],"incomplete SSE")
        use,=r["usage"]
        check(use["prompt_tokens"]==t.k*1024 and use["completion_tokens"]==512,"volume")
        apc.append(use["prompt_tokens_details"]["cached_tokens"])
        raw.append(r)
        rows.append(row)
    check(t.v.peak_inflight(rows[2:])==32 and apc[2:]==[16128 if t.k==32 else 0]*32,"peak or APC")
    release_ns=result["release_ns"]
    m=metrics(rows,release_ns)
    if t.k==64:
        samples=[json.loads(line) for line in (root/"capacity.jsonl").read_bytes().splitlines()]
    else:
        raw_samples=[json.loads(line) for line in (c/"engine-metrics.jsonl").read_bytes().splitlines()]
        check(all(x["http_status"]==200 for x in raw_samples),"metrics failed")
        samples=[dict(phase=x["phase"],ns=x["started_ns"],values=t.cap.parse_metrics(x["body"]))
                 for x in raw_samples]
    check(samples[0]["ns"]<=release_ns and samples[-1]["ns"]>=max(x["done_ns"] for x in rows),"window")
    pressure=t.cap.pressure(samples)
    check(pressure["apc_hits"]==sum(apc[2:]) and pressure["apc_queries"]==32*t.k*1024 and
          pressure["sample_failures"]==0 and pressure["preemptions"]==0,"cache or pressure")
    log="\n".join((root/("server."+x)).read_text(errors="replace") for x in ("stdout","stderr"))
    g=t.cap.geometry(log,32*t.k*1024-sum(apc[2:]))
    check(g["graph_logged"] and g["capture_reported"] and g["excess_context_rows"]==0 and
          g["warmup_context_rows"]==2*t.k*1024-sum(apc[:2]),"graph or context")
    hits,steps=qa.timeline(log,g)
    check(.90 < steps["step_s"]*1e9/m["wall_ns"] < 1.02,"timing reconciliation")
    direct=resident=0
    if arm=="B" and unified:
        import deploy183
        direct,resident=deploy183.takeover(t,root,hits,steps)
    elif arm=="B":
        work=deploy.check_workers(t,root)
        for rank,pid in enumerate(work["pids"]):
            head,hit=map(json.loads,(root/"q38_weave"/f"rank-{rank}.jsonl").read_bytes().splitlines())
            projection(head,hit,t.old["plugin_hashes"],rank,pid,hits[0])
        if t.k==64:
            proof=json.loads(sp.check_output([sys.executable,"-B",score142.__file__,"workers",
                                              str(t.d),str(root.parent)],timeout=120))
            resident=proof["resident"]
            check(resident==692 and proof["pids"]==work["pids"] and all(proof["visible_in_log"]),
                  "S38 resident coverage")
        direct=work["direct_calls"]
        check(direct>0 and work["mixed_events"]==steps["mixed_steps"],"takeover")
    return dict(metrics=m,resident_roundtrips=resident,apc_hit_tokens=sum(apc[2:]),warm_apc=apc[:2],pressure=pressure,
                mixed_steps=steps["mixed_steps"],direct_calls=direct,peak_http=32,
                excess_context=g["excess_context_rows"],steps=g["steps"],
                client_sha256=digest(c/"CLIENT_RESULT.json")),raw


def historical(t,arm):
    owner=t.d.parent/(A[t.k] if arm=="A" else release.SITES[t.k][0])
    qa.closed(owner)
    path=owner/("native" if arm=="A" else "candidate")
    plan=read(path/"ENTRY_PLAN.json")
    port=plan["port"]
    args=(t.cap.command(t.h,t.original,port,8064) if t.k==64 else
          t.h.command(t.original,port,8064,"FULL_DECODE_ONLY"))
    check(plan["arm"]==arm and plan["argv"]==args and plan["base_env_sha"]==q.sha_env(t.env)
          and plan["simultaneous"] is True and plan.get("profiling",False) is False
          and plan["formal_comparison"] is False and read(path/"client/CLIENT_RESULT.json")["diagnostic_only"]
          and read(path/"cleanup.json")==dict(pid=read(path/"pid.json")["pid"],server_exit=0),
          "historical role")
    if arm=="A":
        check(digest(path/"ENTRY_PLAN.json")== (deploy.A if t.k==32 else deploy.s.A),"A drift")
        check(plan["plugins"]==t.h.BASE and not plan.get("plugin_env") and not (path/"site").exists(),
              "native isolation")
    else:
        check(plan==t.old and plan["plugin_env"]==deploy.additions(t,path),"candidate isolation")
        q.check_site(path,{Path("site")/name:sha256(buf).hexdigest() for name,buf in t.files.items()})
    stats,raw=readback(t,path,arm)
    return dict(stats,owner=owner.name,entry=digest(path/"ENTRY_PLAN.json")),raw


def replay(d,k):
    t=context(d,k)
    a,aa=historical(t,"A")
    b,bb=historical(t,"B")
    check(a["warm_apc"]==b["warm_apc"],"warmups")
    return dict(profile=k,A=a,B=b,changes=qa.changes(a["metrics"],b["metrics"]),
                **qa.compare_streams(t.h.KEYS,aa,bb),historical=True,formal=False,lossless=False)


if __name__=="__main__":
    d,k=sys.argv[1:]
    print(json.dumps(replay(Path(d).resolve(strict=True),int(k)),sort_keys=True,allow_nan=False))
