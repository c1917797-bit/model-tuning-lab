"""Independent native controls for the ordinary installed 0.2.0 services.

No answer tokens reach the serving process. A natural-capacity run first
tests the first-token order hypothesis. Only an unexplained Q64 result
warrants a separate native control with the observed smaller cache.
"""
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import tempfile
import time
from unittest.mock import patch

import native176 as n
import queue202 as q
import response179
from plan160 import check, digest, profile, read, save, tag
from positions176 import changes

HERE = Path(__file__).resolve().parent
X = q.E/"tw202-pairs.byqoKWRE"
R = q.E/"tw342-read.xfoqjiZV/receipt.json"
S342 = "760ab6d2c6c05f808c7727e4d04c8e0459516cdc345c49514359f0b56c2132bc"
REPORTS = {32: "fe15c4735955e292d0f95063eb22697c121ae466440c30e47d62ca04224bf0e8",
           64: "6010c1af44e6a98e7e42869cda0d5c3e43b3253bbbd03aa0a824f6883e3c5f6c"}
WHEEL = "044e89aa4dc2560a439ba56ce3a42407fe512e59d096008b9c1d5e8c37f1792f"
CLAIM = q.E/"tw345-claim.json"
PROG = [sys.executable, "-B", str(HERE/"control345.py")]
CASES = {"ctrl345-q64": (64, 924), "ctrl345-q32": (32, None), "ctrl345-kv64": (64, 892)}
ENTRY, CAP = n.entry, n.capacity


def fixed(pin):
    check(HERE == q.HERE == n.HERE == Path.cwd() and HERE.name.startswith("tw202-pairs.control345.")
          and digest(R) == S342 and read(R)["wheel"] == WHEEL and read(R)["install_check"]
          and all(digest(X/f"report{k}.json") == v for k,v in REPORTS.items())
          and read(X/"terminal.json")["reports"] == list(REPORTS.values()), "scope")
    return q.guard(pin)


def pair(k, pool):
    t = n.score.context(q.D, k)
    t.unified = True
    plan = q.runner.client.qualification(t, q.PLAN, q.Q/f"proof{k}.json", q.PROOFS[k])
    a = read(X/f"report{k}.json")["pairs"][0][0]
    b = read(R)["profiles"][str(k)]
    first = q.owner(f"q{k}-r1-a")/"native"
    second = q.owner(f"install338-{k}-xlyzfimk")/"candidate"
    for p,item in [(first,a), (second,b)]:
        check(p.parent.name == item["owner"] and q.runner.tree(p) == item["tree"]
              and item["profile"] == k, "record")
    check(a["arm"] == "A" and a["wheel"] is None and a["round"] == 1 and b["direct_calls"] > 0
          and CAP(first,k) == (924 if k == 64 else None)
          and CAP(second,k) == b["pool"] == (892 if k == 64 else None), "sources")
    old = n.order174.packets(first,k,a["receipt"])
    free = n.order174.packets(second,k,b["client"])
    check(n.order174.compare(old,free)["matched"] == b["match"] < 32, "transport")
    order = n.layout(t.h.KEYS,list(map(n.tw_wave.content,t.prompts)),free["order"])
    base,_ = n.score.historical(t,"A")
    return t,plan,old,(S342,order,pool,free,dict(native=base["owner"]))


def natural_entry(t,plan,root,port,pin,stamp,src,create=False):
    rec,env = ENTRY(t,plan,root,port,pin,stamp,src,create)
    args = rec["argv"]
    if t.k == 64:
        check(src[2] == 924 and args[-2:] == [n.OPTION, "924"], "legacy override")
        args = args[:-2]
    check(profile(args,t.k) == plan["runtime"]["common_server"] and n.OPTION not in args
          and env["VLLM_PLUGINS"] == t.h.BASE+",q38_wave", "natural native")
    return dict(rec,argv=args,automatic_pool=True),env


def natural_pool(root,k,expected):
    actual = CAP(root,k)
    check(actual == expected == (924 if k == 64 else None), "automatic pool changed")
    return actual


def child(act,pin,key):
    k,pool = CASES[key]
    natural = pool != 892
    t,plan,old,src = pair(k,pool)
    _,stamp = n.lease.bound(t.d.parent,q.E)
    pre = dict(key=key,launch=pin,source=S342,order=tag(src[1]),pool=pool,
               automatic_pool=natural,formal=False,report=REPORTS[k])
    with patch.object(n,"entry",natural_entry if natural else ENTRY), \
         patch.object(n,"capacity",natural_pool if natural else CAP), \
         patch.object(n,"label",lambda k:"tw-"+key), patch.dict(n.diag.LIMIT,{64:1530}):
        if act == "check":
            with tempfile.TemporaryDirectory(dir=HERE) as tmp:
                root = Path(tmp)/"native"
                root.mkdir()
                spec,_ = n.entry(t,plan,root,12345,pin,stamp,src,True)
                check(spec["order_hash"] == pre["order"] and spec["source"] == S342, "preflight")
            return pre
        check(read(CLAIM) == read(HERE/"identity.json") and read(CLAIM)["plans"][key] == pre, "owner")
        if act == "run":
            return n.serve(t,plan,pin,stamp,(*src[:3],None,None))
        check(act == "audit", "mode")
        rec = n.audit(t,plan,pin,stamp,src)
    info = rec["order"]
    owner = q.owner(key)
    check(owner.name == rec["owner"] and info["verified_native_enqueues"] == 34
          and info["all_queued_in_dispatch_order"] and info["complete_single_wave"]
          and info["measured_waves"] == [32], "enqueue")
    replay = n.order174.packets(owner/"native",k,rec["client"])
    three = response179.compare(old,src[3],replay)
    check(three["release_vs_control"] == rec["comparison"]["matched"]
          and three["same_geometry"] == rec["same_frames"]
          and (three["same_packet_widths"] == 32) == rec["same_packet_widths"], "streams")
    return dict(rec,plan=pre,three=three,unexplained=changes(src[3],replay)["changes"])


def need_aligned(three):
    return not three["response_control_exact"] and three["same_observed_order"]


def main(act,pin,*args):
    w = fixed(pin)
    if act not in ("collect","preflight"):
        k,key = args
        check(k == str(CASES[key][0]) and act in ("run","audit","check"), "case")
        val = child(act,pin,key)
        if act != "run":
            print(json.dumps(val,sort_keys=True,allow_nan=False))
        return
    check(not args and not CLAIM.exists() and not any(list(q.E.glob("tw-"+key+".*")) for key in CASES)
          and not any((HERE/f).exists() for f in ("identity.json","terminal.json","failure.json")), "duplicate")
    q.live(w)
    # cap.adapt mutates the transport's module-wide INPUT. Isolate profiles
    # in the preflight just as MAIN isolates every subsequent service.
    plans = {key:json.loads(sp.check_output([*PROG,"check",pin,str(k),key],cwd=HERE,timeout=240))
             for key,(k,_) in CASES.items()}
    if act == "preflight":
        print(json.dumps(plans,sort_keys=True))
        return
    ident = dict(job=HERE.name,pid=os.getpid(),launch=pin,until=w["utc_stop"],plans=plans,
                 ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19]))
    save(CLAIM,ident)
    save(HERE/"identity.json",ident)
    try:
        q.PROGRAM = PROG
        prev = q.handoff()
        results = {}
        for key,(k,pool) in CASES.items():
            if pool == 892 and not need_aligned(read(HERE/"ctrl345-q64.json")["three"]):
                break
            if results:
                time.sleep(30)
            prev = q.take(pin,w,k,key,prev)
            obj = json.loads(sp.check_output([*PROG,"audit",pin,str(k),key],cwd=HERE,timeout=420))
            path = HERE/(key+".json")
            save(path,obj)
            results[key] = digest(path)
            q.log("audited",key=key,three=obj["three"])
        save(HERE/"terminal.json",dict(reports=results,formal=False,free_lossless=False))
    except BaseException as exc:
        save(HERE/"failure.json",dict(error=str(exc)[:280]))
        raise


if __name__ == "__main__":
    os.umask(0o077)
    main(*sys.argv[1:])
