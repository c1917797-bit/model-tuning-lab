"""S244's enqueue-order witness, unmodified native computation and natural KV sizing.

The old S206 A1 and free S244 B stay immutable. C controls admission by
prompt hashes only. It cannot certify free scheduling, state, timing or QA.
"""
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import tempfile
from unittest.mock import patch

import native176 as n
import queue202 as q
import response179
from plan160 import check, digest, profile, read, save, tag
from positions176 import changes

HERE=Path(__file__).resolve().parent
X=q.E/"tw202-pairs.byqoKWRE"
PARENT="8f10598920f0bf346cca573f34c2b9045620d8bc29028e54df3954c8d74b9a24"
REPORT="6010c1af44e6a98e7e42869cda0d5c3e43b3253bbbd03aa0a824f6883e3c5f6c"
B=q.E/"tw202-pairs.threads244.uM9aTopH"
B_KEY="threads244-64-um9atoph"
B_PIN="d7c6568d661ea7a6b544e9c7bd37edf38b8971ac4949aa2f95efd135a7c886a4"
RESULT="349c2cdc540804d846601a4d46d79125c1f10efa8342865e22da598c94cc8b96"
WHEEL="fa3580638bbbad3f7f1d4d071dede8bba107485fcb0fabcd60d7852bed1eda93"
KEY="ctrl248-64"
CLAIM=q.E/"tw248-claim.json"
PROG=[sys.executable,"-B",str(HERE/"control248.py")]
POOL=924
ENTRY=n.entry
CAPACITY=n.capacity


def fixed(pin):
    check(HERE==q.HERE==n.HERE and Path.cwd()==HERE and HERE.name.startswith("tw202-pairs.control248."),
          "scope")
    window=q.guard(pin)
    for folder,binding in [(X,PARENT),(B,B_PIN)]:
        check(folder.resolve(strict=True)==folder and digest(folder/"launch.sha256")==binding,"source binding")
        sp.run(["sha256sum","--quiet","-c","launch.sha256"],cwd=folder,check=True)
    check(digest(X/"report64.json")==REPORT and read(X/"terminal.json")["reports"][-1]==REPORT
          and digest(B/"result.json")==RESULT and read(B/"terminal.json")==dict(matched=2,formal=False,lossless=False)
          and not (B/"failure.json").exists() and read(B/"identity.json")==read(q.E/"tw244-claim.json"),
          "source closure")
    return window


def pair(recheck):
    if recheck:
        audit=sp.check_output([sys.executable,"-B","control244.py","audit",B_PIN,"64",B_KEY],
                              cwd=B,timeout=300)
        check(audit==(B/"result.json").read_bytes(),"S244 independent audit")
    t=n.score.context(q.D,64)
    t.unified=True
    p=q.PROOFS[64]
    plan=q.runner.client.qualification(t,q.PLAN,q.Q/"proof64.json",p)
    slot,=[s for s in plan["slots"] if s["key"]=="q64-r1-a"]
    first=q.owner(slot["key"])
    a,_=q.runner.inspect(t,plan,slot,first,p)
    b=read(B/"result.json")
    second=q.owner(B_KEY)
    check(a==read(X/"report64.json")["pairs"][0][0] and a["arm"]=="A" and a["round"]==1
          and a["owner"]==b["native_owner"] and a["receipt"]==b["native_receipt"]
          and second.name==b["owner"] and q.runner.tree(second/"candidate")==b["tree"]
          and b["wheel"]==WHEEL and b["launch"]==B_PIN and b["transport"]=="threads"
          and not b["formal"] and not b["lossless"] and b["proof"]["direct_calls"]>0,
          "source identity")
    check(CAPACITY(first/"native",64)==CAPACITY(second/"candidate",64)==b["pool"]==POOL,"natural pools")
    old=n.order174.packets(first/"native",64,a["receipt"])
    free=n.order174.packets(second/"candidate",64,b["client"])
    check(free["order"]==b["order"] and n.order174.compare(old,free)==b["vs_a"],"raw streams")
    target,=[z for z in changes(old,free)["changes"] if z["key"]=="request-17"]
    check(target["position"]==99,"first divergence")
    ordered=n.layout(t.h.KEYS,list(map(n.tw_wave.content,t.prompts)),free["order"])
    base,_=n.score.historical(t,"A")
    return t,plan,old,(RESULT,ordered,POOL,free,dict(native=base["owner"])),target


def natural_entry(t,plan,root,port,pin,stamp,src,create=False):
    # S207 aligned an older, smaller B pool with a CLI override. Here both
    # free arms have the stock 924 blocks, so C must use the stock argv.
    rec,env=ENTRY(t,plan,root,port,pin,stamp,src,create)
    check(rec["argv"][-2:]==[n.OPTION,str(POOL)],"legacy capacity option")
    args=rec["argv"][:-2]
    check(profile(args,64)==plan["runtime"]["common_server"] and n.OPTION not in args
          and env["VLLM_PLUGINS"]==t.h.BASE+",q38_wave" and "q38_weave" not in env["VLLM_PLUGINS"],
          "native computation")
    return dict(rec,argv=args,automatic_pool=True),env


def natural_pool(root,k,expected):
    check(k==64 and expected==POOL,"C expected pool")
    actual=CAPACITY(root,k)  # Reject any override and independently derive the count.
    check(actual==POOL,"C natural capacity drift")
    return actual


def child(act,pin):
    t,plan,old,src,target=pair(act!="run")
    _,stamp=n.lease.bound(t.d.parent,q.E)
    pre=dict(key=KEY,launch=pin,source=RESULT,order=tag(src[1]),pool=POOL,
             automatic_pool=True,formal=False,report=REPORT)
    if act=="check":
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            root=Path(tmp)/"native"
            root.mkdir()
            spec,_=natural_entry(t,plan,root,12345,pin,stamp,src,True)
            check(spec["order_hash"]==pre["order"] and spec["source"]==RESULT,"preflight")
        print(json.dumps(pre,sort_keys=True))
        return
    check(read(HERE/"identity.json")==read(CLAIM) and read(CLAIM)["plan"]==pre,"controller")
    with patch.object(n,"entry",natural_entry),patch.object(n,"capacity",natural_pool), \
         patch.object(n,"label",lambda k:"tw-"+KEY),patch.dict(n.diag.LIMIT,{64:1530}):
        if act=="run":
            return n.serve(t,plan,pin,stamp,src)
        check(act=="audit","action")
        result=n.audit(t,plan,pin,stamp,src)
    root=q.owner(KEY)/"native"
    check(root.parent.name==result["owner"] and CAPACITY(root,64)==POOL,"C identity")
    info=result["order"]
    check(info["verified_native_enqueues"]==34 and info["all_queued_in_dispatch_order"]
          and info["complete_single_wave"] and info["measured_waves"]==[32],"real native enqueues")
    replay=n.order174.packets(root,64,result["client"])
    cmp=response179.compare(old,src[3],replay)
    check(cmp["native_vs_release"]==2 and cmp["release_vs_control"]==result["comparison"]["matched"]
          and cmp["same_geometry"]==result["same_frames"]
          and (cmp["same_packet_widths"]==32)==result["same_packet_widths"],"three-way check")
    def focus(left):
        return next((z for z in changes(left,replay)["changes"] if z["key"]=="request-17"),None)
    r17=dict(a_b=target,a_c=focus(old),b_c=focus(src[3]))
    print(json.dumps(dict(result,plan=pre,three=cmp,request17=r17,lossless=False,accepted=False),
                     sort_keys=True,allow_nan=False))


def main(act,pin,*args):
    window=fixed(pin)
    if act!="collect":
        check((act=="check" and not args) or (act in ("run","audit") and args==("64",KEY)),"command")
        return child(act,pin)
    check(not args and not CLAIM.exists() and not list(q.E.glob("tw-"+KEY+".*")) and
          not any((HERE/f).exists() for f in ("identity.json","terminal.json","failure.json","result.json")),
          "duplicate")
    q.live(window)
    pre=json.loads(sp.check_output([*PROG,"check",pin],cwd=HERE,timeout=420))
    ident=dict(job=HERE.name,pid=os.getpid(),ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19]),
               launch=pin,until=window["utc_stop"],plan=pre,formal=False)
    save(CLAIM,ident)
    save(HERE/"identity.json",ident)
    try:
        q.PROGRAM=PROG
        q.take(pin,window,64,KEY,None)
        obj=json.loads(sp.check_output([*PROG,"audit",pin,"64",KEY],cwd=HERE,timeout=500))
        save(HERE/"result.json",obj)
        save(HERE/"terminal.json",dict(formal=False,lossless=False,three=obj["three"],
                                       result=digest(HERE/"result.json")))
    except BaseException as e:
        save(HERE/"failure.json",dict(error=str(e)[:250]))
        raise


if __name__=="__main__":
    os.umask(0o077)
    main(*sys.argv[1:])
