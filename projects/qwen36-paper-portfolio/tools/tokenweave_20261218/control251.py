"""One independent stock-compute witness for the S245 numerical pass.

Only the observed enqueue order and measured capacity go to the observer.
No answer data is fed to the server. Never add this module to the user wheel.
"""
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import tempfile
from unittest.mock import patch

import control248 as shared
from control248 import n, q, check, digest, read, save, tag, response179


HERE=Path(__file__).resolve().parent
SOURCE=q.E/"tw202-pairs.verify245.ltpY525f"
PIN="c41c1a511f59548b9b66b82572a2bae59fca6c4e7d022b5ecd519644d753456a"
VERIFY="verify245-64-ltpy525f"
KEY="ctrl251-64"
CLAIM=q.E/"tw251-claim.json"
PROGRAM=[sys.executable,"-B",str(HERE/"control251.py")]


def fixed(pin):
    check(HERE==Path.cwd()==q.HERE==n.HERE and HERE.name.startswith("tw202-pairs.control251."),"scope")
    window=q.guard(pin)
    for folder,binding in [(shared.X,shared.PARENT),(SOURCE,PIN)]:
        check(folder.resolve(strict=True)==folder and digest(folder/"launch.sha256")==binding,"source")
        sp.run(["sha256sum","--quiet","-c","launch.sha256"],cwd=folder,check=True)
    check(digest(shared.X/"report64.json")==shared.REPORT
          and read(SOURCE/"identity.json")==read(q.E/"tw245-claim.json")
          and read(SOURCE/"identity.json")["launch"]==PIN and not (SOURCE/"failure.json").exists(),
          "source controller")
    return window


def material(action,pin):
    row=read(SOURCE/"result.json")
    source=read(HERE/"source.json")
    check(source==dict(sha=digest(SOURCE/"result.json"),terminal=digest(SOURCE/"terminal.json"),
                       launch=PIN,owner=row["owner"]) and
          read(SOURCE/"terminal.json")==dict(formal=False,lossless=False,coverage=row["coverage"]),
          "closed source pin")
    if action!="run":
        audit=sp.check_output([sys.executable,"-B","control245.py","audit",PIN,"64",VERIFY],cwd=SOURCE,timeout=420)
        check(audit==(SOURCE/"result.json").read_bytes(),"verify replay")
    t=q.score.context(q.D,64)
    t.unified=True
    p=q.PROOFS[64]
    plan=q.runner.client.qualification(t,q.PLAN,q.Q/"proof64.json",p)
    a,=[s for s in plan["slots"] if s["key"]=="q64-r1-a"]
    first=q.owner(a["key"])
    original,_=q.runner.inspect(t,plan,a,first,p)
    second=q.owner(VERIFY)
    root=second/"candidate"
    proof=row["proof"]
    check(original==read(shared.X/"report64.json")["pairs"][0][0] and original["arm"]=="A" and
          row["wheel"]==shared.WHEEL and row["launch"]==PIN and row["common"]==plan["common"] and
          row["owner"]==second.name and row["manifest"]==digest(second/"SHA256SUMS") and
          row["peak"]==32 and row["profile"]==64 and not row["formal"] and not row["lossless"]
          and proof["resident"]==692 and proof["direct_calls"]>0 and len(set(proof["pids"]))==4 and
          proof["input_checks"]==proof["output_checks"]==756*row["coverage"]["projection_steps"]>0,
          "numerical proof")
    pool=n.capacity(root,64)
    check(pool==row["pool"] and pool in (892,924),"source capacity")
    before=n.order174.packets(first/"native",64,original["receipt"])
    free=n.order174.packets(root,64,row["client"])
    layout=n.layout(t.h.KEYS,list(map(n.tw_wave.content,t.prompts)),free["order"])
    base,_=n.score.historical(t,"A")
    check(base["owner"]==row["native"],"native")
    pre=dict(key=KEY,launch=pin,source=source["sha"],order=tag(layout),pool=pool,
             automatic_pool=pool==924,formal=False,report=shared.REPORT)
    return t,plan,before,(source["sha"],layout,pool,free,dict(native=base["owner"])),pre


def child(action,pin):
    t,plan,a,src,pre=material(action,pin)
    _,stamp=n.lease.bound(t.d.parent,q.E)
    if action!="check":
        check(read(CLAIM)==read(HERE/"identity.json") and read(CLAIM)["plan"]==pre,"identity")
    substitutions=dict(label=lambda k:"tw-"+KEY)
    if pre["automatic_pool"]:
        substitutions.update(entry=shared.natural_entry,capacity=shared.natural_pool)
    with patch.multiple(n,**substitutions),patch.dict(n.diag.LIMIT,{64:1530}):
        if action=="check":
            with tempfile.TemporaryDirectory(dir=HERE) as tmp:
                root=Path(tmp)/"native"
                root.mkdir()
                spec,env=n.entry(t,plan,root,12345,pin,stamp,src,True)
                check(spec["source"]==pre["source"] and spec["order_hash"]==pre["order"] and
                      env["VLLM_PLUGINS"]==t.h.BASE+",q38_wave" and "q38_weave" not in env["VLLM_PLUGINS"]
                      and (n.OPTION not in spec["argv"])==pre["automatic_pool"],"native deployment")
            return pre
        if action=="run":
            return n.serve(t,plan,pin,stamp,src)
        result=n.audit(t,plan,pin,stamp,src)
    root=q.owner(KEY)/"native"
    replay=n.order174.packets(root,64,result["client"])
    three=response179.compare(a,src[3],replay)
    check(root.parent.name==result["owner"] and three["release_vs_control"]==result["comparison"]["matched"]
          and three["same_geometry"]==result["same_frames"] and result["blocks"]==pre["pool"],"control")
    return dict(result,plan=pre,three=three,exact=q.q.exact(three,result),lossless=False,accepted=False)


def main(action,pin,*args):
    window=fixed(pin)
    if action!="collect":
        check((action=="check" and not args) or (action in ("run","audit") and args==("64",KEY)),"command")
        row=child(action,pin)
        if action!="run":
            print(json.dumps(row,sort_keys=True,allow_nan=False))
        return
    q.live(window)
    check(not args and not CLAIM.exists() and not list(q.E.glob("tw-"+KEY+".*")) and
          not any((HERE/f).exists() for f in ("identity.json","terminal.json","failure.json","result.json")),
          "duplicate")
    pre=json.loads(sp.check_output([*PROGRAM,"check",pin],cwd=HERE,timeout=510))
    ident=dict(job=HERE.name,pid=os.getpid(),ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19]),
               launch=pin,until=window["utc_stop"],plan=pre,formal=False)
    save(CLAIM,ident)
    save(HERE/"identity.json",ident)
    try:
        q.PROGRAM=PROGRAM
        q.take(pin,window,64,KEY,None)
        obj=json.loads(sp.check_output([*PROGRAM,"audit",pin,"64",KEY],cwd=HERE,timeout=520))
        save(HERE/"result.json",obj)
        save(HERE/"terminal.json",dict(formal=False,lossless=False,exact=obj["exact"],
                                      result=digest(HERE/"result.json")))
    except BaseException as e:
        save(HERE/"failure.json",dict(error=str(e)[:250]))
        raise


if __name__=="__main__":
    os.umask(0o077)
    main(*sys.argv[1:])
