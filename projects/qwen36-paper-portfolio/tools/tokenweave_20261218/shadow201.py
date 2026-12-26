"""Independently recompute S199 measure output under its input order, never as a free baseline."""
from pathlib import Path
import json
import os
import subprocess as sp
import sys
import tempfile

import probe199 as probe
import native176 as n
from native176 import check,digest,read,lease,score,order174,tw_wave
from response179 import compare

HERE=Path(__file__).resolve().parent
PROBE=HERE.parent/"tw199-probe.ixvzp73T"
PIN="d4fe61fde200d7cffce94b9e8bf6647ccdde6ee018e4bf3107f1825a25c3b076"


def label(k):
    return f"tw201-order{k}-"+HERE.name.split(".")[-1].lower()


def source(t,plan,stamp):
    k=t.k
    p=PROBE/f"audit{k}.json"
    h=digest(p)
    result=read(p)
    check(read(HERE/"target.json")==dict(profile=k,sha=h) and digest(PROBE/"launch.sha256")==PIN
          and result["launch"]==PIN and result["diagnostic_only"] and not result["formal"]
          and result["profile"]==k and result["wheel"]==probe.base.WHEEL and result["common"]==plan["common"]
          and result["B"]["direct_calls"]>0 and result["measured_exact"]<32,"free measurement")
    owner,=HERE.parent.glob(f"tw199-measure{k}-ixvzp73t.*")
    check(owner.name==result["owner"] and owner.resolve()==owner and
          digest(owner/"SHA256SUMS")==result["manifest"] and lease.closed(t,owner)==stamp,"source owner")
    score.qa.closed(owner)
    path=owner/"candidate"
    check(n.runner.tree(path)==result["tree"] and
          (owner/"stdout.log").read_text().splitlines().count("DIAGNOSTIC_TREE "+result["tree"])==1,"tree")
    packets=order174.packets(path,k,result["B"]["client_sha256"])
    order=n.layout(t.h.KEYS,list(map(tw_wave.content,t.prompts)),packets["order"])
    return h,order,n.capacity(path,k),packets,dict(result,native=result["A"]["owner"])


def main(action,d,k,key):
    check(HERE.name.startswith("tw201-control.") and HERE.parent.name=="e2e-48h-20261226T102424Z.2xVT5rEr"
          and digest(HERE/"launch.sha256")==key,"program")
    sp.run(["sha256sum","--quiet","-c","launch.sha256"],cwd=HERE,check=True)
    n.HERE=HERE
    n.label=label
    lease.WINDOWS[HERE.parent.name]=(probe.WINDOW,probe.CFG)
    t=score.context(d,k)
    plan=n.stage160.bound(t,d/"tw160-preflight.SNAKLqFd")
    _,stamp=lease.bound(d.parent,HERE.parent)
    src=source(t,plan,stamp)
    if action=="run":
        check(read(HERE/"preflight.json")["source"]==src[0],"inputs")
        n.serve(t,plan,key,stamp,src)
        return
    if action=="audit":
        result=n.audit(t,plan,key,stamp,src)
        control=order174.packets(HERE.parent/result["owner"]/"native",k,result["client"])
        native=order174.packets(d.parent/src[4]["native"]/"native",k,src[4]["A"]["client_sha256"])
        cross=compare(native,src[3],control)
        check(cross["native_vs_release"]==src[4]["measured_exact"]
              and cross["release_vs_control"]==result["comparison"]["matched"]
              and cross["same_geometry"]==result["same_frames"],"independent comparison")
        obj=dict(result,three=cross)
    else:
        check(action=="preflight","command")
        raw=sp.check_output([sys.executable,"-B",str(PROBE/"probe199.py"),"audit",str(d),str(k),PIN],
                            cwd=PROBE,timeout=400)
        check(raw==(PROBE/f"audit{k}.json").read_bytes(),"free source audit")
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            root=Path(tmp)/"native"
            root.mkdir()
            spec,_=n.entry(t,plan,root,12345,key,stamp,src,True)
            obj=dict(profile=k,label=label(k),arm="native",source=spec["source"],pool=src[2],
                     order_hash=spec["order_hash"],formal=False)
    print(json.dumps(obj,sort_keys=True,allow_nan=False))


if __name__=="__main__":
    os.umask(0o077)
    act,archive,num,key=sys.argv[1:]
    main(act,Path(archive),int(num),key)
