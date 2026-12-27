"""Link all seven frozen regressions to full same-intake verification runs."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess as sp
import sys
from q64_audit import check, digest, read
from matrix211 import FINAL
from review209 import HOMES
from roll187 import STAGES

OLD={
    (32,14):"c2c9e94ef1d681ba660677b76ef7b3690a59a223b37bb41808bd954bba345a97",
    (32,71):"8cb4ebfc8be2627889db512c7f5303b8d2e30016241158a5df8e66c325c1c9b8",
    (32,116):"44a8cc4147e6c3c37393c32c378b6b12b3ed6e955056aeb2b454c7499030cc7a",
    (32,122):"a8795c64db8b098cccd339eecfb62c74d4c689ea81310ad8c49dcba981d3d3e2",
    (64,116):"02c43bd4f71c94689fec7d6d6e1716c2d522940d52e5f424d10a18471b026836"}
PIN="bc4cdc3c3780366c405676a0dc07d5000cfc1c01312e7daad3b78c656a83df79"
CASES={(32,14):1731,(32,17):2122,(32,71):9134,(32,116):14719,
       (32,122):15468,(64,17):2122,(64,116):14735}


def one(k,i,x,receipt):
    a,b=x["versus_AB"]
    proof=x["proof"]
    count=90 if i==122 else 384
    check(x["reference"]==receipt and x["profile"]==k and x.get("index",71)==i
          and x["formal"] is False and x["lossless"] is False,"reference")
    check(a["exact"]==count and not (a["different"] or a["frozen_lost"] or a["last_lost"])
          and len(b["different"])==count-b["exact"] and CASES[k,i] in b["different"],"responses")
    if i==71:
        check(a["fields"]==count and x["all_steps"][0]==[True]*12,"071 steps")
    else:
        check(a["geometry_exact"] and a["prefill_matches"]==[True]*((count+31)//32),"geometry")
    check(len(set(proof["pids"]))==4 and proof["input_checks"]==proof["output_checks"]>0
          and proof["mixed_events"]>0 and proof["scored_case_attribution"] is False,"numerics")
    return dict(profile=k,index=i,ordinal=CASES[k,i],rows=count,ids=x["tokens"],changed=count-b["exact"],
                checks_each=proof["input_checks"],direct=proof["direct_calls"],owner=x["owner"])


def inspect(l,v,n):
    check(n in (0,1,2) and digest(v/"review-mmlu.json")==FINAL,"scope")
    ref=read(v/"review-mmlu.json")["profiles"]
    job=l/"tw225-control.0NchBVPe"
    check(digest(job/"launch.sha256")==PIN and read(job/"identity.json")==read(l/"tw225-claim.json"),"job")
    sp.run(["sha256sum","--quiet","-c","launch.sha256"],cwd=job,check=True)
    if n==2:
        check(read(job/"terminal.json")==dict(formal=False,lossless=False) and
              not (job/"failure.json").exists(),"closure")
    rows=[]
    for k,i in CASES:
        if i==17:
            if k not in [32,64][:n]:
                continue
            root=l.parent/"continuation-7d-20261217T090302Z/hypic-c16-v030.ij5eJbRr"
            path=job/f"audit{k}.json"
            pin=digest(path)
            raw=sp.check_output([sys.executable,"-B",str(job/"control225.py"),"audit",PIN,str(k)],
                                cwd=root/HOMES[k],timeout=300)
            check(sha256(raw).hexdigest()==digest(path)==pin,"recheck")
        else:
            if i==71:
                path=l.parent/"continuation-48h-20261224T090302Z.xcQBvQAK/tw198-control.OPV0bzLC/audit198.json"
            else:
                path=l/("tw210-control.xdbImUEr" if i==14 else "tw208-control.iDtjKxOW")/f"audit{k}-{i}.json"
            pin=OLD[k,i]
            check(digest(path)==pin,"prior witness")
        profile=ref[str(k)]
        check(profile["indices"]==list(STAGES) and
              sorted(o for (p,_),o in CASES.items() if p==k)==sorted(profile["frozen"]["lost"]),"loss set")
        receipt=profile["receipts"][profile["indices"].index(i)]
        if i>=116:
            folder=l/"tw195-resume.4gXHL2fW"
            result=folder/f"q{k}-{i}.result.json"
            meta=read(result)
            check(meta["receipt"]==receipt==digest(folder/str(k)/f"part-{i}/results.sha256")
                  and meta["index"]==i and meta["profile"]==k and meta["version"]=="0.2.0","bridge")
            receipt=digest(result)
        row=one(k,i,read(path),receipt)
        rows.append(dict(row,audit=pin))
    check(len(set(x["owner"] for x in rows))==len(rows)==5+n,"coverage")
    return dict(results=rows,total=len(rows),controlled_only=True,free_lossless=False,accepted=False)


if __name__=="__main__":
    print(json.dumps(inspect(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3])),sort_keys=True))
