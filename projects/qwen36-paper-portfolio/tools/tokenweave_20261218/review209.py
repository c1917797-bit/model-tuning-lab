"""Recheck a closed prefix of S209 against the original native wire evidence."""
from hashlib import sha256
from pathlib import Path
import json
import subprocess as sp
import sys
from q64_audit import check,read,digest

LAUNCH="ef553f7137db66527c986a39e869dc516ebb7a143ebc3e8cd546e5ff3fc1e2df"
WHEEL="044e89aa4dc2560a439ba56ce3a42407fe512e59d096008b9c1d5e8c37f1792f"
ORDER=[(k,i) for i in [11,12,*range(11)] for k in (32,64)]
HOMES={32:"tw151-q32.5V4GBBzv",64:"tw142-queue.utN3uESI"}


def combine(rows):
    check(len(rows)<=len(ORDER),"length")
    groups={}
    owners=set()
    for (k,i),x in zip(ORDER,rows):
        b=x["binding"]
        p=x["proof"]
        name="HumanEval" if i>=11 else "GSM8K"
        count={10:39,12:36}.get(i,128)
        check((b["profile"],b["index"],b["task"],b["count"])==(k,i,name,count)
              and b["wheel"]==WHEEL and b["owner"]!=x["owner"] and
              x["owner"].startswith(f"tw209-q{k}-{i:03d}b-"),"order or release")
        check(x["exact"]==count and 0<=x["correct"]<=count and count<=x["tokens"]<=2048*count
              and x["same_answers_reuse_frozen_verdict"] is True and not x["formal"],"coverage")
        check(len(set(p["pids"]))==4 and p["resident"]==(692 if k==64 else 0)
              and p["mixed_events"]==p["direct_calls"]==0,"workers")
        owners.update((b["owner"],x["owner"]))
        result=groups.setdefault(str(k),{}).setdefault(name,dict(count=0,correct=0,tokens=0,exact=0))
        result["count"]+=count
        for field in ("correct","tokens","exact"):
            result[field]+=x[field]
    check(len(owners)==2*len(rows),"duplicate owner")
    return dict(collected=len(rows),groups=groups,all_serial_pairs=len(rows)==len(ORDER),
                formal=False,mixed_verified=False,delivery_accepted=False)


def inspect(job,n):
    check(0<n<=len(ORDER) and job.resolve(strict=True)==job and
          job.name=="tw209-serial.TRU5Lrmx" and digest(job/"launch.sha256")==LAUNCH,"job")
    sp.run(["sha256sum","--quiet","-c","launch.sha256"],cwd=job,check=True)
    check(read(job/"identity.json")==read(job.parent/"tw209-claim.json"),"controller")
    d=job.parent.parent/"continuation-7d-20261217T090302Z/hypic-c16-v030.ij5eJbRr"
    rows=[]
    for k,i in ORDER[:n]:
        path=job/f"audit{k}-{i}.json"
        before=digest(path)
        raw=sp.check_output([sys.executable,"-B",str(job/"serial209.py"),"audit",LAUNCH,str(k),str(i)],
                            cwd=d/HOMES[k],timeout=420)
        check(sha256(raw).hexdigest()==digest(path)==before,"replay mismatch")
        rows.append(json.loads(raw))
    result=combine(rows)
    if result["all_serial_pairs"]:
        check(read(job/"terminal.json")==dict(formal=False,reason="serial-collected-review-required")
              and not (job/"failure.json").exists(),"closure")
    return result


if __name__=="__main__":
    print(json.dumps(inspect(Path(sys.argv[1]),int(sys.argv[2])),sort_keys=True,allow_nan=False))
