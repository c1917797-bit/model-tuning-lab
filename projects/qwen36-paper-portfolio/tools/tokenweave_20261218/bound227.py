"""What can a fixed sequence per prompt match on three free rounds? Offline only."""
from collections import Counter
import json
from pathlib import Path
import sys
import free_compare as fc
from recipe222 import PINS,check,digest,read


CONTROLS={
    32: ("tw202-pairs.control205.VESUBaY1",[
        ("ctrl205-r1","f1fb0c2c76f5803ef44f0b67ff41c7b07760995a2b2b0a5a75def6f9d0d849fd"),
        ("ctrl205-r2","89312f7e5cb5737377920975022517a82144720333ef56855223c5777a544aac"),
        ("ctrl205-r3","98b98db11b6f81f5061ea99148547bb9a48d2bca9e8537beb5cac7ebef3770d6"),
    ]),
    64: ("tw202-pairs.control207.vjNGAcT1",[
        ("ctrl207-r1","63c0feaac42a2416a03a58f3d37ad8d19f87d8e0aac7d903b08deade183a782a"),
        ("ctrl207-r2","16d576a247104abb619a6189a8b26c8dbb2efa3b32bbcf18c2167518832374f1"),
        ("ctrl207-r3","b5bd924ba207b2fae876e7a3ee2dab7b327668db0a76bfc7d087dd057d3ecad8"),
    ]),
}


def classify(a,b):
    check(len(a)==len(b)==3 and len(set(map(len,a+b)))==1 and len(a[0])>0,"triples")
    variants=Counter(a)
    mismatch=[i for i in range(3) if a[i]!=b[i]]
    return dict(native_variants=len(variants),candidate_variants=len(set(b)),
                min_fixed_misses=3-max(variants.values()),paired_misses=len(mismatch),
                outside_native=sum(x not in variants for x in b),
                stable_misses=len(mismatch) if len(variants)==1 else 0,
                stable_first=[next(i for i,(l,r) in enumerate(zip(a[j],b[j],strict=True),1)
                                   if l!=r) for j in mismatch] if len(variants)==1 else [])


def profile(e,k):
    src=e/"tw202-pairs.byqoKWRE"/f"report{k}.json"
    check(digest(src)==PINS[k],"formal evidence")
    z=read(src)
    inputs=None
    seen=set()
    trials=[]
    controls=[]
    for i,(pair,ref) in enumerate(zip(z["pairs"],z["free_schedule"],strict=True),1):
        arms=[]
        for run,role in zip(pair,("native","candidate"),strict=True):
            owner=run["owner"]
            check(run["round"]==i and Path(owner).name==owner and owner not in seen,"owner")
            seen.add(owner)
            c=e/owner/role/"client"
            check(digest(c/"CLIENT_RESULT.json")==run["client_sha256"],"transport")
            x=read(c/"CLIENT_RESULT.json")
            check(x["concurrency"]==32 and not x["error"] and len(x["warmups"])==2,"BS32")
            rows=[fc.case(c/key,y,k*1024,key in fc.KEYS[2:]) for key,y in
                  zip(fc.KEYS,x["warmups"]+x["measured"],strict=True)]
            hashes=[r["request"] for r in rows]
            if inputs is None:
                inputs=hashes
            check(hashes==inputs and len({r["response"] for r in rows})==34,"identity")
            arms.append([tuple(r["ids"]) for r in rows[2:]])
        check(sum(x==y for x,y in zip(*arms,strict=True))==ref["measured_exact"],"free")
        folder,keys=CONTROLS[k]
        key,pin=keys[i-1]
        audit=e/folder/(key+".audit.json")
        check(digest(audit)==pin,"C pin")
        rec=read(audit)
        check(rec["formal_report"]==PINS[k] and not rec["formal"] and rec["profile"]==k and
              rec["key"]==key and rec["owner"] not in seen and rec["three"]["response_control_exact"]
              and rec["blocks"]==(None if k==32 else 892),"C link")
        seen.add(rec["owner"])
        h=e/rec["owner"]/"native"/"client"
        check(digest(h/"CLIENT_RESULT.json")==rec["client"],"C transport")
        raw=read(h/"CLIENT_RESULT.json")
        crows=[fc.case(h/key,y,k*1024,key in fc.KEYS[2:]) for key,y in
               zip(fc.KEYS,raw["warmups"]+raw["measured"],strict=True)]
        check([r["request"] for r in crows]==inputs and len({r["response"] for r in crows})==34,
              "C input")
        controls.append([tuple(x["ids"]) for x in crows[2:]])
        check(controls[-1]==arms[1],"C full token mismatch")
        trials.append(arms)
    check(len(trials)==3,"rounds")
    rows=[classify(*[[t[arm][j] for t in trials] for arm in (0,1)]) for j in range(32)]
    counts={f:sum(x[f] for x in rows) for f in
            ("min_fixed_misses","paired_misses","outside_native","stable_misses")}
    variants={f:dict(Counter(x[f] for x in rows)) for f in ("native_variants","candidate_variants")}
    return dict(**counts,**variants,control_equal=32*len(controls),stable_cases={i:x["stable_first"] for i,x in enumerate(rows)
                                                  if x["stable_first"]})


if __name__=="__main__":
    print(json.dumps({k:profile(Path(sys.argv[1]),k) for k in PINS},sort_keys=True))
