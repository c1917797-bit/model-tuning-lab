"""Audit only immutable S211 observations and historical native repeats."""
from collections import Counter
import json
from pathlib import Path
import subprocess as sp
import sys
from q64_audit import check,read,digest
from loss208 import sample
from review200 import OLD,catalog187,supplement

V_PIN="8abf6d5a416309a372191dfa96866a6d82d26f52c23e8554e8897e022c223a6b"
NATIVE={32:"012610dc8e63a021281274b181b56b5cabf3ecb1cbb6bfe75b94d2750cf9669e",
        64:"b806ecc04a5233e37d1f74405fc0db1203fdaf3558aaa1347165817429b0663f"}


def fixed_streams(doc):
    # For one repeated request, zero, one or three pairs can agree, never two.
    keys=("A1-A2","A1-A3","A2-A3")
    changes=[]
    for key in keys:
        pair=doc["comparisons"][key]
        ids={e["key"] for e in pair["changes"]}
        check(len(ids)==len(pair["changes"])==32-pair["exact"],"incomplete comparisons")
        changes.append(ids)
    union=set.union(*changes)
    check(union==set(doc["per_request"]["variable_native"]) and len(union)<=32,"native order")
    counts=Counter(sum(j in subset for subset in changes) for j in union)
    check(set(counts)<={2,3},"non-transitive equality")
    stable=32-len(union)
    return dict(one=stable,two=counts[2],three=counts[3],
                max_exact_if_fixed=stable*3+counts[2]*2+counts[3],observed=96)


def inspect(l,v):
    job=l/"tw211-burst.2ZaRLL1N"
    check(digest(job/"launch.sha256")==V_PIN and
          read(job/"terminal.json")==dict(formal=False,lossless=False),"S211 closure")
    z=l/"tw200-fill.Sf0MITCl"
    orig=z.parent.parent/OLD/catalog187.JOB
    mapping=read(l/"tw195-resume.4gXHL2fW/map.json")
    check(catalog187.packet_digest(mapping)==catalog187.EXPECTED,"map")
    out={}
    for k,home in ((32,"tw151-q32.5V4GBBzv"),(64,"tw142-queue.utN3uESI")):
        path=v/f"review-{k}.json"
        check(digest(path)==NATIVE[k],"native archive")
        limit=fixed_streams(read(path))
        prior=supplement(z,orig,mapping,k,17)
        cwd=l.parent/"continuation-7d-20261217T090302Z/hypic-c16-v030.ij5eJbRr"/home
        raw=sp.check_output([sys.executable,"-B",str(job/"trial211.py"),"audit",V_PIN,str(k)],
                            cwd=cwd,timeout=300)
        audit=job/f"audit{k}.json"
        check(raw==audit.read_bytes(),"response replay")
        record=json.loads(raw)
        check(record["reference"]==prior["receipt"] and record["profile"]==k and
              record["launch"]==V_PIN,"trial")
        baseline=set(prior["different_ids"])
        now=set(record["versus_AB"][0]["different"])
        native=sample(orig,k,17,"A",2122)[0]
        candidate=sample(z,k,17,"B",2122)[0]
        folder=l/record["owner"]/"candidate/batch-02091"
        case=read(folder/"RESPONSE.json")["choices"][31]
        check(case["index"]==31 and case["finish_reason"]=="stop" and
              case["token_ids"]==native and native!=candidate and 2122 in baseline-now,"2122")
        out[k]=dict(digest=digest(audit),removed=len(baseline-now),new=len(now-baseline),
                    unresolved=len(now&baseline),lengths=[len(native),len(candidate),len(case["token_ids"])],
                    exact=record["versus_AB"][0]["exact"],native_repeats=limit)
    return dict(deployments=out,accepted=False)


if __name__=="__main__":
    print(json.dumps(inspect(*map(Path,sys.argv[1:])),sort_keys=True,allow_nan=False))
