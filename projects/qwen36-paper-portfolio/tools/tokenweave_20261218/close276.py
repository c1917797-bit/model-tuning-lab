"""Validate a completed diagnostic receipt separately from in-flight snapshots."""
from pathlib import Path
import json
import sys
from audit273 import check,read
from control268 import eligible


def close(records):
    check(set(records)=={"268","270","272","275"},"jobs")
    arms={32:{},64:{}}
    qa={}
    owners=set()
    for stage,job in records.items():
        term=job["terminal"]
        if stage=="270":
            check(term is None and job["failure"]==
                  "69d6603f761f60560a10b8a9bfcb4928a651e825e672677e821f240b56892f8f","reopened")
        else:
            check(not job["failure"] and term and term["formal"] is False
                  and term["lossless"] is False,"pending or failed")
        for item in job["receipts"]:
            r=item["data"]
            check(r["owner"] not in owners and not r["formal"] and not r["lossless"],"owner")
            owners.add(r["owner"])
            if stage=="272":
                key=r["role"]
                check(key not in qa and r["full_steps"] and r["rows"]==r["exact"] and
                      not r["differences"] and r["changed"]==r["reproduced"] and
                      len(set(r["changed"]))==len(r["changed"]),"MMLU")
                qa[key]=(r["exact"],len(r["changed"]))
                continue
            k=r["profile"]
            arm=r["arm"]
            source="268" if k==64 or arm=="a1" else {"a2":"270","b1":"275"}[arm]
            check(stage==source and arm not in arms[k] and r["apc"]==(516096 if k==32 else 0)
                  and (arm=="b1")==bool(r["direct"]),"long arm")
            arms[k][arm]=r
    check(qa=={"64-116":(64,28),"64-17":(96,18)},"coverage")
    result={}
    for k,jobs in arms.items():
        check(set(jobs)<=set(("a1","a2","b1")) and "a1" in jobs and eligible(jobs["a1"]) and
              "a2" in jobs and ("b1" in jobs)==eligible(jobs["a2"]),"native gate")
        if k==32:
            check(jobs["a2"]["reference"]==jobs["b1"]["reference"] and
                  jobs["a2"]["reference"]["owner"]==jobs["a1"]["owner"],"fixed A1")
        result[k]={arm:dict(exact=r["comparison"]["matched"],stable=eligible(r))
                   for arm,r in jobs.items() if arm!="a1"}
    check(records["275"]["terminal"]["stable"]==result[32]["b1"]["stable"],"32K close")
    last=records["268"]["terminal"]["outcome"]["64"]
    check(last["arm"]==("b1" if "b1" in result[64] else "a2") and
          last["matched"]==result[64][last["arm"]]["exact"] and
          last["stable"]==result[64][last["arm"]]["stable"],"64K close")
    return dict(controlled=qa,transport=result,formal=False,lossless=False)


if __name__=="__main__":
    print(json.dumps(close(read(Path(sys.argv[1]))),sort_keys=True,allow_nan=False))
