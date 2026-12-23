"""Confirm C1 non-coverage against S38 deployment. Reject mixed/projection traces."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import cohort144 as cohort
from smoke57 import need, pin

NATIVE="aa3d73c16dbcc70a1618607e48e70631beab17cb9fdc2c37c6d550c1794d9a8c"
VTC="6d0f6a53b28918d5c0804369dfc947c5c854e3a8e401683d3b3ce33bb5a0188c"
LIVE="c4e35f336cbabc98eb58ef8f503f093b8ba85c97dea2c82abadbb1923fa5049d"


def headers(rows,i,pid,native=NATIVE):
    need(len(rows)==2,"expected exactly init and bound")
    head,bound=rows
    need(head["event"]=="init" and head["mode"]=="measure" and head["pid"]==pid
         and head["rank"]==head["logical"]==i and head["physical"]==i+2 and head["sha"]==VTC,
         "C1 worker identity")
    need(sha256(json.dumps(head["native"],sort_keys=True,separators=(",",":")).encode()).hexdigest()
         ==native, "runtime identity")
    need(bound==dict(event="bound",rank=i,layers=[j for j in range(64) if j%4!=3]),"GDN inventory")


def confirm(d,n):
    audit=cohort.audit(d,n,diagnose=True)
    y=d/cohort.QUEUE
    inventory=[]
    for i,rec in enumerate(audit["inventory"]):
        owner=d.parent/rec["B"]["owner"]
        root=owner/"candidate"
        cfg=cohort.read(root/"ENTRY_PLAN.json")
        need(cfg["plugin_hashes"]["vtc22.py"]==VTC and cfg["plugin_hashes"]["tw_live.py"]==LIVE
             and cfg["plugin_env"]["Q38_WEAVE_MODE"]=="measure"
             and rec["B"]["mixed"]==0 and cfg["concurrency"]==1, "wrong protocol")
        proof=cohort.read(y/(f"part-{i:03d}/B.score.json" if i else "first.json"))["proof"]
        pids=proof["pids"]
        need(len(set(pids))==4 and proof["visible_in_log"]==[True]*4 and proof["resident"]==692,
             "worker receipts")
        folder=root/"q38_weave"
        need(Path(cfg["plugin_env"]["Q38_WEAVE_DIR"])==folder, "output path")
        events=[]
        for rank,pid in enumerate(pids):
            projection=folder/f"rank-{rank}.jsonl"
            need(not projection.exists() and not projection.is_symlink(),"projection observed")
            path=folder/"vtc22"/f"vtc22-{rank}.jsonl"
            headers([json.loads(r) for r in path.read_bytes().splitlines()],rank,pid)
            events.append(cohort.digest(path))
        inventory.append(dict(owner=owner.name,rank_files=events,pids=pids,receipt=rec["receipt"]))
    return dict(pairs=n,serial_cases=audit["paired_cases"],resident_per_B=692,checked_rank_logs=n*4,
                mixed=0,vtc_events=0,projection_starts=0,inventory=inventory,formal=False,lossless=False)


if __name__=="__main__":
    print(json.dumps(confirm(Path(sys.argv[1]).resolve(strict=True),int(sys.argv[2])),
                     sort_keys=True,allow_nan=False))
