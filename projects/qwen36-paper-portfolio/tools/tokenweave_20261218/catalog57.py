"""Bound mixed projection opportunities in the frozen full quality catalog.

Read only the target-host manifest and its hashed catalog. Simulated C32
packs retain source order within each shard. They are NOT an execution plan.
"""
from pathlib import Path
import json
import sys
import smoke57 as s

INDEX = "fa627b2d248e6ce499bdf6af32fc102840755a92e72d7789f61ae931b9ee363d"


def profile(stage, rows):
    s.need(rows and len(rows)==stage["count"], "size")
    n=stage["first_ordinal"]
    lengths=[]
    for i,r in enumerate(rows):
        s.need(r["ordinal"]==n+i and r["task"]==stage["task"]
               and type(r["prompt_tokens"]) is int and r["prompt_tokens"]>0,
               "order, task or length")
        lengths.append(r["prompt_tokens"])
    # Every mixed step has >=1 prefill and >=1 decode, so at least one
    # entire prompt must already be done. Ordinary MTP1 uses <=2 decode
    # rows per request. No reissued, recomputed or long-generation steps.
    caps=[]
    for i in range(0,len(lengths),32):
        group=lengths[i:i+32]
        # Removing the smallest prompt maximizes the remaining sum.
        # Add a deliberately loose 2*(count-1) to cover later steps too.
        caps.append(0 if len(group)==1 else sum(group)-min(group)+2*(len(group)-1))
    return caps


def scan(d):
    u=d.parent.parent/"qwen38-v030-quality-full-ready.ERGCUUjW"
    f=json.loads(s.pin(u/"FULL_QUALITY_READY.json",s.READY))
    c=f["catalog"]
    index=json.loads(s.pin(Path(c["path"]),c["sha256"]))
    plan=index["execution_plan"]
    s.need(plan["concurrency"]==1 and index["catalog_ref"]["sha256"]==INDEX,
           "frozen full contract")
    blob=s.pin(Path(index["catalog_ref"]["path"]),INDEX)
    cursor=0
    count=0
    groups={}
    for part in f["shards"]:
        s.need(cursor==part["catalog_byte_offset"] and count==part["first_ordinal"],"gap")
        size=part["catalog_byte_count"]
        rows=[json.loads(line) for line in blob[cursor:cursor+size].splitlines()]
        task=part["task"]
        g=groups.setdefault(task,dict(packs=0,below_7168=0,requests=0,peak_prompt=0))
        caps=profile(part,rows)
        g["packs"]+=len(caps)
        g["below_7168"]+=sum(c<7168 for c in caps)
        g["requests"]+=len(rows)
        g["peak_prompt"]=max(g["peak_prompt"],max(r["prompt_tokens"] for r in rows))
        cursor+=size
        count+=len(rows)
    s.need(cursor==len(blob) and {k:v["requests"] for k,v in groups.items()}==f["task_counts"]
           and set(groups)==set(s.SCORED),"catalog coverage")
    return dict(catalog=INDEX,full_concurrency=plan["concurrency"],cases=count,
                frozen_shards=len(f["shards"]),hypothetical_c32=groups,
                accuracy_evidence=False,actual_hits=None,formal=False)


if __name__=="__main__":
    print(json.dumps(scan(Path(sys.argv[1]).resolve(strict=True)),sort_keys=True))
