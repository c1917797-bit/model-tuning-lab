"""Audit one sealed MMLU part. Compare all four arms without selecting answers."""
from pathlib import Path
import json
import subprocess as sp
import sys
import wave183 as w
from q64_audit import check,read,digest
from drift172 import difference

LABELS=("32A","32B","64A","64B")


def compare(data):
    check(set(data)==set(LABELS),"coverage")
    pairs={}
    for j,left in enumerate(LABELS):
        for right in LABELS[j+1:]:
            p=w.paired(data[left],data[right])
            pairs[left+"-"+right]=dict(changed=p["changed"],count=p["count"],
                different_batches=[v["first"] for v in p["exceptions"] if v["changed"]],
                same_prefill=all(a==b for a,b in (v["prefill"] for v in p["exceptions"])),
                same_packet_step_counts=all(a==b for a,b in (v["steps"] for v in p["exceptions"])))
    cols=[data[v]["score"]["scored"] for v in LABELS]
    rows=list(zip(*cols,strict=True))
    changes=[]
    for group in rows:
        rec=group[0]
        if len({(a["last"],a["finish"],a["correct"],a["missing"]) for a in group})>1:
            changes.append(dict(ordinal=rec["ordinal"],length=[z["length"] for z in group],
                        same_as_32A=[z["ids"]==rec["ids"] for z in group],
                        last=[z["last"] for z in group],missing=[z["missing"] for z in group],
                        finish=[z["finish"] for z in group],correct=[z["correct"] for z in group]))
    return dict(order=LABELS,pairs=pairs,changes=changes,formal=False,lossless=False)


def audit(job,folder,index,sha32,sha64):
    dataset={}
    for k,pin in ((32,sha32),(64,sha64)):
        part=job/str(k)/f"part-{index:03d}"
        check(digest(part/"results.sha256")==pin,"manifest")
        sp.run(["sha256sum","--quiet","-c","results.sha256"],cwd=part,check=True)
        for a in "AB":
            item=w.load(job,folder,k,a,index)
            check(item["score"]["wheel"]==(None if a=="A" else
                  "044e89aa4dc2560a439ba56ce3a42407fe512e59d096008b9c1d5e8c37f1792f"),"wheel")
            dataset[str(k)+a]=item
    out=compare(dataset)
    out["sources"]={k:a["audit"] for k,a in dataset.items()}
    for change in out["changes"]:
        streams=[]
        for label in LABELS:
            item=dataset[label]
            g,=[x for x in item["groups"] if x["first"]<=change["ordinal"]<x["first"]+x["n"]]
            root=job.parent/item["score"]["owner"]/("native" if label.endswith("A") else "candidate")
            i=change["ordinal"]-g["first"]
            folder=root/("batch-%05d"%g["first"])
            response=folder/"RESPONSE.json"
            check(digest(response)==read(folder/"HTTP.json")["response"],"response")
            choice=read(response)["choices"][i]
            check(choice["index"]==i and len(choice["token_ids"])==change["length"][len(streams)],"choice")
            streams.append(choice["token_ids"])
        change["first_change_64"]=difference(*streams[2:])
        change["first_change_native"]=difference(streams[0],streams[2])
        check(change["same_as_32A"]==[x==streams[0] for x in streams],"token equality")
    return out


if __name__=="__main__":
    job,folder,index,x,y=sys.argv[1:]
    print(json.dumps(audit(Path(job),Path(folder),int(index),x,y),sort_keys=True))
