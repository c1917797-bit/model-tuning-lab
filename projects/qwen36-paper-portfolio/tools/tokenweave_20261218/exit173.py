"""Bound early retirement under one-token MTP drafts, without assuming request IDs.

The aggregate engine log does not reveal the request permutation. Test only the
hypothesis that each input contributes one unsplit prefill in its original order.
"""
from pathlib import Path
import json
import sys
from drift172 import require, trace, manifest, digest, JOB, difference


def feasible(steps, lengths, outputs):
    require(len(lengths)==len(outputs) and all(0<m<=2048 for m in outputs),"outputs")
    born=[]
    observations=[]
    retired=0
    for step,(n,rows,d,g) in enumerate(steps):
        if not n:
            break
        j=len(born)
        require(0<=j-d and d<=g<=2*d and j+n<=len(lengths),"activity")
        active_min=active_max=0
        for start,count in zip(born,outputs[:j],strict=True):
            age=step-start-1
            # One token at the end of prefill, at most two per later step.
            active_min+=int(count>1+2*age)
            active_max+=int(count>1+age)
        admitted=sum(lengths[j:j+n])==rows
        observations.append(dict(order_sum=admitted,required=d,
                                 possible=[active_min,active_max],retired=j-d,
                                 fits=admitted and active_min<=d<=active_max and j-d>=retired))
        retired=j-d
        born.extend([step]*n)
    require(len(born)==len(lengths),"preemptions or chunks")
    return dict(compatible=all(x["fits"] for x in observations),before_last=retired,steps=observations)


def extract(root,count,b):
    waves=trace(root,count,b)
    result=[]
    for profile,out,steps,h in waves:
        packet=root/f"batch-{profile['first']:05d}"
        prompts=json.loads((packet/"REQUEST.json").read_bytes())["prompt"]
        bounds=feasible(steps,list(map(len,prompts)),list(map(len,out)))
        result.append(dict(bounds=bounds,raw=profile))
    return result


def compare(rows):
    x,y=rows
    require(len(x)==len(y) and len(x)>0,"packet")
    data=[]
    for l,r in zip(x,y,strict=True):
        a,b=l["raw"],r["raw"]
        require(a["first"]==b["first"] and a["size"]==b["size"],"aligned inputs")
        pos=difference(a["prefill"],b["prefill"])
        data.append(dict(first=a["first"],n=a["size"],first_prefill_difference=pos,
                         count_compatible=all(z["bounds"]["compatible"] for z in [l,r]),
                         direct=b["mixed_direct_calls"],
                         eligible=b["projection_eligible"]))
    return data


def replay(base,k,index,proof):
    require(base.resolve(strict=True)==base and base.name==JOB,"job")
    pair=json.loads(proof.read_bytes())
    summary=pair["proof"]
    require(summary["profile"]==k and summary["index"]==index,"profile")
    owners=[x["owner"] for x in summary["clock"]]
    require(manifest(base/str(k)/f"part-{index:03d}",owners)==summary["receipt"],"receipt")
    records=[extract(base.parent/name/role,len(pair["waves"]),role=="candidate")
             for name,role in zip(owners,("native","candidate"),strict=True)]
    profiles=compare(records)
    for i,(tag,raw) in enumerate(zip(profiles,pair["waves"],strict=True)):
        for arm,values in zip("AB",records):
            require(json.loads(json.dumps(values[i]["raw"]))==raw[arm],"wave drift")
        tag["changed"]=len(raw["differences"])
        tag["first_token"]=sum(p==1 for _,p in raw["differences"])
        tag["retired"]=[z[i]["bounds"]["before_last"] for z in records]
        tag["same_iteration_counts"]=raw["first_step_difference"] is None
    return dict(profile=k,index=index,source=digest(proof),waves=profiles,
                not_an_order_proof=True,formal=False)


if __name__=="__main__":
    base,k,i,proof=sys.argv[1:]
    print(json.dumps(replay(Path(base),int(k),int(i),Path(proof)),sort_keys=True))
