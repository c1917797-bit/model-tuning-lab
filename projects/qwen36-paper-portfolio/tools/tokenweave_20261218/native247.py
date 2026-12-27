"""Compare S244 with all three sealed native services. No service startup or raw export."""
import itertools
import json
from pathlib import Path
import statistics
import sys
import queue202 as q
from queue202 import check,digest,score,runner,read
from order174 import compare,packets


def summarize(original,current):
    row=compare(original,current)
    changed=row["different"]
    same_rank_delta=sum(x["http_ranks"][0]==x["http_ranks"][1] for x in changed)
    return dict(matched=row["matched"],same_first_rank=row["same_http_rank"],
                same_first_rank_different=same_rank_delta,steps=row["steps"],
                first_rank_difference=row["first_http_rank_delta"],
                first_frame_difference=row["first_geometry_delta"],
                first_token_diff=sum(x["position"]==1 for x in changed),
                median_first_diff=statistics.median(x["position"] for x in changed) if changed else None)


def assess():
    check(Path.cwd()==q.HERE,"frozen source job")
    q.guard("8f10598920f0bf346cca573f34c2b9045620d8bc29028e54df3954c8d74b9a24")
    saved=q.HERE/"report64.json"
    check(digest(saved)=="6010c1af44e6a98e7e42869cda0d5c3e43b3253bbbd03aa0a824f6883e3c5f6c","A archive")
    t=score.context(q.D,64)
    t.unified=True
    p=q.PROOFS[64]
    plan=runner.client.qualification(t,q.PLAN,q.Q/"proof64.json",p)
    streams={}
    for i,group in enumerate(read(saved)["pairs"],1):
        slot,=[s for s in plan["slots"] if s["key"]==f"q64-r{i}-a"]
        a,_=runner.inspect(t,plan,slot,q.owner(slot["key"]),p)
        check(a==next(r for r in group if r["arm"]=="A"),"A audit")
        streams["A"+str(i)]=packets(q.E/a["owner"]/"native",64,a["client_sha256"])
    check(len(streams)==3,"rounds")
    source=q.E/"tw202-pairs.threads244.uM9aTopH/result.json"
    check(digest(source)=="349c2cdc540804d846601a4d46d79125c1f10efa8342865e22da598c94cc8b96","B archive")
    b=read(source)
    root=q.E/b["owner"]/"candidate"
    check(runner.tree(root)==b["tree"],"B tree")
    streams["B"]=packets(root,64,b["client"])
    check(compare(streams["A1"],streams["B"])==b["vs_a"],"B audit")
    pairs={x+"_"+y:summarize(streams[x],streams[y]) for x,y in itertools.combinations(streams,2)}
    stable=[]
    for key in streams["B"]["order"]:
        ids=[s["rows"][key]["ids"] for s in streams.values()]
        if ids[0]==ids[1]==ids[2]:
            stable.append(dict(key=key,matched=ids[0]==ids[3]))
    return dict(pairs=pairs,stable=stable,formal=False,lossless=False,
                order_definition="first non-empty SSE token arrival at client")


if __name__=="__main__":
    print(json.dumps(assess(),sort_keys=True,allow_nan=False))
