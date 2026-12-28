"""Read the closed Q64 controls, independent native free streams and candidate.
Only aggregate results leave yyp. Never reproduce or emit model output IDs.
"""
from pathlib import Path
import json
import sys

sys.path.insert(0,str(Path.cwd()))
import queue202 as q
import native176 as n
from positions176 import changes, locate
from q64_audit import digest, read, check, closed
import response179


FROZEN="6010c1af44e6a98e7e42869cda0d5c3e43b3253bbbd03aa0a824f6883e3c5f6c"
D3="12166aaef64f7c6cd534f70221f89ec44c7f301b49443a6b17b09b7ac4403a1d"


def load(root,item,role):
    owner=root/item["owner"]
    check(owner.parent==root and owner.resolve(strict=True)==owner,"owner")
    closed(owner)
    path=owner/role
    if "manifest" in item:
        check(digest(owner/"SHA256SUMS")==item["manifest"] and
              item["blocks"]==n.capacity(path,64)==924,"D capacity")
        client=item["client"]
    else:
        check(item["tree"]==q.runner.tree(path),"formal identity")
        client=item["receipt"]
    return n.order174.packets(path,64,client)


def report(root):
    folder=q.E/"tw202-pairs.byqoKWRE"
    check(digest(folder/"report64.json")==FROZEN,"formal pairs")
    pairs=read(folder/"report64.json")["pairs"]
    runs=[]
    for i,(left,right) in enumerate(pairs,1):
        a,b=load(q.E,left,"native"),load(q.E,right,"candidate")
        if i==3:
            audit=Path.cwd()/"audit.json"
            check(digest(audit)==D3,"prior D3")
            obj=read(audit)
            d=load(q.E,obj,"native")
            earlier=obj["three"]
        else:
            audit=root/"tw363"/f"r{i}.audit.json"
            item=read(audit)
            obj=item["audit"]
            check(item["round"]==i and obj["owner"].startswith(f"tw-natural363-r{i}-")
                  and not item["formal"] and read(root/"tw363"/f"d{i}.dispatch.log")==item,"new receipt")
            d=load(root,obj,"native")
            earlier=item["comparison"]["comparison"]
        summary=response179.compare(a,b,d)
        check(summary==earlier and obj["order"]["verified_native_enqueues"]==34 and
              obj["order"]["measured_waves"]==[32],"D binding")
        ch=changes(a,b)["changes"]
        ranks=n.order174.compare(a,b)["same_http_rank"]
        match_rank=sum(z["http_ranks"][0]==z["http_ranks"][1] for z in ch)
        first=min((z["position"] for z in ch),default=None)
        r17="request-17"
        first17=n.order174.difference(a["rows"][r17]["ids"],b["rows"][r17]["ids"])
        pos17=first17 or 1
        check17=dict(position=first17,B_equals_D=b["rows"][r17]["ids"]==d["rows"][r17]["ids"],
                     http_rank=[x["order"].index(r17)+1 for x in (a,b,d)],
                     location=[locate(x,r17,pos17) for x in (a,b,d)])
        runs.append(dict(round=i,receipt=digest(audit),owner=obj["owner"],client=obj["client"],
                         manifest=obj["manifest"],same_http_rank=ranks,changed_same_rank=match_rank,
                         changed_other_rank=len(ch)-match_rank,earliest_token_index=first,
                         independent=summary,request17=check17))
    return dict(rounds=runs,formal=FROZEN,free_exact=sum(x["independent"]["native_vs_release"] for x in runs),
                same_order_exact=sum(x["independent"]["release_vs_control"] for x in runs),
                matched_tokens=sum(x["independent"]["matched_tokens"] for x in runs),
                engine_layout_observed=False,new_performance_rounds=0)


if __name__=="__main__":
    print(json.dumps(report(Path(sys.argv[1]).resolve(strict=True)),sort_keys=True,allow_nan=False))
