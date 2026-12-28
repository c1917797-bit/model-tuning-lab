"""Read only. Compare one fixed output per request with three free native histories.

No voting to select, generate, store or serve outputs. Only count observed
multiplicities of whole answers. Nothing from this program goes into a service.
"""
from collections import Counter
import json
from pathlib import Path
import sys


def bound(histories):
    if len(histories)!=3 or len(set(map(len,histories)))!=1 or not histories[0]:
        raise ValueError("three nonempty histories required")
    counts=Counter(len(set(row)) for row in zip(*histories,strict=True))
    same,two,three=(counts[k] for k in (1,2,3))
    return dict(unanimous=same,two_sequences=two,three_sequences=three,
                pairwise_equal=3*same+two,max_matches_one_fixed_per_input=3*same+2*two+three,
                denominator=3*len(histories[0]))


def vs_three(histories,answers):
    out=bound(histories)
    same=novel=0
    for *row,y in zip(*histories,answers,strict=True):
        same+=int(len(set(row))==1 and y==row[0])
        novel+=int(y not in row)
    aligned=[sum(x==y for x,y in zip(stream,answers,strict=True)) for stream in histories]
    if sum(aligned)>out["max_matches_one_fixed_per_input"]:
        raise ValueError("bound violation")
    return dict(matches_by_round=aligned,unanimous_matched=same,outside_three=novel)


def report(root,k,arms):
    sys.path.insert(0,str(root/"stable367"))
    import stable366 as j
    r=j.base.load()
    read,require=r.read,j.require
    order=r.n.order174
    keys=order.fc.KEYS[2:]
    def ids(s):
        values=[tuple(s["rows"][key]["ids"]) for key in keys]
        require(len(values)==32 and all(len(a)==512 for a in values),"sequence length")
        return values
    native=[j.frozen(r,k,i) for i in (1,2,3)]
    history=list(map(ids,native))
    result=dict(profile=k,native=bound(history),candidate=[],formal=False)
    require(result["native"]["pairwise_equal"]==sum(
        order.compare(native[i],native[m])["matched"] for i,m in ((0,1),(1,2),(0,2))),"native pairs")
    require(result["native"]["pairwise_equal"]=={32:67,64:16}[k],"prior evidence")
    previous=None
    for i in range(1,arms+1):
        audit=root/"stable367"/f"q{k}-b{i}.json"
        a=read(audit)
        path=root/a["owner"]/"candidate"
        require(a==read(audit.with_suffix(".readback")) and path.resolve(strict=True)==path and
                path.parent.parent==root and a["wheel"]==j.SHA and a["profile"]==k and
                a["owner"].startswith(j.label(k,i,j.digest(audit.parent/"launch.sha256"))+".") and
                read(path.parent/"exit_code")==0 and r.q.runner.tree(path)==a["tree"],"candidate")
        stream=order.packets(path,k,a["client"])
        y=ids(stream)
        require(order.compare(native[i-1],stream)==a["independent_native"],"vs A")
        info=vs_three(history,y)
        info.update(owner=a["owner"],audit_sha256=j.digest(audit),scheduler=a["scheduler"],
                    worker_pids=a["worker_pids"],tree=a["tree"],client=a["client"],
                    full=a["full_admission"],ordered=a["http_matches_expected"],blocks=a["blocks"],
                    calls=a["direct_calls"],steps=len(stream["frames"]),diagnostic=a["diagnostic_metrics"])
        result["candidate"].append(info)
        if previous is not None:
            v=r.n.outcome(previous,stream)
            require(v==a["self"],"self audit")
            info["self"]=dict(same_widths=v["same_packet_widths"],same_frames=v["same_frames"],
                              exact=v["comparison"]["matched"],same_rank=v["comparison"]["same_http_rank"],
                              equal_positions=sum(x==y for left,right in zip(ids(previous),y,strict=True)
                                                  for x,y in zip(left,right,strict=True)))
        previous=stream
    return result


if __name__=="__main__":
    root,k,arms=sys.argv[1:]
    if int(k) not in (32,64) or int(arms) not in (0,1,2):
        raise SystemExit("profiles 32/64, closed arms 0/1/2")
    print(json.dumps(report(Path(root).resolve(strict=True),int(k),int(arms)),
                     sort_keys=True,allow_nan=False))
