"""Read the two sealed native probes. Never treat coverage as output equality."""
import argparse
from hashlib import sha256
import json
from pathlib import Path


def check(ok,why):
    if not ok:
        raise ValueError(why)


def read(work,tag):
    report=json.loads((work/"tw19wd"/f"tw26-{tag}-audit.json").read_bytes())
    point=report["dispatch"]["A"]
    check(report["repeat_complete"] and report["dispatch_binding_passed"] and
          point["device_bound"] and point["projection_complete"] and
          point["reductions_agree_across_ranks"] and point["geometry_match"] and
          (point["step"],point["slot"],point["row"],point["output"])==(823,11,22,479),
          "no full probe coverage")
    owner,=work.parent.glob(f"tw26-{tag}.*")
    check((owner/"exit_code").read_text().strip()=="0","owner")
    calls={}
    projections={}
    for rank in range(4):
        path=owner/"Aobs"/"q38_observe"/f"sample-{rank}.jsonl"
        raw=path.read_bytes()
        check(sha256(raw).hexdigest()==report["A_trace"]["trace_sha256"][path.name],"trace drift")
        frame=json.loads(raw.splitlines()[823])
        entry=frame["dispatch26"]
        check((frame["rank"],frame["step"])==(rank,823) and not entry["errors"] and
              len(entry["score_calls"])==16 and entry["context"]["mode"]=="NONE"
              and entry["stream_capture"] is False,"probe scope")
        layers=list(range(3,64,4))
        check(entry.get("fences26",[])==(layers if tag=="sa" else []) and
              [c["layer"] for c in entry["score_calls"]]==layers,"barrier or layer scope")
        for c in entry["score_calls"]:
            calls[rank,c["layer"]]=c
        for p in entry["projections"]:
            projections[rank,p["layer"],p["kind"]]=p
    check(len(calls)==64 and len(projections)==512,"rank coverage")
    return calls,projections,report["strict_A"]


def summary(calls):
    unstable=[]
    stable_geometry=[]
    for (rank,layer),c in calls.items():
        check((len(c["full"]),len(c["single"]),len(c["repeats"]))==(6,2,5),"missing samples")
        check([z["total"]!=0 for z in c["repeats"]]==[h!=c["full"][0] for h in c["full"][1:]]
              and (c["single_repeat"]["total"]!=0)==(len(set(c["single"]))>1)
              and (c["geometry"]["total"]!=0)==(c["target_pair"]!=c["single"][0]),"delta inconsistency")
        if len(set(c["full"]))>1 or len(set(c["single"]))>1:
            unstable.append(dict(rank=rank,layer=layer,unique_after_first=len(set(c["full"][1:])),
                                 unique_single=len(set(c["single"])),
                                 totals=[x["total"] for x in c["repeats"]],
                                 targets=[sum(x["target"]) for x in c["repeats"]],
                                 drafts=[sum(x["draft"]) for x in c["repeats"]]))
        elif c["geometry"]["total"]:
            stable_geometry.append(c["geometry"])
    return dict(observed=len(calls),unstable=unstable,stable=len(calls)-len(unstable),
                changing_geometry_on_stable=len(stable_geometry),
                target_elements=sum(sum(x["target"]) for x in stable_geometry),
                draft_elements=sum(sum(x["draft"]) for x in stable_geometry),
                differing_full_repeats=sum(x["total"]!=0 for c in calls.values() for x in c["repeats"]),
                differing_solo_repeats=sum(c["single_repeat"]["total"]!=0 for c in calls.values()))


def cross(a,b):
    ca,pa,old_a=a
    cb,pb,old_b=b
    check(ca.keys()==cb.keys() and pa.keys()==pb.keys(),"geometry")
    output={}
    for k in ca:
        x,y=ca[k],cb[k]
        output[k]=dict(query=x["query"]==y["query"],full=x["full"][0]==y["full"][0],
                       pair=x["target_pair"]==y["target_pair"],solo=x["single"]==y["single"],
                       later_full=x["full"][1:]==y["full"][1:])
    first=None
    for layer in range(64):
        for kind in ("o","down"):
            for name in ("input","local","after"):
                ranks=[i for i in range(4) if pa[i,layer,kind][name]!=pb[i,layer,kind][name]]
                if ranks and first is None:
                    first=dict(layer=layer,kind=kind,stage=name,ranks=ranks)
    return dict(ra=summary(ca),sa=summary(cb),matched_historical_control=[old_a,old_b],
                first_observed_projection_difference=first,
                layer19_rank3=output[3,19],same_query_pairs=sum(x["query"] for x in output.values()),
                diagnostic_only=True,causal_attribution=False)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work",type=Path)
    opt=cli.parse_args()
    print(json.dumps(cross(read(opt.work,"ra"),read(opt.work,"sa")),sort_keys=True))
