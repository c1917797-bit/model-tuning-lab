"""First-emission diagnostics across unsorted services and historical witnesses.

Group by observed prefill shape and row only, never by the winner. An equal
layout is not a cache witness. A first-output flip precedes draft acceptance.
"""
from collections import Counter
import argparse
import json
from pathlib import Path
import first22 as entry
import first22_probe as probe
import period21
import initial21
from q64_audit import check, digest, read

KEYS=period21.fc.KEYS


def profile(a,b,x,y):
    categories={}
    for i,k in enumerate(KEYS[2:],2):
        u,w=x["records"][k],y["records"][k]
        ids=a["rows"][i]["ids"],b["rows"][i]["ids"]
        check(u["request"]==w["request"] and len(ids[0])==len(ids[1])==512 and
              (ids[0][0]==ids[1][0])==(u["choice"]==w["choice"]),"prefix or SSE")
        same=[u["history"]==w["history"],
              [p[:2] for p in u["history"]]==[p[:2] for p in w["history"]],
              u["history"][-1]==w["history"][-1] and u["shape"]==w["shape"] and u["flat"]==w["flat"]]
        def add(group):
            c=categories.setdefault(group,Counter())
            c.update(dict(total=1,hidden_diff=int(u["hidden"]!=w["hidden"]),
                 logits_diff=int(u["logits"]!=w["logits"]),first_diff=int(u["choice"]!=w["choice"]),
                 full_diff=int(ids[0]!=ids[1])))
        add("all")
        for bit,name in zip(same,("history","chunk","last_row_and_shape")):
            add(name+("_same" if bit else "_different"))
        add("same_logits" if u["logits"]==w["logits"] else "different_logits")
        add("same_hidden" if u["hidden"]==w["hidden"] else "different_hidden")
    check(categories["all"]["total"]==32,"scope")
    return categories


def reference(folder):
    path=folder/"tw21-period.json"
    check(digest(path)==initial21.PERIOD,"reference digest")
    prior=read(path)["q64"]
    data={k:period21.load(folder.parent.parent/v,65536) for k,v in prior["paths"].items()}
    for k,v in data.items():
        check(period21.fc.sha("".join(r["sse"] for r in v).encode())==
              prior["sse_set_sha256"][k],"SSE drift")
    return data


def matched(ref,x,y,extra):
    rows=dict(ref,new_A=x,new_B=y)
    keys=sorted(set(extra)|{"request-01","request-04"})
    result={}
    for key in keys:
        i=KEYS.index(key)
        check(i>=2 and len({(v[i]["request"],v[i]["cached"]) for v in rows.values()})==1,
              "different request")
        by_first={}
        for name,v in rows.items():
            by_first.setdefault(v[i]["ids"][0],[]).append(name)
        result[key]=sorted(sorted(group) for group in by_first.values())
    return result


def main():
    arg=argparse.ArgumentParser(description=__doc__)
    for name in ("helpers","frozen","a","b","report"):
        arg.add_argument("--"+name,type=Path,required=True)
    opt=arg.parse_args()
    ctx=entry.setup(opt.helpers.resolve(strict=True),opt.frozen.resolve(strict=True))
    a,x=entry.inspect(ctx,opt.a.resolve(strict=True),"Aobs")
    b,y=entry.inspect(ctx,opt.b.resolve(strict=True),"Bobs")
    prior=read(opt.report)
    out=probe.compare(x,y)
    check(prior["initial"]==json.loads(json.dumps(out)) and
          all(prior[role]==json.loads(json.dumps(arm["summary"]))
              for role,arm in (("Aobs",a),("Bobs",b))),"observations changed")
    strata=profile(a,b,x,y)
    check(strata["all"]["full_diff"]==32-prior["full"]["measured_exact"] and
          strata["all"]["first_diff"]==len(out["first_mismatch_keys"]),"counts")
    groups=matched(reference(Path(__file__).resolve().parent),a["rows"],b["rows"],
                   out["first_mismatch_keys"])
    print(json.dumps(dict(strata=strata,first_output_groups=groups,formal=False,
                          source_sha256=digest(opt.report),causal=False),sort_keys=True))


if __name__=="__main__":
    main()
