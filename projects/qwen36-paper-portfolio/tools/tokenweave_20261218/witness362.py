"""First prefix absent in all three A runs, tested on pre-existing natural-capacity controls.

One request's presence is not a service-level proof. Never construct a mixed
sample, change an acceptance score, or emit prompt/answer IDs.
"""
from collections import Counter
import json
from pathlib import Path
import sys

import holdout343 as h
import native176 as n
from positions176 import locate
from q64_audit import check, closed, digest, read

FREE = ("bound235","ingress230","split234","wire268")
CONTROL = ("ctrl248-64","ctrl284-r1","ctrl284-r2","ctrl284-r3","ctrl345-q64")
SEEN = ("pool224-r3",)


def missing(a,b):
    """First position at which no native has the same *whole* prefix."""
    check(len(a)==3 and b and all(len(x)==len(b) for x in a), "native triple")
    survivors = list(a)
    for j,value in enumerate(b):
        survivors = [x for x in survivors if x[j]==value]
        if not survivors:
            return j+1
    return None


def support(a,b,peers):
    pos = missing(a,b)
    if pos is None:
        return None
    check(peers and all(len(x)==len(b) for x in peers), "peer widths")
    full = any(x==b for x in peers)
    prefix = any(x[:pos]==b[:pos] for x in peers)
    return dict(pos=pos,stable=len({tuple(x) for x in a})==1,
                stable_through=len({tuple(x[:pos]) for x in a})==1,
                source="full" if full else "prefix_only" if prefix else "absent")


def matched_prefix(x,y):
    check(len(x)==len(y)>0, "unequal lengths")
    return next((i for i,(l,r) in enumerate(zip(x,y)) if l!=r),len(x))


def normalized(spec):
    args = list(spec["argv"])
    check(args.count("--port")==1 and not any(
        flag.replace("_","-").split("=")[0]==n.OPTION for flag in args),"capacity or port")
    j = args.index("--port")+1
    check(args[j]==str(spec["port"]), "bound service port")
    args[j] = "PORT"
    return args


def peers(e, formal):
    path = e/formal["pairs"][0][0]["owner"]/"native/ENTRY_PLAN.json"
    baseline = read(path)
    slot = baseline["slot"]
    sources = {}
    groups = {}
    for kind, labels in (("free",FREE),("diagnostic",CONTROL),("holdout",SEEN)):
        found = []
        for label in labels:
            arms = ("a1","a2") if kind=="free" else (None,)
            for arm in arms:
                pattern = f"tw-{label}-64-{arm}-*.*" if arm else f"tw-{label}.*"
                owner, = e.glob(pattern)
                check(owner.resolve(strict=True)==owner and owner.name not in sources, "owner")
                closed(owner)
                root = owner/"native"
                spec = read(root/"ENTRY_PLAN.json")
                expected = "DIAGNOSTIC_TREE" if arm else "CONTROL_TREE"
                tree = h.run162.tree(root)
                log = owner/"stdout.log"
                check((owner/"SHA256SUMS").read_text().splitlines().count(digest(log)+"  stdout.log")==1 and
                      log.read_text().splitlines().count(expected+" "+tree)==1 and
                      normalized(spec)==normalized(baseline) and n.capacity(root,64)==924, "service")
                if arm:
                    check(spec["slot"]["arm"]=="A" and not spec["slot"]["plugin_env"]
                          and spec["slot"]["common"]==slot["common"] and
                          spec["environment_sha"]==baseline["environment_sha"], "native")
                else:
                    check(spec["intent"]=="controlled-native-enqueue" and spec["arm"]=="native"
                          and spec["common"]==slot["common"] and spec["base_env"]==baseline["environment_sha"]
                          and spec["plugin_env"]["VLLM_PLUGINS"].endswith(",q38_wave")
                          and "q38_weave" not in spec["plugin_env"]["VLLM_PLUGINS"], "control")
                sources[owner.name] = tree
                packet = h.o.packets(root,64,digest(root/"client/CLIENT_RESULT.json"))
                packet["origin"] = label+("-"+arm if arm else "")
                found.append(packet)
        groups[kind] = found
    return groups,n.tag(sources)


def evaluate(e):
    a,b,c,_ = h.all_streams(e,64)
    src = e/"tw202-pairs.byqoKWRE/report64.json"
    check(digest(src)==h.PINS[64], "formal report")
    groups, seal = peers(e,read(src))
    peers_all = groups["free"]+groups["diagnostic"]
    reserve, = groups["holdout"]
    for service in a+b+c+peers_all+[reserve]:
        h.o.compare(a[0],service)
        check(all(service["rows"][k]["cached"]==a[0]["rows"][k]["cached"]
                  for k in h.o.fc.KEYS), "cache drift")
    out = []
    for i, candidate in enumerate(b,1):
        check(not any(p["order"]==candidate["order"] for p in peers_all) and
              (reserve["order"]==candidate["order"])==(i==3),"holdout")
        groups_seen = {"other_free":groups["free"],"all_other":peers_all}
        if i==3:
            groups_seen["with_D3"] = peers_all+[reserve]
        details = {}
        for label, peers_for_check in groups_seen.items():
            counts, early, stable = Counter(), Counter(), []
            for key in h.KEYS:
                get = lambda r:r["rows"][key]["ids"]
                result = support(list(map(get,a)),get(candidate),list(map(get,peers_for_check)))
                if not result:
                    continue
                tag = result["source"]
                counts[tag] += 1
                early[tag] += int(result["stable_through"])
                if result["stable"]:
                    pos = result["pos"]
                    overlap = {r["origin"]:matched_prefix(get(r),get(candidate)) for r in peers_for_check}
                    stable.append(dict(key=key,position=result["pos"],source=tag,
                                       location=locate(candidate,key,pos),
                                       matched_tokens_from_start=overlap,
                                       locations={r["origin"]:locate(r,key,pos) for r in peers_for_check
                                                  if overlap[r["origin"]] >= pos}))
            details[label] = dict(counts=counts,stable_through=early,stable=stable)
        out.append(dict(round=i,groups=details))
    check(sum(sum(r["groups"]["all_other"]["counts"].values()) for r in out)==75 and
          sum(len(r["groups"]["all_other"]["stable"]) for r in out)==1,
          "S227 counts")
    return dict(deployment=64,release=h.WHEEL,reference=h.PINS[64],trees=seal,
                free_controls=len(groups["free"]),controlled=len(groups["diagnostic"]),
                holdout=1,rounds=out,formal=False,new_inference=False)


if __name__=="__main__":
    print(json.dumps(evaluate(Path(sys.argv[1])),sort_keys=True,allow_nan=False))
