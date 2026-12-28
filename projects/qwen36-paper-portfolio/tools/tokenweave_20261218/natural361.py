"""Reopen Q64 at the 0.2.0 release order with and without a KV override.

Run with Python 3.11 in the sealed S224 control directory via stdin. The two
missing controls stop at argv and plugin generation. No serving entry point,
clock creation, device query, lock, assumption that the HTTP order is true,
or generation from historical outputs.
"""
from pathlib import Path
import json
import sys
import tempfile
from unittest.mock import patch

import pool224 as p
from pool224 import check, digest, n, q, read, response179

LAUNCH = "1d817ce22478d1800fa16d537f58962337f8b423c4669e8267b99ba802d80c2d"
C_PINS = (
    "63c0feaac42a2416a03a58f3d37ad8d19f87d8e0aac7d903b08deade183a782a",
    "16d576a247104abb619a6189a8b26c8dbb2efa3b32bbcf18c2167518832374f1",
    "b5bd924ba207b2fae876e7a3ee2dab7b327668db0a76bfc7d087dd057d3ecad8")
D3 = "12166aaef64f7c6cd534f70221f89ec44c7f301b49443a6b17b09b7ac4403a1d"
BOUNDED = "5d3ce2aaf231b2331f7217e08669263e330fb88d5ee731c4df2e87e11438aa63"
REDUCED = "85f71fa761ee071cc312687796bf478603d3264e493201f1067331b9929591a4"


def binding(old, spec):
    def comparable(item):
        argv = list(item["argv"])
        check(argv.count("--port") == 1 and type(item["port"]) is int and
              1 <= item["port"] <= 65535, "port")
        pos = argv.index("--port")+1
        check(argv[pos] == str(item["port"]), "service port")
        argv[pos] = "PORT"
        return argv
    check(old["pool"] == 892 and spec["pool"] == 924 and
          old["argv"][-2:] == [n.OPTION, "892"] and comparable(spec) == comparable(old)[:-2]
          and p.natural(spec["argv"]+[n.OPTION, "924"]) == spec["argv"], "capacity only")
    for item in (old,spec):
        check(item["profile"] == 64 and item["arm"] == "native" and item["formal"] is False
              and item["plugin_env"]["VLLM_PLUGINS"].split(",")[-1] == "q38_wave"
              and "q38_weave" not in item["plugin_env"]["VLLM_PLUGINS"], "control only")
    check(all(old[name] == spec[name] for name in
              ("order_hash","common","source","plugins","base_env","intent")), "control identity")
    return dict(order=spec["order_hash"], source=spec["source"], reference_pool=892, pool=924,
                common=spec["common"], plugins=n.tag(spec["plugins"]), formal=False)


def classify(a,b,c,d):
    """Split the existing A/B differences by the measured independent D outcome.

    At each differing position compare the complete prefix through that ID as
    well as the entire completion. A changed schedule can affect the latter
    after the first difference, even when the first difference is reproduced.
    """
    ref = response179.compare(a,b,c)
    check(ref["response_control_exact"], "892 control did not reproduce B")
    test = response179.compare(a,b,d)
    check(test["same_observed_order"] and c["order"] == d["order"], "different order")
    counts = dict(same_as_B=0, back_to_A=0, third_sequence=0, newly_different=0,
                  prefix_same_as_B=0, prefix_same_as_A=0, prefix_neither=0)
    for k in b["order"]:
        x,y,z = [r["rows"][k]["ids"] for r in (a,b,d)]
        if x == y:
            counts["newly_different"] += int(x != z)
            continue
        j = next(i for i in range(len(x)) if x[i] != y[i])+1
        counts["same_as_B" if z == y else "back_to_A" if z == x else "third_sequence"] += 1
        counts["prefix_same_as_B" if z[:j] == y[:j] else "prefix_same_as_A"
               if z[:j] == x[:j] else "prefix_neither"] += 1
    check(counts["same_as_B"]+counts["back_to_A"]+counts["third_sequence"] == ref["changed"]
          and counts["prefix_same_as_B"]+counts["prefix_same_as_A"]+counts["prefix_neither"]
          == ref["changed"] and 32-test["release_vs_control"] == counts["back_to_A"]+
          counts["third_sequence"]+counts["newly_different"], "partition")
    return dict(counts=counts, comparison=test, native_capacity_exact=test["response_control_exact"],
                worker_state_proven=False, formal=False)


def observed(i):
    """Uses the old clock strictly as evidence of closed services."""
    check(type(i) is int and 1 <= i <= 3, "round")
    key, pin = f"ctrl207-r{i}", C_PINS[i-1]
    check(p.HERE == q.HERE == n.HERE == Path.cwd() and p.HERE.name == "tw202-pairs.pool224.acwT9HP5",
          "historical runner")
    with patch.multiple(p, OLD=key, AUDIT=pin):
        p.bind(LAUNCH)
    t,plan,a,s = p.pair(key)
    _,stamp = n.lease.bound(t.d.parent,q.E)
    c_rec = read(p.C/(key+".audit.json"))
    with patch.object(n,"label",lambda k:"tw-"+key):
        audit = n.audit(t,plan,p.CPIN,stamp,s)
    c_path = q.owner(key)/"native"
    old = read(c_path/"ENTRY_PLAN.json")
    c = n.order174.packets(c_path,64,audit["client"])
    b = s[3]
    three = response179.compare(a,b,c)
    check(n.tag(dict(audit,three=three,key=key,formal_report=p.REPORT)) == n.tag(c_rec)
          and three["response_control_exact"] and n.tag(old)==audit["entry"] and
          n.tag(s[1])==old["order_hash"] and old["source"]==s[0] and s[2]==audit["blocks"]==892
          and p.CAPACITY(q.owner(f"q64-r{i}-a")/"native",64)==924, "original control")
    return t,plan,a,(s[0],s[1],924,b,s[4]),old,c


def dry(i):
    t,plan,a,source,old,c = observed(i)
    # No historical owner or deadline can authorize a run. Rebuild only the
    # service arguments and the enqueue plugin, without any real MAIN stamp.
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp).resolve()/"native"
        path.mkdir()
        spec,_ = p.entry(t,plan,path,old["port"],"offline",{},(*source[:3],None,None),True)
        proof = binding(old,spec)
    out = dict(round=i, plan=proof, reference=C_PINS[i-1], changed=32-n.order174.compare(a,c)["matched"],
               observed_at_924=None, new_service=False)
    if i == 3:
        check(digest(p.HERE/"audit.json") == D3, "S224")
        rec = read(p.HERE/"audit.json")
        root = q.owner(p.KEY)/"native"
        check(rec["owner"] == root.parent.name and n.tag(read(root/"ENTRY_PLAN.json")) == rec["entry"]
              and binding(old,read(root/"ENTRY_PLAN.json"))==proof
              and p.CAPACITY(root,64)==924 and rec["order"]["verified_native_enqueues"]==34
              and rec["order"]["measured_waves"]==[32] and rec["order"]["complete_single_wave"]
              and rec["order"]["all_queued_in_dispatch_order"],"observed natural order")
        d = n.order174.packets(root,64,rec["client"])
        result = classify(a,source[3],c,d)
        check(result["comparison"] == rec["three"], "R3 recalc")
        out["observed_at_924"] = result
    return out


def sensitive():
    """Negative control. S235 is a different client, never a fourth formal pair."""
    p.bind(LAUNCH)
    review = q.L/"tw235-review.OSykrJBx/result.json"
    cap = q.E/"tw202-pairs.pool237.ia6xda96/result.json"
    check(digest(review) == BOUNDED and digest(cap) == REDUCED, "S235/S237")
    runs = []
    for arm, rec in zip(("a1","a2","b1"),read(review)["runs"],strict=True):
        ref = q.E/"tw202-pairs.bound235.mTmLt88T"/f"bound235-64-{arm}-mtmlt88t.json"
        check(digest(ref) == rec["audit"], "bounded arm")
        runs.append(read(ref))
    runs.append(read(cap))
    check(len({r["owner"] for r in runs}) == 4, "separate services")
    streams = []
    for r, role, pool, limit in zip(runs,("native","native","candidate","native"),
                                    (924,924,892,892),(None,None,None,892),strict=True):
        path = q.E/r["owner"]/role
        check(path.parent.parent == q.E and path.resolve(strict=True)==path
              and read(path.parent/"exit_code")==0 and r["tree"]==q.runner.tree(path)
              and p.CAPACITY(path,64,limit)==pool, "owner or cache")
        streams.append(n.order174.packets(path,64,r["client"]))
    a,d,b,c = streams
    check(a["order"]==b["order"] and a["frames"]==d["frames"] and
          n.order174.compare(a,d)["matched"]==32 and n.order174.compare(a,c)==runs[-1]["vs_a"]
          and n.order174.compare(b,c)==runs[-1]["vs_b"], "comparison identity")
    result = classify(a,b,c,d)
    check(result["counts"]["back_to_A"]==8 and not result["native_capacity_exact"],
          "missed known difference")
    return dict(transport="bounded",evidence=[BOUNDED,REDUCED],result=result,new_service=False)


if __name__ == "__main__":
    record = sensitive() if sys.argv[1] == "bounded" else dry(int(sys.argv[1]))
    print(json.dumps(record,sort_keys=True,allow_nan=False))
