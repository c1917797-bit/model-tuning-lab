"""Characterize repeated output immediately before strict first differences.

The 24-token length was selected on Q32 A1 vs A2. A prefix is at risk only
while both arms still agree. This diagnostic never changes an acceptance gate.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import free_compare as fc
from q64_audit import check, closed

P = 24
Q32 = {
    "A1": "ppas-q32-A-probe02.zpMY6PPS/native",
    "A2": "tw19-a32-r2.1ZS7mGtE/native",
    "F1": "tw21-fan1.xIMahTYH/native",
    "F2": "tw21-fan2.rZuL3FW6/native",
    "Aobs": "tw19-obs32a.FJ0XuUzu/Aobs",
    "free": "tw21-free.FpkQgSJb/Bobs",
    "alt_v": "tw19-av32.2rn76KTS/candidate",
    "alt_m": "tw19-am32.WGuQBTBW/candidate",
    "tri_v": "tw21-tv32.1Qv5300M/candidate",
    "tri_m": "tw21-tm32.G2RPiC8z/candidate",
}
Q64 = {
    "A1": "q64cap-A-natural02.yGux2Bo8/native",
    "A2": "tw19-a64-r2.nlf841SX/native",
    "alt_v": "tw19-av64.R8alw5j6/candidate",
    "alt_m": "tw19-am64.E9bJAbor/candidate",
}


def repeated(ids, i, period=P):
    """Does the prefix strictly BEFORE zero-based position i end in two copies?"""
    return i >= 2*period and ids[i-2*period:i-period] == ids[i-period:i]


def measure(a, b):
    check(len(a) == len(b) == 512, "length")
    end = next((i for i in range(len(a)) if a[i] != b[i]), len(a))
    mismatch = end < len(a)
    n = end + int(mismatch)
    windows = sum(repeated(a, i) for i in range(n))
    out = Counter(compared_output_positions=n, after_repeat=windows,
                  requests_with_repeat=int(bool(windows)), exact=int(not mismatch))
    if not mismatch:
        return out
    out["mismatches"] += 1
    out["first_token_mismatch"] += int(end == 0)
    if repeated(a, end):
        out["first_after_repeat"] += 1
        out["shortest_period_24"] += int(not any(repeated(a, end, p) for p in range(1,P)))
        stays_a, stays_b = a[end] == a[end-P], b[end] == a[end-P]
        out["only_A_continues" if stays_a else
            "only_B_continues" if stays_b else "both_leave"] += 1
    return out


def compare(x, y):
    check(len(x) == len(y) == 34 and all(
        (a["request"],a["cached"]) == (b["request"],b["cached"])
        for a,b in zip(x,y)), "input or APC drift")
    c = Counter()
    for a,b in zip(x[2:],y[2:]):
        c.update(measure(a["ids"],b["ids"]))
    check(c["exact"] + c["mismatches"] == 32 and
          c["only_A_continues"] + c["only_B_continues"] + c["both_leave"]
          == c["first_after_repeat"], "accounting")
    return c


def load(root, length):
    closed(root.parent)
    folder = root/"client"
    result = json.loads((folder/"CLIENT_RESULT.json").read_bytes())
    check(not result["error"] and result["concurrency"] == 32 and
          len(result["warmups"]) == 2 and len(result["measured"]) == 32,
          "client")
    rows = [fc.case(folder/k,s,length,i>=2)
            for i,(k,s) in enumerate(zip(fc.KEYS,result["warmups"]+result["measured"]))]
    check(len({r["response"] for r in rows}) == 34, "response reuse")
    return rows


def witness(a1, a2, b):
    """Does the independent native A2 also produce B's first divergent choice?"""
    check(len(a1) == len(a2) == len(b) == 34 and all(
        len({(v["request"], v["cached"]) for v in group}) == 1
        and all(len(v["ids"]) == 512 for v in group) for group in zip(a1,a2,b)),
        "witness alignment")
    c = Counter()
    unseen_first = []
    for i in range(2,34):
        a,other,z = (arm[i]["ids"] for arm in (a1,a2,b))
        if a == z:
            c["exact"] += 1
            continue
        j = next(pos for pos in range(512) if a[pos] != z[pos])
        if a[:j] != other[:j]:
            c["A2_diverged_earlier"] += 1
        elif z[j] == other[j]:
            c["A2_also_emitted"] += 1
        else:
            c["same_prefix_unwitnessed"] += 1
            if j == 0:
                unseen_first.append(fc.KEYS[i])
    check(sum(c.values()) == 32, "witness count")
    return dict(counts=c, first_output_unwitnessed=unseen_first)


def replay(scope, length, owners):
    check(len(set(owners.values())) == len(owners), "duplicate path")
    data = {k:load(scope/v,length) for k,v in owners.items()}
    digests = {k:fc.sha("".join(r["sse"] for r in v).encode()) for k,v in data.items()}
    check(len(set(digests.values())) == len(owners), "duplicate HTTP stream set")
    pairs = [("A1",k) for k in data if k not in ("A1","F1","F2","Aobs","free","mask")]
    if length == 32768:
        pairs += [("F1","F2"), ("Aobs","free")]
        if "mask" in data:
            pairs += [("Aobs","mask"), ("free","mask")]
    first_keys = {a+"_"+b:[fc.KEYS[i] for i in range(2,34)
                            if data[a][i]["ids"][0] != data[b][i]["ids"][0]]
                  for a,b in pairs}
    return dict(pairs={a+"_"+b:compare(data[a],data[b]) for a,b in pairs},
                first_token_mismatches=first_keys,
                witnesses={b:witness(data["A1"],data["A2"],data[b]) for a,b in pairs
                           if a == "A1" and b != "A2"},
                native_mean_distinct_ids=sum(len(set(r["ids"])) for r in data["A1"][2:])/32,
                paths=owners, sse_set_sha256=digests)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope",type=Path)
    parser.add_argument("--mask", help="closed Q32 observation owner")
    parser.add_argument("--tri64", nargs=2, metavar=("VERIFY","MEASURE"))
    args = parser.parse_args()
    short,long = Q32.copy(), Q64.copy()
    for name in [args.mask, *(args.tri64 or ())]:
        if name is not None:
            check(Path(name).name == name and name.startswith("tw21-"), "owner")
    if args.mask:
        short["mask"] = args.mask+"/Bobs"
    if args.tri64:
        long.update(tri_v=args.tri64[0]+"/candidate",tri_m=args.tri64[1]+"/candidate")
    print(json.dumps(dict(period=P,selected_on="Q32 A1_A2",causal=False,
                          diagnostic_only=True,acceptance=False,
                          q32=replay(args.scope,32768,short),q64=replay(args.scope,65536,long)),
                     sort_keys=True))


if __name__ == "__main__":
    main()
