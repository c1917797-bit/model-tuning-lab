"""Second, read-only audit of a contiguous prefix of S290 services.
Run from the original S142 client working directory. Reopen native + release
HTTP evidence with the sealed launcher, never execute a generated solution.
"""
from hashlib import sha256
import json
from pathlib import Path
import subprocess as sp
import sys

PIN = "cbee3d11a9192d06b51e88634bc42cdcc2881ff5e99f34cd705900a0c972d93f"
WHEEL = "fa3580638bbbad3f7f1d4d071dede8bba107485fcb0fabcd60d7852bed1eda93"
ORDER = [11, 12, *range(11)]
JOB = "tw290-release.gS7K3GKi"


def require(value):
    if not value:
        raise ValueError("S290 binding, coverage or grade mismatch")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def summarize(rows):
    require(0 < len(rows) <= len(ORDER))
    groups = {}
    owners = set()
    for i, row in zip(ORDER[:len(rows)], rows, strict=True):
        b, proof = row["binding"], row["proof"]
        n = {10:39, 12:36}.get(i, 128)
        name = "GSM8K" if i < 11 else "HumanEval"
        require(b["wheel"] == WHEEL and b["profile"] == 64 and b["index"] == i and
                row["owner"].startswith(f"tw290-q64-{i:03d}b-gs7k3gki.") and
                b["task"] == name and b["count"] == row["exact"] == n and
                all(type(row[f]) is int for f in ["tokens", "correct", "exact"]) and
                0 <= row["correct"] <= n and n <= row["tokens"] <= 2048*n and
                row["formal"] is False and row["same_answers_reuse_frozen_verdict"] is True)
        for owner in [row["owner"], b["owner"]]:
            require(owner and owner not in owners)
            owners.add(owner)
        pids = proof["pids"]
        guards = proof["guard"]
        require(len(pids) == len(set(pids)) == len(guards) == 4 and
                all(type(pid) is int and pid > 0 for pid in pids) and
                set(pids) == {x["pid"] for x in guards} and
                all(x["probe"] == 945 << 20 and x["before"] >= 953 << 20 and
                    x["before"] > x["during"] < x["released"] for x in guards) and
                proof["resident"] == 692 and proof["cache_tokens"] == 735281 and
                proof["direct_calls"] == proof["mixed_events"] == 0)
        g = groups.setdefault(name, dict(correct=0, exact=0, tokens=0, full=False))
        for f in ("correct", "exact", "tokens"):
            g[f] += row[f]
        g["full"] = i == (10 if name == "GSM8K" else 12)
        if g["full"]:
            require((g["correct"], g["exact"]) ==
                    ((1249, 1319) if name == "GSM8K" else (160, 164)))
    return groups


def review(d, count):
    require(d.is_absolute() and d.resolve(strict=True) == d and d.name == JOB and
            d.parent.name == "continuation-48h-20261226T090302Z.78m6y5ZG" and
            1 <= count <= len(ORDER) and digest(d/"launch.sha256") == PIN)
    sp.run(["sha256sum", "--quiet", "-c", "launch.sha256"], cwd=d, check=True)
    ident = json.loads((d/"identity.json").read_bytes())
    require(ident == json.loads((d.parent/"tw290-claim.json").read_bytes()) and
            ident["folder"] == JOB and ident["launch"] == PIN and ident["wheel"] == WHEEL and
            ident["order"] == ORDER and (ident["pid"], ident["ticks"]) == (3692029, 747093475))
    out, receipts = [], []
    for i in ORDER[:count]:
        data = sp.check_output([sys.executable, "-B", str(d/"serial290.py"), "audit", PIN, str(i)],
                               timeout=540)
        path = d/f"audit-{i}.json"
        r = json.loads(data)
        require(path.read_bytes() == data and json.loads((d/f"binding-{i}.json").read_bytes()) == r["binding"])
        out.append(r)
        receipts.append(dict(index=i, owner=r["owner"], audit=digest(path), manifest=r["manifest"],
                             **{f:r[f] for f in ("exact", "correct", "tokens")}))
    if count == len(ORDER):
        require(not (d/"failure.json").exists() and json.loads((d/"terminal.json").read_bytes()) ==
                dict(completed=ORDER, formal=False, review_required=True))
    return dict(job=JOB, launch=PIN, wheel=WHEEL, profile=64, paired=summarize(out),
                receipts=receipts, frozen_grades=True, mixed_workload=False, mmlu=False, formal=False)


if __name__ == "__main__":
    print(json.dumps(review(Path(sys.argv[1]), int(sys.argv[2])), sort_keys=True))
