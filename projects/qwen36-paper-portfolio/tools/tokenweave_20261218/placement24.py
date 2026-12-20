"""Distinguish different values from exact reproduction of the two BA endpoints."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def match(b):
    labels=(("offset","posA","posR"),("width","widthA","widthR"))
    require(b["A"]!=b["R"],"unchanged native endpoints")
    names=[name for name,x,y in labels if (b[x],b[y])==(b["A"],b["R"])]
    return "+".join(names) or "neither"


def report(root):
    path=root/"tw24-e3-strict.json"
    raw=path.read_bytes()
    require(sha256(raw).hexdigest()=="f7db983f30f17ca1fe02c18ac68a099ab614ec512c952b05afbdc0f3dc126515",
            "strict receipt")
    d=json.loads(raw)
    require(d["owner"]=="tw24-e3.HJegpOlI","owner")
    lookup={(r["key"],r["start"],r["rank"]):r for r in d["rows"]}
    seen=set()
    totals=defaultdict(Counter)
    details=[]
    for rank in range(4):
        file=root.parent.parent/d["owner"]/"results"/f"rank-{rank}.jsonl"
        raw=file.read_bytes()
        require(sha256(raw).hexdigest()==d["worker_sha256"][file.name],"worker SHA")
        for line in raw.splitlines()[1:]:
            rec=json.loads(line)
            row=rec["row"]
            key=row["key"]
            ident=key,row["start"],rank
            require(ident not in seen and lookup[ident]["projection_qualified"],"coverage")
            seen.add(ident)
            b=rec["ba"]
            if b["A"]==b["R"]:
                continue
            outcome=match(b)
            totals[key][outcome]+=1
            if lookup[ident]["strict_sufficient"]:
                details.append(dict(key=key,start=row["start"],rank=rank,matched=outcome,
                                    offsets_and_heights=row["loc"]))
    require(len(seen)==len(lookup)==len(d["rows"])==176 and
            len(details)==d["counts"]["strict_sufficient"],"inventory")
    return dict(exact_endpoints=totals,local_effects=details,token_causation=False)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    print(json.dumps(report(cli.parse_args().root.resolve(strict=True)),sort_keys=True))
