"""Sealed Q64 output comparisons. No raw tokens leave the evidence host."""
import json
from pathlib import Path
import sys
import q64_audit as a

PIN = {
    "tw26-lm": "67891fdbfce4d2fa1699e96c0242298deb29c8bd71addeffa7780047b02f24f9",
    "tw26-lv": "e49a1f813518c051195f3649268d4d1963baac657642075c6c5d456be217a5d4",
    "tw38-lv": "504dbf169b07503d35f55890342238ae862a3474a054540696329cf6e037d57c",
}


def records(owner, role, listing, pin):
    a.check(a.digest(listing) == pin, "sealed listing")
    a.closed(owner)
    a.check_list(owner, listing, full=True)
    root = owner / role / "client"
    rows = {}
    for f in root.glob("*/receipt.json"):
        rec = a.read(f)
        k = f.parent.name
        a.check(rec["key"] == k and k not in rows and rec["http_status"] == 200 and
                rec["finish_reasons"] == ["length"] and not rec["error"] and
                len(rec["output_token_ids"]) == 512 and
                rec["sse_sha256"] == a.digest(f.parent/"response.sse"), "incomplete HTTP")
        rows[k] = rec
    a.check(len(rows) == 34, "stream count")
    return rows


def compare(x, y):
    keys = [f"request-{i:02d}" for i in range(32)]
    warm = sorted(set(x)-set(keys))
    a.check(len(warm) == 2 and x.keys() == y.keys(), "request set")
    order = warm+keys
    report = a.compare_streams(order, [x[k] for k in order], [y[k] for k in order])
    bad = {v["key"]:v["first_difference"] for v in report["first_differences"]}
    return dict(exact=[k for k in keys if k not in bad], warm=sum(k not in bad for k in warm),
                first_token_diff=[k for k in keys if bad.get(k) == 1]), report


def run(d):
    ref = records(d.parent/a.BASELINE, "native", d/"pressure02"/(a.BASELINE+".evidence"), a.A_LIST)
    rows, arms = {}, {}
    for tag, pin in PIN.items():
        w = d/("tw38-oracle.PYEzbwtI/site" if tag == "tw38-lv" else "tw26c64")
        f = w/(tag+".json")
        a.check(a.digest(f) == pin, "audit digest")
        doc = a.read(f)
        name = doc["owner"]
        a.check(name.startswith(tag+".") and Path(name).name == name and
                doc["prompts_sha"] == a.FROZEN, "owner or prompts")
        rows[tag] = records(d.parent/name, "candidate", w/(name+".evidence"), doc["manifest_sha256"])
        data, report = compare(ref, rows[tag])
        a.check(all(doc[k] == v for k,v in report.items()), "independent output comparison")
        arms[tag] = dict(data, owner=name, geometry_sha256=doc["B"]["geometry_sha256"])
    return dict(against_native=arms, against_s38={tag:compare(r,rows["tw38-lv"])[0]
                for tag,r in rows.items() if tag != "tw38-lv"},
                same_schedule_claim=False, causal_attribution=False, formal=False)


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1]).resolve(strict=True)), sort_keys=True))
