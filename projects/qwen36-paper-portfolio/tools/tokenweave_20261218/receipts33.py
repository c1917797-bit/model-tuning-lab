"""Read-only validation of single-card scheduler receipts for the split study.

One requested job can yield several denied attempts. Match the unique admitted
attempt, final native exit and physical mapping instead of the first log line.
"""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys


def check(ok, text):
    if not ok:
        raise ValueError(text)


def read(path):
    check(path.is_file() and not path.is_symlink(), "not a regular evidence file")
    return json.loads(path.read_bytes())


def digest(path):
    check(path.is_file() and not path.is_symlink(), "missing digest source")
    return sha256(path.read_bytes()).hexdigest()


def admitted(state, tag, boot, card, budget, rc):
    paths = [d for d in state.glob("single-"+tag+".*") if (d/"admission.json").exists()]
    check(len(paths) == 1 and not paths[0].is_symlink(), "ambiguous admission "+tag)
    d = paths[0]
    a, e = read(d/"admission.json"), read(d/"native_exit.json")
    check(a["boot_id"] == boot and a["mode"] == "single" and a["card"] == card
          and a["budget"] == budget and e["status"] == rc and
          a["at_boottime"] <= e["target_boottime"] <= a["latest_planned_end"],
          "scheduler mismatch "+tag)
    return d.name


def verify(r, run, boot, item):
    tag = "tw30-"+item["slug"]
    check(re.fullmatch(r"tw30-[a-z0-9]+",tag) and item["card"] in range(2,6), "scope")
    card = item["card"]
    choice = admitted(r/".main-state",tag,boot,card,item["budget"],item["audit_return"])
    owners = list(r.glob(tag+".*"))
    check(len(owners)==1 and not owners[0].is_symlink(), "ambiguous owner")
    owner = owners[0]
    check(owner.name == item["owner"] and owner.name.startswith(tag+f".physical-{card}.")
          and int((owner/"exit_code").read_text()) == item["audit_return"]
          and read(owner/"physical-mapping.json") == dict(logical=0,physical=card,visible_count=1)
          and digest(owner/"SHA256SUMS")==item["manifest"]
          and digest(run/(tag+".evidence"))==item["hash"], "physical receipt mismatch "+tag)
    return choice


def entries(doc):
    if isinstance(doc, list):
        for row in doc:
            yield from entries(row)
    if isinstance(doc, dict):
        if str(doc.get("admission","")).startswith("single-"):
            yield doc
        else:
            for obj in doc.values():
                yield from entries(obj)


def audit(doc, run):
    stamps, ids = {}, set()
    for entry in entries(doc):
        tag = entry["slug"]
        check(tag not in ids, "duplicate stage")
        ids.add(tag)
        actual = verify(run.parent.parent,run,doc["boot_id"],entry)
        if entry["admission"] != actual:
            stamps[tag] = dict(logged=entry["admission"], admitted=actual)
    check(len(ids) >= 48, "incomplete ledger")
    return dict(count=len(ids), stale=stamps, numerical_approval=False)


if __name__ == "__main__":
    result = audit(read(Path(sys.argv[1])), Path(sys.argv[2]).resolve(strict=True))
    print(json.dumps(result,sort_keys=True))
    raise SystemExit(2 if result["stale"] else 0)
