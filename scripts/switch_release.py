"""Collect a minimized MAIN release receipt inside the authorized task directory."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path


def check(ok, label):
    if not ok:
        raise ValueError(label)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def collect(log, report, devices):
    lines = log.read_text().splitlines()
    def unique(key):
        paths = [line[len(key):] for line in lines if line.startswith(key)]
        check(len(paths) == 1, "need exactly one owner")
        return Path(paths[0])
    owner = unique("evidence_dir=")
    scheduler = unique("scheduler_evidence=")
    evidence = {k: (owner/k).read_text().strip() for k in
                ("started_target_clock", "ended_target_clock", "exit_code")}
    if len(devices) == 1:
        evidence["physical-mapping.json"] = (owner/"physical-mapping.json").read_text().strip()
    evidence.update(receipt_sha256=sha(report.read_bytes()), native_id=owner.name,
                    scheduler_id=scheduler.name,
                    native_exit=json.loads((scheduler/"native_exit.json").read_bytes()))
    for key in ("npu-before.txt", "npu-after.txt"):
        table = (owner/key).read_text()
        evidence[key] = all(f"No running processes found in NPU {i} " in table for i in devices)
    verify(evidence, report, devices)
    return evidence


def verify(proof, path, devices):
    raw = Path(path).read_bytes()
    check(proof["receipt_sha256"] == sha(raw), "file digest mismatch")
    report = json.loads(raw)
    check(proof["exit_code"] == "0" and proof["native_exit"]["status"] == 0
          and proof["npu-before.txt"] is True and proof["npu-after.txt"] is True
          and proof["native_id"].startswith("mst-")
          and proof["scheduler_id"].startswith("single-" if len(devices) == 1 else "tp4-")
          and proof["native_id"].split(".")[0] in proof["scheduler_id"], "unclean release")
    start = datetime.fromisoformat(proof["started_target_clock"].replace("Z","+00:00")).timestamp()
    stop = datetime.fromisoformat(proof["ended_target_clock"].replace("Z","+00:00")).timestamp()
    if len(devices) == 1:
        env = report["source"]["environment"]
        mapping = proof["physical-mapping.json"]
        check(json.loads(mapping) == dict(logical=0, physical=devices[0], visible_count=1)
              and sha((mapping+"\n").encode()) == env["mapping_sha256"]
              and env["physical"] == devices[0], "wrong physical mapping")
        first = report["source"]
        last = (report["targets"] or [first])[-1]
    else:
        check(report["physical"] == devices, "wrong TP4 mapping")
        first = last = report
    check(start <= first["start_ns"]/1e9 < last["end_ns"]/1e9 < stop+1, "out of lease")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("log", type=Path)
    cli.add_argument("report", type=Path)
    cli.add_argument("--devices", nargs="+", required=True, type=int)
    args = cli.parse_args()
    print(json.dumps(collect(args.log, args.report, args.devices)))
