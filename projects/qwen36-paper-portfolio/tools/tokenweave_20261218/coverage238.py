"""Cross-check S238 memory snapshots against nonempty engine iterations."""
import hashlib
import json
from pathlib import Path
import sys

from risk138 import PAT


def reconcile(frames, ranks):
    if not frames or [s[0] for s in frames] != list(range(len(frames))):
        raise ValueError("engine sequence")
    if len(ranks) != 4 or any(rows != ranks[0] for rows in ranks):
        raise ValueError("worker sequence")
    sizes = ranks[0]
    active = [n for n in sizes if n != 0]
    if active != [s[2] + s[4] for s in frames]:
        raise ValueError("scheduled tokens")
    return dict(calls=len(sizes), idle=[i for i,n in enumerate(sizes) if n == 0],
                steps=len(frames), mixed=sum(bool(s[1] and s[3]) for s in frames),
                prefill=sum(not s[3] for s in frames), decode=sum(not s[1] for s in frames))


def audit(job):
    receipt = json.loads((job / "result.json").read_bytes())
    root = job.parent / receipt["owner"] / "candidate"
    frames = [tuple(map(int, row)) for row in PAT.findall(
        (root / "server.stdout").read_text(errors="replace"))]
    ranks = []
    if len({c["pid"] for c in receipt["counters"]}) != 4:
        raise ValueError("worker identities")
    for c in receipt["counters"]:
        raw = (root / f'mem238-{c["pid"]}.jsonl').read_bytes()
        if hashlib.sha256(raw).hexdigest() != c["sha"]:
            raise ValueError("memory digest")
        events = [json.loads(row) for row in raw.splitlines()]
        if [e["index"] for e in events] != list(range(c["events"])):
            raise ValueError("snapshot sequence")
        ranks.append([e["n"] for e in events])
    return reconcile(frames, ranks)


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), sort_keys=True))
