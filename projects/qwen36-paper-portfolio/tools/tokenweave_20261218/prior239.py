"""Extract cumulative peak transitions by engine phase from the unmodified S238 observer."""
from pathlib import Path
import hashlib
import json
import sys
import risk138
from coverage238 import audit


def inspect(job):
    coverage = audit(job)
    receipt = json.loads((job / "result.json").read_bytes())
    root = job.parent / receipt["owner"] / "candidate"
    frames = [tuple(map(int, row)) for row in risk138.PAT.findall(
        (root / "server.stdout").read_text(errors="replace"))]
    ranks = []
    for c in receipt["counters"]:
        raw = (root / f'mem238-{c["pid"]}.jsonl').read_bytes()
        if hashlib.sha256(raw).hexdigest() != c["sha"]:
            raise ValueError("observer")
        events = [json.loads(row) for row in raw.splitlines()]
        steps = iter(frames)
        records = []
        peak = 0
        for e in events:
            f = next(steps) if e["n"] else None
            a, b = e["before"], e["after"]
            if not peak <= a["peak"] <= b["peak"]:
                raise ValueError("peak counter reset")
            if b["peak"] > peak:
                records.append(dict(index=e["index"], frame=f, left=a["alloc"],
                                    before=a["peak"], after=b["peak"]))
            peak = b["peak"]
        if peak != c["max_alloc"]:
            raise ValueError("maximum")
        ranks.append(records)
    return dict(coverage=coverage, ranks=ranks)


if __name__ == "__main__":
    print(json.dumps(inspect(Path(sys.argv[1])), sort_keys=True))
