"""Preserve a failed hot-phase envelope, review the sealed 384 outputs independently.
Read-only. Never fill in a missing phase or report a promotion.
"""
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import subprocess as sp
import sys
from unittest.mock import patch


PIN = "ca3db6d5af980758b5519288b3328d40c5dd64b98d76849290aae97b088ddd5a"
NAME = "tw292-path.thDbRFFs"
TAG = "tw292-q64-116-thdbrffs.pDFeVcMZ"


def need(value, message):
    if not value:
        raise ValueError(message)


def evidence(job):
    need(job.name == NAME and job.is_absolute() and job.resolve(strict=True) == job and
         sha256((job/"launch.sha256").read_bytes()).hexdigest() == PIN, "source")
    sp.run(["sha256sum", "--quiet", "-c", "launch.sha256"], cwd=job, check=True)
    who = json.loads((job/"identity.json").read_bytes())
    need(who == json.loads((job.parent/"tw292-claim.json").read_bytes()) and
         (who["pid"], who["ticks"], who["launch"]) == (3695595, 747189808, PIN), "identity")
    status = json.loads((job/"failure.json").read_bytes())
    log = (job/"queue.log").read_text(errors="replace")
    need(status["error"] and "phase binding" in log and "control292.py" in log and
         "audit" in log and not (job/"terminal.json").exists() and
         not (job/"result116.json").exists() and (job.parent/TAG/"exit_code").read_text().strip() == "0",
         "not a phase-only failure")
    return dict(controller_failed=True, sha256=sha256((job/"failure.json").read_bytes()).hexdigest())


def replay(job):
    """Retain the complete S264 graded report before S292's trace check raises."""
    status = evidence(job)
    sys.path.insert(0, str(job))
    import control292 as c
    need(c.HERE == job and Path(c.__file__).resolve() == job/"control292.py", "reader")
    grade = []
    original = c.REPORT

    def tee(*args):
        buf = StringIO()
        with redirect_stdout(buf):
            original(*args)
        grade.append(json.loads(buf.getvalue()))
        print(buf.getvalue(), end="")

    with patch.object(c, "REPORT", tee):
        try:
            c.main("audit", PIN, 116)
        except Exception as exc:
            need("phase binding" in str(exc), "different failure")
            reason = str(exc)
        else:
            raise ValueError("S292 phase gate unexpectedly passed")
    record, = grade
    need(record["owner"] == TAG and record["launch"] == PIN and record["wheel"] == c.prior.WHEEL and
         record["index"] == 116 and record["profile"] == 64 and
         record["proof"]["cache_tokens"] == 735281 and record["proof"]["resident"] == 692 and
         len(set(record["proof"]["pids"])) == 4 and len(record["proof"]["guard"]) == 4, "arm")
    root = job.parent/TAG/"candidate"
    trace = list(map(json.loads, (root/"arrival.jsonl").read_bytes().splitlines()))
    packets = c.arrival221.summarize(trace, [32]*12, c.geometry(root))
    segments = c.hops226.inspect(root, packets)
    receiver = c.hops287.inspect(root, dict(segments=segments))
    pid = c.q.read(root/"direct.json")["pid"]
    events = list(map(json.loads, (root/"hot.jsonl").read_bytes().splitlines()))
    starts = [row["step"] for row in trace for _ in row["arrivals"]]
    result = match(starts, packets["packets"], pid, events)
    return dict(grade=record, summary=packets, segments=segments, receiver=receiver, link=result,
                reason=reason, failure=status, hashes={f:sha256((root/f).read_bytes()).hexdigest()
                    for f in ("socket.bin","direct.json","tail.bin","hot.jsonl","arrival.jsonl")})


def match(starts, summaries, pid, events):
    need(len(starts) in (384,385) and len(summaries) == 12 and len(starts[::32]) == len(set(starts[::32])),
         "ADD coverage")
    lookup = {row["step"]:row for row in events}
    steps = starts[:384:32]
    need(len(lookup) == len(events) and all(row["pid"] == pid for row in events) and
         not set(lookup)-set(starts[::32]) and steps[0] == 1, "identity or extra event")
    result = []
    for step, wave in zip(steps, summaries, strict=True):
        row = lookup.get(step)
        if row is not None and row["active"]:
            need(row["solo"] and row["seen"] and row["eligible"] and not row["aborted"]
                 and row["block"] == 896 and wave["first_intake"] == 1, "active phase mismatch")
        result.append(dict(first=wave["first"], step=step, event=row))
    need([v["step"] for v in result if v["event"] is None] == [1] and
         result[1]["first"] == 14699 and result[1]["event"]["active"] is True, "trace gap beyond cold start")
    return result


def compare(job):
    import review292 as v
    evidence(job)
    raw = sp.check_output([sys.executable, "-B", __file__, "replay", str(job)], timeout=400)
    data = json.loads(raw)
    prior = job.parent/"tw264-release.I8CVvndZ"/"result116.json"
    need(sha256(prior.read_bytes()).hexdigest() == v.PREV,
         "S264 pin")
    native, source, first = v.rows(job.parent/v.NATIVE/"native")
    rec = data["grade"]
    result = dict(phase_complete=False, accepted=False, formal=False, lossless=False, native=first,
                  failure=data["failure"], reason=data["reason"], receipt=sha256(raw).hexdigest(),
                  hashes=data["hashes"], hot=data["link"], manifest=rec["manifest"], owner=TAG, proof=rec["proof"],
                  queue=data["summary"], late=data["receiver"]["late"])
    for k, row in [("prior",v.read(prior)), ("trial",rec)]:
        frames, outputs, info = v.rows(job.parent/row["owner"]/"candidate")
        need([(f["first"], f["request"]) for f in native] == [(f["first"], f["request"]) for f in frames],
             "inputs")
        same = [x == y for x,y in zip(native, frames, strict=True)]
        need(all(same) == row["step_exact"][0] and sum(len(y[0]) for y in outputs.values()) == row["tokens"],
             "frames")
        result[k] = dict(**info, frames=same, correct=row["correct"], tokens=row["tokens"],
                         **v.compare(source, outputs, row["versus_AB"][0]))
    result["output_exact"] = (result["trial"]["exact"] == 384 and all(result["trial"]["frames"]) and
                              not result["trial"]["frozen_lost"] and rec["correct"][0] == rec["correct"][2])
    return result


if __name__ == "__main__":
    fn = {"replay": replay, "compare": compare}[sys.argv[1]]
    print(json.dumps(fn(Path(sys.argv[2])), sort_keys=True, allow_nan=False))
