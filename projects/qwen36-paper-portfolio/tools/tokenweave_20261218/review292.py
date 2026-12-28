"""Cross-check S292 against raw native and S264 responses on the same host only."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess as sp
import sys

from align192 import geometry
from trace271 import estimate

PIN = "ca3db6d5af980758b5519288b3328d40c5dd64b98d76849290aae97b088ddd5a"
PREV = "2d7d1b893bc5203e1d7c0f000337298894b29997d2efd69a0ceb2980a00caa3e"
NATIVE = "tw180-q64-116a.dUnbZccU"


def check(ok):
    if not ok:
        raise ValueError("S292 input, output or audit drift")


def read(p):
    return json.loads(p.read_bytes())


def rows(path):
    frames = geometry(path)
    packets = sorted(path.glob("batch-*"))
    check(len(frames) == len(packets) == 12)
    full = {}
    for j, (f, folder) in enumerate(zip(frames, packets, strict=True)):
        body = read(folder/"REQUEST.json")
        choices = read(folder/"RESPONSE.json")["choices"]
        check(f["first"] == 14667+32*j and folder.name == f'batch-{f["first"]}' and
              len(body["prompt"]) == len(choices) == 32 and
              sorted(x["index"] for x in choices) == list(range(32)))
        for x in choices:
            key = f["first"]+x["index"]
            check(key not in full and x["finish_reason"] in ("stop", "length") and
                  1 <= len(x["token_ids"]) <= 2048 and isinstance(x["text"], str))
            full[key] = (x["token_ids"], x["text"], x["finish_reason"], x.get("stop_reason"))
    prompt = read(packets[1]/"REQUEST.json")["prompt"]
    layout = estimate(list(map(len, prompt)), frames[1])
    check(len({tuple(z[:896]) for z in prompt}) == 1 and frames[1]["gap"] == 896*32)
    return frames, full, dict(focus=layout[20], prefill=frames[1]["prefill"], cached=frames[1]["gap"])


def compare(x, y, audit):
    check(set(x) == set(y) == set(range(14667, 15051)))
    ids = sorted(k for k in x if x[k][0] != y[k][0])
    diff = sorted(k for k in x if x[k] != y[k])
    check(ids == audit["different"] and 384-len(ids) == audit["exact"])
    first = {}
    for k in diff:
        a, b = x[k][0], y[k][0]
        first[k] = next((i for i, t in enumerate(zip(a, b), 1) if t[0] != t[1]),
                        min(len(a), len(b))+1 if len(a) != len(b) else None)
    return dict(exact=384-len(diff), ids_equal=384-len(ids), mismatches=diff, first=first,
                target_equal=x[14719] == y[14719], lengths=[len(z[14719][0]) for z in (x, y)],
                frozen_lost=audit["frozen_lost"], frozen_gain=audit["frozen_gain"])


def review(job):
    check(job.name == "tw292-path.thDbRFFs" and job.resolve(strict=True) == job and
          sha256((job/"launch.sha256").read_bytes()).hexdigest() == PIN)
    original = job.parent/"tw264-release.I8CVvndZ"/"result116.json"
    check(sha256(original.read_bytes()).hexdigest() == PREV)
    old = read(original)
    saved = job/"result116.json"
    actual = sp.check_output([sys.executable, "-B", str(job/"control292.py"), "audit", PIN, "116"],
                             timeout=320)
    check(actual == saved.read_bytes())
    new = json.loads(actual)
    check(read(job/"terminal.json") == dict(formal=False, lossless=False, decision=new["decision"]))
    native, source, first = rows(job.parent/NATIVE/"native")
    out = dict(native=first, source=PREV, receipt=sha256(actual).hexdigest(),
               accepted=False, formal=False, free_benchmark=False)
    for k, rec in [("prior",old), ("trial",new)]:
        frames, outputs, info = rows(job.parent/rec["owner"]/"candidate")
        check([(f["first"], f["request"]) for f in native] == [(f["first"], f["request"]) for f in frames])
        same = [x == y for x,y in zip(native, frames, strict=True)]
        check(all(same) == rec["step_exact"][0] and sum(len(y[0]) for y in outputs.values()) == rec["tokens"])
        out[k] = dict(**info, frames=same, correct=rec["correct"][-1],
                      **compare(source, outputs, rec["versus_AB"][0]))
    out["observed"] = new["decision"]["shard_witness"] and out["trial"]["exact"] == 384
    return out


if __name__ == "__main__":
    print(json.dumps(review(Path(sys.argv[1])), sort_keys=True, allow_nan=False))
