"""Read the S226 and S228 thread clocks. No requests or process changes."""
import json
from hashlib import sha256
from pathlib import Path
import subprocess as sp
import sys
import hops226 as h


RUNS = {
    "tw226-q32-071-j16blt0o.fSX117iQ": "6b6762d5c2d954312a959f8b05569c647660bbd56bdcf6ec700edc53d1bf0574",
    "tw228-q32-071-4dh2l8dc.ZguwXuqc": "3c32ece403c784a935b6048aceefe300c2b01e7a20e306bb2207c98ad496c1b0",
}


def summarize(api, core, trace):
    waves = h.summarize(api, core, trace, [32]*12)
    taken = [t["step"] for t in trace for _ in t["arrivals"]]
    end = {t["step"]: t["end"] for t in trace}
    rows = []
    for j, v in enumerate(waves):
        a = api[32*j:32*j+32]
        c = core[32*j:32*j+32]
        cut = end[taken[32*j]+1]
        late = [i for i in range(32) if c[i][3] > cut]
        h.check(v["taken"] == 32-len(late) and min(c[i][3] for i in range(32)) <= cut,
                "unexpected additional boundary")
        wall = c[-1][3]-c[0][3]
        cpu = c[-1][6]-c[0][6]
        gaps = [(y[3]-x[5], y[6]-x[7]) for x, y in zip(c, c[1:])]
        h.check(wall >= cpu >= 0 and min(d for d, _ in gaps) >= 0, "wall vs thread clock")
        i = max(range(31), key=lambda k:gaps[k][0])
        gap, work = gaps[i]
        rows.append(dict(first=8939+32*j, late=len(late),
                         send_return_margin_ns=cut-max(x[5] for x in a),
                         start_margin_ns=cut-c[-1][3], receiver_span_ns=wall,
                         receiver_cpu_ns=cpu, gap_after_request=i+1,
                         max_gap_ns=gap, cpu_during_gap_ns=work,
                         late_send_calls_already_returned=sum(a[i][5] <= cut for i in late)))
    return rows


def review(base):
    out = {}
    for folder, pin in RUNS.items():
        owner = base/folder
        h.check(owner.resolve(strict=True) == owner and sha256((owner/"SHA256SUMS").read_bytes()).hexdigest() == pin,
                "wrong trace")
        sp.run(["sha256sum", "--quiet", "-c", "SHA256SUMS"], cwd=owner, check=True)
        client = owner/"candidate"
        trace = [json.loads(v) for v in (client/"arrival.jsonl").read_bytes().splitlines()]
        api, core = [h.decode((client/name).read_bytes()) for name in ("submit.bin", "decoded.bin")]
        rows = summarize(api, core, trace)
        out[folder] = dict(rows=rows, late=sum(r["late"] for r in rows),
                           min_send_return_margin_ns=min(r["send_return_margin_ns"] for r in rows),
                           max_cpu_ns=max(r["receiver_cpu_ns"] for r in rows),
                           max_gap_ns=max(r["max_gap_ns"] for r in rows),
                           max_wait_cpu_ns=max(r["cpu_during_gap_ns"] for r in rows),
                           already_returned=sum(r["late_send_calls_already_returned"] for r in rows))
    return out


if __name__ == "__main__":
    print(json.dumps(review(Path(sys.argv[1])), sort_keys=True))
