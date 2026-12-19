"""Read the four original mixed-step event streams and recheck their Q32 owner."""
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import subprocess
import sys

STEPS = (2, 8, 17, 26, 35, 44, 53, 62, 69)
MAIN = ("gather0", "o.0", "handoff_and_gather1", "o.1",
        "gap_before_mlp0", "mlp.0", "gap_before_mlp1", "mlp.1",
        "gap_before_q0", "q.0", "gap_before_q1", "q.1", "restore")
COMM = ("ar1.0", "ar1.1", "ar2.0", "ar2.1")
PINS = {
    "timing21.py": "bfd9b35ce8a216ff2999cc4c3f201e48ad1476be7c1d4d6db68188ccc22d9037",
    "tw_lean.py": "730ca8814778d49559b49aa0f9d44a2c937a8df12f43168debf6e693a6a81fbb",
    "tw_live.py": "7c458aac5b90e4a88edb18a29cdbe6437a95167586786d13ac4ecb36330dbf86",
    "tw_capture.py": "ea86d3b93fb8a5bbde129e8adb4491367b7effbee9fc31a9ffee27c76634f000",
    "tw_stream.py": "883b933b7f85e8cef6cc87a3ca3eace4938a0da3954631e5571cb72e93aac60a"
}


def require(test, name):
    if not test:
        raise ValueError(name)


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def rows(p):
    return [json.loads(x) for x in p.read_bytes().splitlines()]


def frame(e):
    lengths, starts, pre = e["lengths"], e["starts"], e["pre"]
    require(len(lengths) == len(starts) <= 32 and
            all(type(n) is int and n >= 0 for n in lengths + starts) and
            pre == [j for j, p in enumerate(starts) if p < 32768] and
            0 < len(pre) < len(lengths) and max(lengths) > 256, "batch")
    n = sum(lengths)
    hits = 7168 <= n <= 8064 and n % 2 == 0
    layers = list(range(e["number"] % 8, 63, 8)) if hits else []
    require(e["calls"] == (63 if hits else 0) and e["layers"] == layers, "ALT coverage")
    ms, wall = e["ms"], e["forward_ms"]
    require(type(wall) in (float, int) and isfinite(wall) and wall > 0, "clock")
    for key, series in ms.items():
        require(type(series) is list and series and
                all(type(t) in (float, int) and isfinite(t) and t >= 0 for t in series), key)
    expected = {"gdn_core": 48, "attention": 16, "projection": e["calls"],
                **{k: len(layers) for k in MAIN + COMM}}
    for key, count in expected.items():
        require(len(ms.get(key, ())) == count, "cardinality " + key)
    # Across a single compute stream each adjacent pair shares an endpoint.
    # Allow timestamp quantization, never clip negative samples or gaps.
    for j, layer in enumerate(layers):
        total = sum(ms[k][j] for k in MAIN)
        require(abs(total - ms["projection"][layer]) <= 0.02, "unclosed projection")
    return n, bool(hits)


def aggregate(traces):
    require(len(traces) == 4, "TP4")
    order, totals, count = None, {}, {}
    wall = sampled = 0.
    active, sizes = [], []
    for rank, stream in enumerate(traces):
        require(tuple(e["number"] for e in stream) == STEPS, "missing or duplicated sample")
        seq = [(e["starts"], e["lengths"], e["pre"]) for e in stream]
        require(order is None or order == seq, "rank geometry")
        order = seq
        for e in stream:
            n, hit = frame(e)
            if not rank:
                sizes.append(n)
                if hit:
                    active.append(e["number"])
            wall += e["forward_ms"]
            sampled += sum(e["ms"]["projection"][i] for i in e["layers"])
            for k, s in e["ms"].items():
                totals[k] = totals.get(k, 0.) + sum(s)
                count[k] = count.get(k, 0) + len(s)
    require(active and sampled > 0, "no ALT calls")
    return dict(sampled_steps=STEPS, alt_steps=active, rows=sizes,
                mean_forward_ms=wall / (4 * len(STEPS)), event_counts=count,
                mean_event_ms={k: t/count[k] for k, t in totals.items()},
                share_of_forward_pct={k: t*100/wall for k, t in totals.items() if k not in MAIN+COMM},
                sampled_main_projection_pct={k: totals[k]*100/sampled for k in MAIN},
                sampled_comm_including_norm_ms_per_layer=sum(totals[k] for k in COMM)/count["o.0"],
                sampled_projection_ms_per_layer=sampled/count["o.0"],
                comm_overlaps_main=True, nested_inclusive_times=True,
                numerical_gate=False, formal_performance=False)


def audit(stage, report):
    arm = stage/"candidate"
    here = Path(__file__).resolve().parent
    plan, rep = read(arm/"ENTRY_PLAN.json"), read(report)
    require(read(stage/"exit_code") == 0 and read(arm/"cleanup.json")["server_exit"] == 0 and
            plan["simultaneous"] is True and plan["baseline"] == "ppas-q32-A-probe02.zpMY6PPS" and
            plan["spec"] == read(here/"timing21.json") and plan["plugin_hashes"] == PINS and
            rep["plugins"] == ["q38_weave"] and rep["graph_logs_present"] and
            rep["formal_comparison"] is False, "owner")
    for f, pin in PINS.items():
        require(digest(here/f) == pin == digest(arm/"site"/f), "modified plugin " + f)
    proc = subprocess.run([sys.executable, "-B", str(here/"audit_mix.py"),
                           str(here.parent/"pressure02"), str(here/"timing21.json"),
                           str(stage)], check=False, stdout=subprocess.PIPE)
    require(proc.returncode in (0, 2) and json.loads(proc.stdout) == rep, "HTTP binding")
    traces, pids, pins = [], set(), {}
    for rank in range(4):
        trace = arm/"q38_weave"
        boot, first = rows(trace/f"rank-{rank}.jsonl")
        require(boot["rank"] == rank and boot["physical"] == rank+2 and boot["verify"] is False
                and boot["source"] == PINS["tw_live.py"] and boot["core"] == PINS["tw_lean.py"]
                and boot["capture"] == PINS["tw_capture.py"] and boot["reference"] == PINS["tw_stream.py"]
                and boot["restore"] == "select" and boot["buffers"] == 6 and
                first["step"] == 1 and first["calls"] == 63 and
                7168 <= first["n"] <= 8064 and first["n"] % 2 == 0 and
                first["k"] == ((first["n"]+23)//24)*12, "first hit")
        pids.add(boot["pid"])
        path = trace/f"timing-{rank}.jsonl"
        events = rows(path)
        require(all(e["source"] == PINS["timing21.py"] and e["worker"] == boot["pid"]
                    and e["rank"] == rank for e in events), "trace identity")
        pins[path.name] = digest(path)
        traces.append(events)
    require(len(pids) == 4, "workers")
    return dict(aggregate(traces), owner=stage.name, traces=pins, io_sha256=digest(report),
                measured_http_exact=rep["measured_exact"])


if __name__ == "__main__":
    print(json.dumps(audit(*[Path(s).resolve(strict=True) for s in sys.argv[1:]]),
                     sort_keys=True, allow_nan=False))
