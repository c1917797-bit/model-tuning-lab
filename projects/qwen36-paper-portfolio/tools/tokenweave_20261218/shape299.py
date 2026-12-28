"""Read-only S245 vs S252 Q64 mixed-shape audit, Python 3.11 standard library.

Run on the evidence host with E as the only argument. No package is imported
from E. Never treat a measured projection's eligibility as an activation log.
"""
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from math import lcm
from pathlib import Path
import re
import sys


VERIFY = "tw202-pairs.verify245.ltpY525f"
MEASURE = "tw202-pairs.m252.ktQkzmg5"
RESULT = "8f5ad31706a79b640f6e533e432868946829d64b4f35aefe18a23b182176ea6d"
REPORT = "d78642aaf1488b5c743158d87a9aace89eb0d11422f002e02c8b97dca9729583"
WHEEL = "fa3580638bbbad3f7f1d4d071dede8bba107485fcb0fabcd60d7852bed1eda93"
MODULES = "5d351b31c632f663191e2a310e1bf58c8124fdfbc5d28e59f473f080b8a51129"
NATIVE = "aa3d73c16dbcc70a1618607e48e70631beab17cb9fdc2c37c6d550c1794d9a8c"
LAYERS = [i for i in range(64) if i % 4 != 3]
STEP = re.compile(r"Iteration\((\d+)\): (\d+) context requests, (\d+) context tokens, "
                  r"(\d+) generation requests, (\d+) generation tokens, iteration elapsed time:")


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(path):
    with path.open("rb") as stream:
        h = sha256()
        for data in iter(lambda: stream.read(1 << 20), b""):
            h.update(data)
    return h.hexdigest()


def tag(obj):
    return sha256(json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def bound(path, pin):
    need(path.resolve(strict=True) == path and digest(path) == pin, "sealed source")
    return read(path)


def tree(root):
    # run162.tree binds relative names and all file bytes, including logs.
    hashes = {}
    for path in sorted(root.rglob("*")):
        need(not path.is_symlink() and (path.is_dir() or path.is_file()), "unexpected service file")
        if path.is_file():
            hashes[path.relative_to(root).as_posix()] = digest(path)
    need("ENTRY_PLAN.json" in hashes and "client/CLIENT_RESULT.json" in hashes, "service")
    return tag(hashes)


def service(base, record, number):
    """Zero denotes the S245 verification service, 1..3 the S252 B arms."""
    owner = base/record["owner"]
    root = owner/"candidate"
    need(owner.parent == base and root.resolve(strict=True) == root and read(owner/"exit_code") == 0
         and record["profile"] == 64 and record["wheel"] == WHEEL, "service identity")
    stamp = tree(root)
    entry = read(root/"ENTRY_PLAN.json")
    need(entry["owner"] == owner.name and entry["profiling"] is False
         and read(root/"cleanup.json") == dict(pid=read(root/"pid.json")["pid"], server_exit=0),
         "entry or cleanup")
    if number:
        slot = entry["slot"]
        need(record["tree"] == stamp and record["round"] == slot["round"] == number
             and record["arm"] == slot["arm"] == "B" and record["diagnostic"] is False
             and record["eligible"] and record["apc_hit_tokens"] == 0 and slot["wheel"]["sha256"] == WHEEL
             and slot["plugin_env"]["Q38_WEAVE_MODE"] == "measure", "S252 timing arm")
        plugins, receipt = slot["plugins"], record["receipt"]
    else:
        log, manifest = owner/"stdout.log", owner/"SHA256SUMS"
        need(record["manifest"] == digest(manifest) and not log.is_symlink()
             and manifest.read_text().splitlines().count(digest(log)+"  stdout.log") == 1
             and log.read_text().splitlines().count("DIAGNOSTIC_TREE "+stamp) == 1
             and record["entry"] == tag(entry) and record["apc_hit_tokens"] == 0
             and entry["release"] == WHEEL and entry["plugin_env"]["Q38_WEAVE_MODE"] == "verify"
             and record["diagnostic_only"] and not record["formal"], "S245 diagnostic arm")
        plugins, receipt = entry["plugins"], record["client"]
    client = bound(root/"client/CLIENT_RESULT.json", receipt)
    need(len(client["warmups"]) == 2 and len(client["measured"]) == client["concurrency"] == 32
         and client["arm"] == "candidate" and not client["error"]
         and client["diagnostic_only"] is (number == 0), "client")
    need(tag({k:v for k,v in plugins.items() if k.endswith(".py")}) == MODULES, "0.2.1 source")
    return root, plugins


def pool(root, log):
    """Reconstruct natural blocks from the occupancy grid as in blocks50.resolve."""
    values = {int(x.replace(",", "")) for x in re.findall(
        r"NPU KV cache size:\s+([0-9,]+) tokens, Maximum concurrency for 66,048 tokens", log)}
    need(len(values) == 1 and "Overriding num_gpu_blocks=" not in log, "capacity or override")
    tokens = values.pop()
    grid, levels = 1, set()
    samples = (root/"capacity.jsonl").read_bytes().splitlines()
    for line in samples:
        usage = json.loads(line)["values"]["kv_cache_usage_perc"]
        need(type(usage) in (float, int) and 0 <= usage <= 1, "usage")
        if 0 < usage < 1:
            f = Fraction(usage).limit_denominator(65535)
            grid = lcm(grid, f.denominator)
            need(abs(float(f)-usage) <= 1e-12 and grid <= 65535, "usage grid")
            levels.add(f)
    need(len(samples) > 20 and len(levels) >= 16 and tokens > 66048, "capacity sampling")
    fits = []
    for n in range(grid+1, 65537, grid):
        req = n*66048//tokens
        if req and int(n/req*66048) == tokens:
            fits.append(n)
    need(len(fits) == 1, "ambiguous capacity")
    return fits[0]


def frames(log):
    # Count the measured suffix backwards. Both sealed workloads have zero
    # measured APC savings and no preemptions. No assumption about warmup steps.
    rows = [tuple(map(int, x)) for x in STEP.findall(log)]
    need(len(rows) == log.count("Iteration(") > 0 and
         all(i == row[0] for i, row in enumerate(rows)), "iteration continuity")
    count = 0
    for i in range(len(rows)-1, -1, -1):
        count += rows[i][2]
        if count >= 32*65536:
            break
    need(count == 32*65536 and i > 0 and rows[i-1][1] == 0 and rows[i][1] and not rows[i][3],
         "warmup boundary")
    tail = [x[1:] for x in rows[i:]]
    need(all(0 < p+d <= 32 and 0 < c+g <= 8064 and bool(p) == bool(c) and d <= g <= 2*d
             for p,c,d,g in tail), "engine geometry")
    return tail


def workers(root, plugins, verify):
    mode = "verify" if verify else "measure"
    reference = None
    pids = []
    for i in range(4):
        folder = root/"q38_weave"
        head, bind, *events = map(json.loads, (folder/"vtc22"/f"vtc22-{i}.jsonl").read_bytes().splitlines())
        meta, *proj = map(json.loads, (folder/f"rank-{i}.jsonl").read_bytes().splitlines())
        need(head["event"] == "init" and head["mode"] == mode and tag(head["native"]) == NATIVE
             and head["rank"] == head["logical"] == meta["rank"] == i
             and head["physical"] == meta["physical"] == 2+i and head["pid"] == meta["pid"] > 0
             and meta["verify"] is verify and meta["buffers"] == (6 if verify else 12)
             and bind == dict(event="bound", rank=i, layers=LAYERS), "worker binding")
        for module, pin in (("vtc22", head["sha"]), ("tw_live", meta["source"]),
                            ("tw_stream", meta["reference"]), ("tw_capture", meta["capture"]),
                            ("tw_lean", meta["core"])):
            need(plugins["q38_weave/"+module+".py"] == pin, "loaded module")
        pids.append(head["pid"])
        need(all(e["rank"] == i for e in events), "VTC rank")
        actual = ([{k:v for k,v in e.items() if k != "rank"} for e in events], proj)
        need(reference is None or actual == reference, "cross-rank log drift")
        reference = actual
    need(len(set(pids)) == 4, "four independent ranks")
    return *reference, pids


def analyze(tail, events, projections, verify):
    mixed = [(p,c,d,g,g-d) for p,c,d,g in tail if p and d]
    need(len(mixed) == len(events) > 0, "missing or extra mixed step")
    data = {field: Counter() for field in ("mixed", "vtc_shape", "vtc_geometry",
                                          "projection_logged_n", "projection_eligible_n",
                                          "projection_eligible_geometry")}
    eligible = []
    fallback = Counter()
    for j, (geo, e) in enumerate(zip(mixed, events, strict=True), 1):
        p,c,d,g,spec = geo
        n = c+g
        need(e["event"] == "mixed" and (e["step"],e["scheduled"],e["requests"],e["spec"])
             == (j,n,p+d,spec) and d <= g <= 2*d and e["calls"] == LAYERS, "mixed identity")
        hits = e["hits"]
        need(not e["failed"] and e["checked"] == (len(hits) if verify else 0)
             and hits == sorted(set(hits)) and set(hits) <= set(LAYERS)
             and all(type(v) is int and v >= 0 for v in e["fallback"].values())
             and len(hits)+sum(e["fallback"].values()) == 48, "incomplete VTC evidence")
        fallback.update(e["fallback"])
        data["mixed"][geo] += 1
        if hits:
            need(isinstance(e["shape"], list) and len(e["shape"]) == 4, "missing VTC layout")
            shape = tuple(e["shape"])
            s, u, off_s, off_u = shape
            need(all(type(v) is int for v in shape) and min(s,u)>0 and s+u == n and
                 (off_s,off_u) == (0,s), "unbound direct write")
            for layer in hits:
                data["vtc_shape"][shape+(layer,)] += 1
                data["vtc_geometry"][geo+shape+(layer,)] += 1
        if 7168 <= n <= 8064 and n%2 == 0:
            need(c > p*256, "aggregate cannot prove a query longer than 256")
            eligible.append(n)
            data["projection_eligible_n"][(n,)] += 1
            data["projection_eligible_geometry"][geo] += 1
    need(eligible and len(projections) == (len(eligible) if verify else 1), "projection inventory")
    for j, point in enumerate(projections, 1):
        n = eligible[j-1]
        need((point["step"],point["n"],point["k"],point["calls"]) ==
             (j,n,((n+576)//1152)*384,63), "projected row count or split")
        if verify:
            need(point["checks"] == point["input_checks"] == 189 and
                 not point["failed"] and not point["input_failed"], "projection numerical mismatch")
        else:
            need(set(point) == {"step","n","k","calls"}, "timing hook")
        data["projection_logged_n"][(n,)] += 1
    summary = dict(engine_steps=len(tail), mixed_steps=len(mixed), projection_receipts=len(projections),
                   projection_gate_steps=len(eligible), vtc_fallback_per_rank=dict(fallback),
                   projection_checks_each_side_tp4=len(projections)*189*4 if verify else 0,
                   vtc_hits_tp4=4*sum(data["vtc_shape"].values()),
                   signature_counts={k:len(v) for k,v in data.items()})
    return data, summary


def missing(reference, actual):
    """Set difference with service frequencies. More repeats are not new shapes."""
    out = {}
    for name, counts in actual.items():
        baseline = reference["projection_logged_n" if name == "projection_eligible_n" else name]
        gaps = {k:v for k,v in counts.items() if k not in baseline}
        row = dict(distinct=len(counts), missing=len(gaps), occurrences=sum(counts.values()),
                   uncovered_occurrences=sum(gaps.values()))
        if name.startswith("vtc_"):
            # Compress the exact layer inventory. Group only equal frequency.
            groups = {}
            for key, times in sorted(gaps.items()):
                groups.setdefault((key[:-1],times), []).append(key[-1])
            row["gaps"] = [dict(key=list(key), times_per_layer=n, layers="all48" if layers == LAYERS else layers)
                           for (key,n),layers in sorted(groups.items(), key=lambda p:(-p[0][1],p[0][0]))]
        else:
            row["gaps"] = [dict(key=list(k), times=v) for k,v in sorted(gaps.items(), key=lambda p:(-p[1],p[0]))]
        out[name] = row
    return out


def inspect(base, record, number):
    root, plugins = service(base, record, number)
    log = "\n".join((root/("server."+x)).read_text(errors="replace") for x in ("stdout","stderr"))
    blocks = pool(root, log)
    tail = frames(log)
    events, proj, pids = workers(root, plugins, number == 0)
    data, summary = analyze(tail, events, proj, number == 0)
    if number:
        need(blocks == 924 and len(tail) == record["steps"] and len(events) == record["mixed_steps"]
             and summary["vtc_hits_tp4"] == record["direct_calls"], "S252 readback")
    else:
        proof = record["proof"]
        coverage = record["coverage"]
        need(blocks == record["pool"] == 892 and tag(tail) == coverage["geometry"]
             and proof["pids"] == pids and proof["projection_rows"] == [x["n"] for x in proj]
             and len(proj) == coverage["projection_steps"] == 270 and len(events) == proof["mixed_events"] == 296
             and summary["projection_checks_each_side_tp4"] == proof["input_checks"] == proof["output_checks"]
             and summary["vtc_hits_tp4"] == proof["direct_calls"] == 54336, "S245 readback")
    return data, dict(summary, blocks=blocks)


def audit(base):
    base = Path(base).resolve(strict=True)
    source = bound(base/VERIFY/"result.json", RESULT)
    report = bound(base/MEASURE/"report64.json", REPORT)
    need(len(report["pairs"]) == 3 and report["formal"] and report["wheel"] == WHEEL, "S252 report")
    ref, verified = inspect(base, source, 0)
    rows = []
    seen = {source["owner"]}
    total = {k:Counter() for k in ref}
    for number, (_, rec) in enumerate(report["pairs"], 1):
        need(rec["owner"] not in seen and rec["protocol"] == source["common"], "distinct owners and protocol")
        seen.add(rec["owner"])
        data, stats = inspect(base, rec, number)
        rows.append(dict(round=number, **stats, against_s245=missing(ref, data)))
        for k, values in data.items():
            total[k].update(values)
    return dict(schema="q38.shape299.v1", profile=64, version="0.2.1", verification=verified,
                measurements=rows, union_against_s245=missing(ref,total),
                geometry=["prefill_requests","prefill_rows","decode_requests","decode_rows","draft_count"],
                vtc_shape=["spec_rows","other_rows","spec_offset","other_offset","layer"],
                vtc_geometry="geometry followed by vtc_shape. Hits only. Occurrences are per rank.",
                projection="S245 records every verified n. S252 logs first n only. Other eligible n and geometry are inferred.",
                scope="Observed shape overlap only. Different pools, no per-request arithmetic or state equivalence.",
                lossless_certified=False, formal_change=False)


if __name__ == "__main__":
    need(len(sys.argv) == 2, "usage: shape299.py E")
    print(json.dumps(audit(sys.argv[1]), sort_keys=True, allow_nan=False))
