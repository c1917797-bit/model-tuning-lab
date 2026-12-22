"""S71. Read real resident O2->O6 clocks after an independent worker audit.

audit(d, owner/"Bobs", arm, rendered, focus=live[1], length=65536) returns serializable
diagnostics. The caller verifies the S38 deployment, packing, sampler,
HTTP and owner receipts. Use the same evidence host and pinned tw19wd
modules as S70. No sampler contents or raw event values leave this reader.
"""
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
from statistics import mean, median


Q32, Q64 = 32768, 65536
STEPS = {Q32: (8, 24, 40, 56), Q64: (8, 40, 72, 104, 136, 168, 200, 232)}
OWNERS = {Q32: "tw29-cyclec32.eexmHUYx", Q64: "tw29-cyclec35.oAACa8MF"}
VTC = {Q32: "6a26567806c2e38f15f535ffdf678994b64a988ab3fc19041cc6742a7d20dc43",
       Q64: "6d0f6a53b28918d5c0804369dfc947c5c854e3a8e401683d3b3ce33bb5a0188c"}
LIVE = {Q32: "dbb710d6f67b27c6bb2fa89802a474bcb3b0883a645f4cda03a3623d865b5e17",
        Q64: "c4e35f336cbabc98eb58ef8f503f093b8ba85c97dea2c82abadbb1923fa5049d"}
LEAN = "edaae217daf4f2200a3e02653603c16b3034d642415daeab34ab099aa2df2e2a"
PARTITION = ("o", "mlp", "q", "merge_norm", "merge_q", "wait_sum", "projection_other",
             "attention", "ba", "gdn", "consumer_other")
NESTED = ("ar_norm_sum", "compute_ar_norm_intersection", "gate_ar_norm_intersection",
          "fia", "fla", "attention_cycle")
HASH = re.compile("[0-9a-f]{64}")


def need(ok, msg):
    if not ok:
        raise ValueError("S71 " + msg)


def unique(items):
    result = dict(items)
    need(len(result) == len(items), "duplicate evidence property")
    return result


def blob(path, pin=None):
    need(path.is_file() and not path.is_symlink(), "invalid evidence file")
    raw = path.read_bytes()
    need(pin is None or sha256(raw).hexdigest() == pin, "evidence digest")
    return raw


def inventory(folder, pattern):
    paths = [folder/pattern.format(i) for i in range(4)]
    need(folder.is_dir() and not folder.is_symlink() and set(folder.iterdir()) == set(paths),
         "four-rank inventory")
    return paths


def dispatch(layout, length):
    """Eligible ordinal counts whole mixed invocations, never layers."""
    selected = []
    for step, frame in enumerate(layout, 1):
        need(0 < len(frame) <= 32 and len({r[0] for r in frame}) == len(frame),
             "sampler request coverage")
        prefill = 0
        for key, start, q, draft in frame:
            need(HASH.fullmatch(key) and all(type(v) is int for v in (start, q, draft))
                 and q > 0 and draft in (0, 1) and start >= 0, "row ABI")
            if start < length:
                need(start+q <= length and not draft, "prefill layout")
                prefill += 1
            else:
                need(q == draft+1, "MTP1 decode layout")
        n = sum(r[2] for r in frame)
        if 7168 <= n <= 8064 and n % 2 == 0 and 0 < prefill < len(frame) and max(
                r[2] for r in frame) > 256:
            selected.append(step)
    return selected


def sampler(root, summary, length, source):
    paths = inventory(root/"q38_observe", "sample-{}.jsonl")
    pins = summary["trace_sha256"]
    need(set(pins) == {x.name for x in paths}, "sampler pins")
    pids, layout, outcomes = [], [], []
    for rank, path in enumerate(paths):
        head, *lines = blob(path, pins[path.name]).splitlines()
        head = json.loads(head, object_pairs_hook=unique)
        need(all(type(head[k]) is int for k in ("rank", "logical", "physical", "length"))
             and head["rank"] == head["logical"] == rank and head["physical"] == rank+2
             and head["source"] == source and head["length"] == length
             and type(head["pid"]) is int and head["pid"] > 0 and lines
             and (not rank or len(lines) == len(layout)), "worker header")
        pids.append(head["pid"])
        for i, line in enumerate(lines):
            row = json.loads(line, object_pairs_hook=unique)
            need(type(row["step"]) is type(row["rank"]) is int and
                 row["step"] == i+1 and row["rank"] == rank, "sampler continuity")
            if rank:
                need(row["rows"] == layout[i] and row["results"] is None, "TP layout disagreement")
            else:
                results = row["results"]
                need(type(results) is list and len(results) == len(row["rows"]) and
                     all(type(v) is list and len(v) == 5 for v in results), "sample results")
                layout.append(row["rows"])
                outcomes.append(results)
    selected = dispatch(layout, length)
    need(len(set(pids)) == 4 and len(selected) == summary["eligible_steps"] >= max(STEPS[length]),
         "eligible coverage or PID")
    return dict(pids=pids, layout=layout, outcomes=outcomes, selected=selected)


def rank_clocks(root, summary, length, clock, rendered=None, arm=None, pins=None):
    """Reopen both old and new sampler, row order and layer timing records."""
    need(root.name == "Bobs" and not root.is_symlink() and root.parent.name == summary["owner"]
         and not root.parent.is_symlink() and blob(root.parent/"exit_code").strip() == b"0",
         "candidate owner or exit")
    plan = json.loads(blob(root/"ENTRY_PLAN.json", summary["plan_sha256"]), object_pairs_hook=unique)
    site = plan["plugin_hashes"]
    names = ("tw_observe.py", "tw_lean.py", "vtc22.py", "tw_live.py")
    need(site["tw_lean.py"] == LEAN and site["vtc22.py"] == VTC[length], "layout variant")
    if rendered is not None:
        need(site["tw_live.py"] == LIVE[length] and
             all(rendered[k] == site[k] for k in names), "observer or resident deployment")
    for k in names:
        blob(root/"site"/k, site[k])
    source = site["tw_observe.py"]
    trace = sampler(root, summary, length, source)
    if arm is not None:
        need(trace["layout"] == arm["layout"], "unbound sampler")
        proofs = summary["resident"]
        need(len(proofs) == 4, "resident count")
        for r, path in enumerate(inventory(root/"q38_resident38", "rank-{}.json")):
            proof = proofs[r]
            need((proof["rank"], proof["physical"], proof["pid"]) == (r, r+2, trace["pids"][r]),
                 "resident worker")
            blob(path, proof["sha256"])
    steps = STEPS[length]
    paths = inventory(root/"q38_overlap29", "rank-{}.json")
    hashes = []
    samples = [dict(step=i, engine_step=trace["selected"][i-1], ranks=[], routes=[]) for i in steps]
    for r, path in enumerate(paths):
        data = blob(path, pins[r] if pins is not None else None)
        hashes.append(sha256(data).hexdigest())
        rec = json.loads(data, object_pairs_hook=unique)
        need(all(type(rec[k]) is int for k in ("rank", "physical", "pid")) and
             (rec["rank"], rec["physical"], rec["pid"], rec["source"], rec["core"], rec["vtc"]) ==
             (r, r+2, trace["pids"][r], source, LEAN, VTC[length]) and
             len(rec["frames"]) == len(steps), "clock worker binding")
        for sample, frame in zip(samples, rec["frames"]):
            batch = trace["layout"][sample["engine_step"]-1]
            coords = [row[1:3] for row in batch]
            shape = sha256(json.dumps(coords, separators=(",", ":")).encode()).hexdigest()
            n = sum(q for _, q in coords)
            need(all(type(frame[k]) is int for k in ("index", "projections", "n")) and
                 frame["index"] == sample["step"] and frame["projections"] == 63
                 and frame["n"] == n and frame["layout"] == shape, "clock sample layout")
            events = frame["ms"]
            stats = clock(events)
            need(all(isfinite(stats[k]) for k in PARTITION+NESTED+("whole",)) and
                 abs(sum(stats[k] for k in PARTITION)-stats["whole"]) < .005, "partition drift")
            route = [i+1 for i in (3, 4, 5) if f"{i}/vtc.start" in events]
            need(len(route) == stats.get("vtc_marked_layers", 3) and
                 ("vtc" in stats) == (len(route) == 3), "unbound VTC route")
            sample["n"] = n
            sample["ranks"].append((events, stats))
            sample["routes"].append(route)
    for s in samples:
        s["slow"] = max(range(4), key=lambda r: s["ranks"][r][1]["whole"])
    return dict(owner=root.parent.name, trace=trace, samples=samples, rank_sha256=hashes)


def _values(s):
    """Partition is additive. Nested and alternate measurements are not."""
    whole = [m["whole"] for _, m in s["ranks"]]
    r = s["slow"]
    need(len(whole) == 4 and r == max(range(4), key=whole.__getitem__), "critical rank drift")
    m = s["ranks"][r][1]
    add = {k: m[k] for k in PARTITION}
    need(abs(sum(add.values())-whole[r]) < .005, "incomplete partition")
    return dict(whole_ms=whole[r], partition_ms=add, nested_ms={k: m[k] for k in NESTED})


def _summary(s):
    records = [m for _, m in s["ranks"]]
    shared = set.intersection(*(set(m) for m in records))
    intervals = [m["attention_cycle"] for m in records]
    a = max(range(4), key=intervals.__getitem__)
    observed = {k: sum(k in m for m in records) for k in ("vtc", "ba", "fia", "fla")}
    need(all(observed[k] == 4 for k in ("ba", "fia", "fla")), "incomplete non-VTC interval")
    return dict(eligible=s["step"], step=s["engine_step"], rows=s["n"], n=s["n"],
                slow_rank=s["slow"], slow_rank_ms=records[s["slow"]], observed=observed,
                rank_median_ms={k: median(m[k] for m in records) for k in sorted(shared)},
                rank_attention_cycle_ms=intervals, attention_slow_rank=a,
                attention_slow_ms=intervals[a],
                slow_physical=s["slow"]+2, rank_whole_ms=[m["whole"] for m in records],
                vtc_marked_consumer_layers_by_rank=s["routes"], **_values(s))


def aggregate(rows):
    if not rows:
        return None
    d = dict(whole_ms=mean(row["whole_ms"] for row in rows))
    for label, keys in (("partition_ms", PARTITION), ("nested_ms", NESTED)):
        d[label] = {k: mean(row[label][k] for row in rows) for k in keys}
    return d


def difference(old, new):
    d = dict(whole_ms=old["whole_ms"]-new["whole_ms"])
    for label, keys in (("partition_ms", PARTITION), ("nested_ms", NESTED)):
        d[label] = {k: old[label][k]-new[label][k] for k in keys}
    need(abs(d["whole_ms"]-sum(d["partition_ms"].values())) < .01, "saving partition")
    return d


def compare(old, new):
    """No rematching to a faster sample. Same eligible ordinal, then geometry."""
    x, y = old["samples"], new["samples"]
    need(old["owner"] != new["owner"] and len(x) == len(y) > 0, "independent samples")
    a, b = old["trace"], new["trace"]
    start = min(len(a["layout"]), len(b["layout"]))
    for i in range(start):
        if a["layout"][i] != b["layout"][i] or (
                [r[4] for r in a["outcomes"][i]] != [r[4] for r in b["outcomes"][i]]):
            start = i
            break
        if a["outcomes"][i] != b["outcomes"][i]:
            start = i+1
            break
    pairs, geometry, prefix = [], [], []
    for s, t in zip(x, y):
        need(s["step"] == t["step"], "ordinal mismatch")
        j, k = s["engine_step"], t["engine_step"]
        left, right = a["layout"][j-1], b["layout"][k-1]
        height = s["n"] == t["n"]
        coords = height and [r[1:] for r in left] == [r[1:] for r in right]
        route = s["routes"] == t["routes"]
        aligned = coords and route
        history = aligned and j == k and j <= start
        row = dict(eligible=s["step"], steps=[j, k], rows=[s["n"], t["n"]],
                   slow_physical=[s["slow"]+2, t["slow"]+2], same_height=height,
                   same_shape=coords, same_vtc_route=route, comparable_shape=aligned,
                   same_sampler_prefix=history)
        if aligned:
            delta = difference(_values(s), _values(t))
            row["C_minus_resident_ms"] = delta
            geometry.append(delta)
            if history:
                prefix.append(delta)
        pairs.append(row)
    return dict(pairs=pairs, equal_heights=sum(v["same_height"] for v in pairs),
                matched_shapes=len(geometry), matched_sampler_prefixes=len(prefix),
                common_sampler_steps=start, shape_mean_C_minus_resident=aggregate(geometry),
                prefix_mean_C_minus_resident=aggregate(prefix), causal_attribution=False)


def historical(d, tier, length, clock):
    import joint70 as j
    samples, prior = j.inputs(d, tier)
    filename = "tw29-cyclec32-audit.json" if length == Q32 else "tw29-cyclec35-recovered.json"
    rec = json.loads(j.read(d/"tw19wd"/filename, prior["audit"]))
    probe = (rec["extra"] if length == Q32 else rec)["probe"]
    need(rec["owner"] == prior["owner"] == OWNERS[length] and
         tuple(probe["partition"]) == PARTITION and len(samples) == len(STEPS[length]),
         "historical anchor")
    old = rank_clocks(d.parent/rec["owner"]/"Bobs", rec["served"], length, clock,
                      pins=probe["rank_sha256"])
    for sample, original, report in zip(old["samples"], samples, probe["samples"]):
        need(sample["step"] == original["step"] == report["eligible"]
             and sample["engine_step"] == report["step"] and sample["n"] == original["n"]
             and sample["slow"] == original["slow"] and sample["ranks"] == original["ranks"],
             "historical cycle or sampler drift")
    old.update(audit=prior["audit"], report=filename)
    return old


def _budgets(d):
    import joint70 as j
    receipt = json.loads(j.read(d/"tw65-budget.G2ooYd9s"/"report.json", j.WALL))
    need(receipt == j.wall65.read(d), "S65 source drift")
    result = {}
    for tier, steps in (("Q32", 68), ("Q64", 273)):
        rec = receipt[tier]
        ms = rec["required_ms_per_selected_per_15_cycles"]
        need(rec["B"]["counts"]["mixed_large_even"] == steps
             and abs(steps*15*ms/1000-rec["remaining_s"]) < 1e-6, "wall goal")
        result[tier] = dict(remaining_s=rec["remaining_s"], selected_steps=steps,
                            target_ms_per_cycle=ms, target_ms_per_step=15*ms,
                            historical_B="resident" if tier == "Q64" else "C")
    return result


def audit(d, root, arm, rendered, *, focus, length=Q64):
    """Assumes the launcher already verified model, HTTP, packer and sampler."""
    import joint70 as j
    d, root = Path(d), Path(root)
    need(length in STEPS and root.parent.parent == d.parent and tuple(j.c.PARTITION) == PARTITION,
         "scope or evidence host")
    need(len(focus) == (48 if length == Q64 else 512)
         and all(type(r["position"]) is int and r["position"] == i
                 for i, r in enumerate(focus, 1)), "focus coverage")
    if length == Q64:
        info = arm["summary"]["focus"]
        need(info["key"] == "request-13" and info["positions"] == len(focus)
             and info["digest"] == sha256(json.dumps(focus, sort_keys=True,
                                                     allow_nan=False).encode()).hexdigest(),
             "focus pin")
    tier = "Q64" if length == Q64 else "Q32"
    clock = j.p.b.z.readers()[1] if length == Q64 else j.c.cycle32.summarize
    old = historical(d, tier, length, clock)
    now = rank_clocks(root, arm["summary"], length, clock, rendered=rendered, arm=arm)
    comparison = compare(old, now)
    budgets = _budgets(d)
    current = budgets[tier]
    samples = now["samples"]
    for s in samples:
        s["tasks"] = j.work(s["n"])
    target = current["target_ms_per_cycle"]
    frontier = {str(round(100*u)): j.frontier(samples, u, {"current": target})["current"]
                for u in j.COMM}
    rows, prior = ([_summary(v) for v in run["samples"]] for run in (now, old))
    return dict(tier=tier, owner=now["owner"], rank_sha256=now["rank_sha256"],
                partition=list(PARTITION), transitions=[[i, i+1] for i in range(2, 6)],
                boundary="O2 begin to O6 begin",
                attention_boundary="AscendAttentionBackendImpl.forward entry layers 3 to 7",
                observed_eligible_steps=len(now["trace"]["selected"]), samples=rows,
                mean=aggregate(rows), budget=budgets, frontier=frontier, comparison=comparison,
                baseline=dict(owner=old["owner"], audit=old["audit"], report=old["report"],
                              rank_sha256=old["rank_sha256"], samples=prior, mean=aggregate(prior),
                              observed_eligible_steps=len(old["trace"]["selected"])),
                formal=False, numerical_gate_passed=False, throughput_claim=False,
                model_claim=False, measured_wall_change=False, projected_only=True,
                notes=["O2 start to O6 start. One slowest rank per whole sample. Times in ms.",
                       "Only partition_ms is additive. nested_ms includes alternative and overlapping events.",
                       "C minus resident is positive for shorter resident time, conditional on shape and VTC.",
                       "History checks include current drafts and prior outputs. No cache read equality implied.",
                       "Ordered Q32 C or free Q64 C and the new diagnostic have different observation code.",
                       "Frontier uses resident clocks only. S65 estimates use historical counts, not new timing.",
                       "Communication reduction percent applies to SUM and norm. Rates are effective TFLOP/s.",
                       "0.0 keeps compute. zero_duration removes projection and MLP. Null means unreachable."])
