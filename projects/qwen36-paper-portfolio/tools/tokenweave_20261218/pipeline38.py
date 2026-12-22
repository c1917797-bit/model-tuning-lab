"""Bound overlap at the final QKV(Z) handoff of four observed transitions.

On yyp, run from D/tw19wd with PYTHONPATH="$D/tw19wd:$F" where F is the
maintainer tools/tokenweave_20261218 directory. No model or device access.

The experiment is a scheduling relaxation on C with fixed durations for
each rank. The O, MLP, two reductions, existing main-stream waits, logical
BA order, intact MTP batch, single KV write per position and single GDN
state writer are retained. The next O cannot start before the join.
Assume free execution resources, no extra handoffs or cross-rank penalties.
There are no per-head timestamps or proofs of independent state access.
The ceilings apply to these samples and the specified dependency model.
"""
import json
from pathlib import Path
from statistics import mean
import sys

import budget35 as b
import goal36
import pair37
from critical33 import check, read


AUDIT32 = "1fc80144094b6427457038098b80996a211f7f0f40356e8164264d9cfb81cd20"
AUDIT64 = "c33b08ad96fa1e669d68e904556e0855ea57f17af1e2d74ae7e58658bdd4fefa"
C36 = "ecc5cb0246e14fcba01357b4a700fdd6bc3bd61a8afb944f971f0fa7fe9e19ae"
S37 = "0adf09586fdc9ab9914f94c35daeec26a4acbaf5b388eb33e76a473174cb5936"
CASES = ("intact", "last_piece", "head_first")


def edge(ms, layer):
    """Only redistribute service after the last norm2 producer.

    Move merge_norm and the original full BA onto a free independent lane.
    All other work before consumer entry keeps its duration, including gaps
    and merge_q. Later scenarios additionally relax consumer readiness.
    """
    check(layer in range(2, 6), "unsupported transition")
    p = f"{layer}/"
    def duration(tag):
        return max(0., ms[tag+".end"] - ms[tag+".start"])

    producer = max(ms[p+f"ar2.{j}.end"] for j in range(3))
    first = ms[p+"q.0.start"]
    last = ms[p+"q.2.start"]
    norm = duration(p+"merge_norm")
    ba = duration(p+"ba") if layer != 2 else 0.
    name = p+"gdn" if layer != 2 else "attention"
    start = ms[name+".start"]
    work = duration(name)
    final = ms[p+"merge_q.end"]
    check(first <= last and producer <= last+.002 and last <= final and
          final <= start+.002 and work > 0, "QKV handoff")
    # Removing norm merge and BA from the serialized path never removes
    # their dependency cost. The join waits for both lanes. Clip sub-clock
    # endpoint jitter at zero as in the original event reader.
    movable = norm + ba
    check(producer + movable <= start+.01, "insufficient producer window")
    ready = min(start, producer + movable)
    residual = start - movable
    join = max(residual, ready)
    end = start + work
    def relaxed(earliest):
        # Even with a separate stream an entire head needs every logical
        # row. Assume one shared KV head could be ready instantly (QKV),
        # or wait for the complete restored BA (QKVZ). No duplicate writes.
        release = max(earliest, producer, ready if layer != 2 else 0.)
        return end - max(join, min(start, release) + work)

    # Real kernels consume already-merged QKV(Z). The next two ceilings
    # optimistically release all consumer work at the first possible head.
    # With unchanged row order the last piece has at least begun. With
    # columns reordered, also remove the prior pieces' readiness barrier.
    values = dict(intact=start-join, last_piece=relaxed(last), head_first=relaxed(first))
    check(-1.e-7 <= values["intact"] <= values["last_piece"]+1.e-7 and
          values["last_piece"] <= values["head_first"]+1.e-7 and
          values["head_first"] <= movable+work+1.e-7, "overlap accounting")
    return values


def rank(ms, clock):
    # The pinned clock reader checks both streams, six producer -> wait ->
    # consumer dependencies per edge and the nonoverlapping cycle partition.
    metrics = clock(ms)
    edges = [edge(ms, i) for i in range(2, 6)]
    remaining = {k: metrics["whole"] - sum(e[k] for e in edges) for k in CASES}
    check(min(remaining.values()) > 0, "nonpositive rank path")
    return metrics, remaining


def frame(records, sample, clock):
    check(len(records) == 4, "four rank clocks required")
    times = [rank(ms, clock) for ms in records]
    whole = [m["whole"] for m, _ in times]
    slow = max(range(4), key=whole.__getitem__)
    check(slow == sample["slow_rank"] and times[slow][0] == sample["slow_rank_ms"],
          "critical rank drift")
    saved, physical = {}, {}
    for case in CASES:
        # Rank clocks have different origins. Compare durations only and
        # reselect a single slowest TP4 rank after all four transitions.
        t = [v[case] for _, v in times]
        i = max(range(4), key=t.__getitem__)
        saved[case] = max(whole)-t[i]
        physical[case] = i+2
    return dict(eligible=sample["eligible"], rows=sample["n"], physical=slow+2,
                whole_ms=max(whole), saved_ms=saved, new_critical_physical=physical)


def samples(d, key):
    wd = d/"tw19wd"
    if key == "Q32":
        report = json.loads(read(wd/"tw29-cyclec32-audit.json", AUDIT32))
        info, steps = report["extra"]["probe"], b.c.cycle32._STEPS
        prior, clock = b.budget32(d), b.c.cycle32.summarize
    else:
        check(key == "Q64", "unknown tier")
        report = json.loads(read(wd/"tw29-cyclec35-recovered.json", AUDIT64))
        info, steps = report["probe"], b.z.STEPS
        prior, clock = b.budget(d, AUDIT64), b.z.readers()[1]
    owner = d.parent/report["owner"]
    check(prior["owner"] == owner.name and owner.parent == d.parent and
          not owner.is_symlink() and (owner/"exit_code").read_text().strip() == "0",
          "unclosed owner")
    root = owner/"Bobs"/"q38_overlap29"
    logs = [json.loads(read(root/f"rank-{i}.json", h)) for i,h in enumerate(info["rank_sha256"])]
    check([(x["rank"],x["physical"]) for x in logs] == list(enumerate(range(2,6))) and
          all([x["index"] for x in r["frames"]] == list(steps) for r in logs) and
          [s["eligible"] for s in info["samples"]] == list(steps), "rank or frame inventory")
    rows = []
    for j,s in enumerate(info["samples"]):
        group = [r["frames"][j] for r in logs]
        check(all(x["n"] == s["n"] for x in group), "row geometry")
        rows.append(frame([x["ms"] for x in group], s, clock))
    return rows, prior


def screen(rows, history, *, s37_ms=None):
    """Compare scales only. Applying either sample mean to every cycle is hypothetical."""
    count = history["eligible"] * b.CYCLES
    gap = history["gap_s"]
    check(count > 0 and gap > 0 and rows, "missing budget")
    trigger = goal36.TOKENS * (1/history["candidate_tps"] - 1/(1.15*history["native_tps"]))
    check(0 < trigger < gap, "prior throughput changed")
    result = dict(historical_steps=history["eligible"], cycles_per_step=b.CYCLES,
                  gap_s=gap, need_ms_per_cycle=gap*1000/count,
                  trigger_gap_s=trigger, trigger_ms_per_cycle=trigger*1000/count)
    if s37_ms is not None:
        # Separate reference scale. There are no S37 per-head cycle clocks.
        check(0 < s37_ms*history["eligible"]/1000 < gap, "S37 screening scope")
        remaining = gap-s37_ms*history["eligible"]/1000
        result.update(conditional_s37_gap_s=remaining,
                      conditional_s37_need_ms_per_cycle=remaining*1000/count)
    cases = {}
    for k in CASES:
        values = [r["saved_ms"][k] for r in rows]
        avg = mean(values)
        cases[k] = dict(mean_ms=avg, peak_ms=max(values), if_repeated_s=avg*count/1000,
                        mean_reaches_trigger=avg >= result["trigger_ms_per_cycle"],
                        mean_reaches_target=avg >= result["need_ms_per_cycle"])
    return dict(result, scenarios=cases)


def run(d):
    wd = d/"tw19wd"
    docs = goal36.read_docs()
    goals = goal36.summarize(*docs, target=d)["diagnostic"]
    pair = pair37.pair(json.loads(read(wd/"tw29-c36-audit.json", C36)),
                       json.loads(read(wd/"tw29-s37-audit.json", S37)))
    check(pair["time_screen"] and pair["wins"] == 8 and
          all(docs[2]["paper37"]["pair"][k] == v for k,v in pair.items()), "S37 audit")
    out = {}
    for key in ("Q32", "Q64"):
        rows, prior = samples(d, key)
        check(prior["historical_steps"] == goals[key]["eligible"], "step budget drift")
        budget = screen(rows, goals[key], s37_ms=pair["mean_saved_ms"] if key == "Q64" else None)
        out[key] = dict(owner=prior["owner"], audit=prior["audit"], samples=rows, **budget)
    return dict(tiers=out, diagnostic_only=True, formal=False, throughput_claim=False,
                numerical_gate_passed=False, head_readiness_measured=False,
                assumptions="Separate optimistic C ceilings with fixed rank durations. "
                            "No S37 combination, head independence or end-to-end gain inferred.")


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1]).resolve(strict=True)), sort_keys=True, allow_nan=False))
