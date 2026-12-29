"""Paired CPU diagnostics with two native references and a full-compute dispatch control."""

from statistics import median

import switch_gdn_compare as compare
import switch_gdn_profile as gdn
import switch_state_trace as trace
from switch_trial import digest, require

ARMS = ("native", "repeat", "placebo", "patched")
LENGTHS = (5, 63, 64)
OUTPUTS = (4, 16)
PROCESSES = 4
BLOCKS = 4
PAIRS = PROCESSES * BLOCKS * 2
# Each arm occurs once per position. Each ordered adjacent pair occurs once per square.
SQUARE = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
CONTRASTS = {
    "native_repeat": ("native", "repeat"),
    "dispatch": ("repeat", "placebo"),
    "skip_rows": ("placebo", "patched"),
    "overall": ("native", "patched"),
}
RATE, FIRST, DECODE = "tokens_per_second", "first_ms", "mean_decode_ms"


def slots(index):
    return {arm: (i + index) % len(ARMS) for i, arm in enumerate(ARMS)}


def schedule(plan, index):
    keys = sorted(plan["controls"]["prompts"])
    for pos, key in enumerate(keys):
        for a in SQUARE[(index + pos) % 4]:
            yield "profile", key, max(OUTPUTS), 0, ARMS[a]
    for block in range(BLOCKS):
        cells = [(k, o) for k in keys for o in OUTPUTS]
        for key, o in sorted(cells, key=lambda x: digest(["controls", index, block, x])):
            row = (index + block + keys.index(key) + OUTPUTS.index(o)) % 4
            for a in SQUARE[row]:
                yield "timing", key, o, block, ARMS[a]


def _clock(row, previous, answer, outputs):
    t = row["stamp_ns"]
    require(
        set(row) == {"stamp_ns", "step_ns", "events", "tokens_sha256"}
        and row["events"] == []
        and isinstance(t, list)
        and len(t) == outputs + 1
        and all(type(x) is int for x in t)
        and all(a < b for a, b in zip([previous] + t, t))
        and digest(row["step_ns"]) == digest([b - a for a, b in zip(t, t[1:])])
        and row["tokens_sha256"] == digest(answer[:outputs]),
        "drift in timing steps, hooks or greedy tokens",
    )
    return t[-1], {
        RATE: outputs * 1e9 / (t[-1] - t[0]),
        FIRST: (t[1] - t[0]) / 1e6,
        DECODE: (t[-1] - t[1]) / (outputs - 1) / 1e6,
    }


def _trajectory(raw, plan, spec, case):
    prompts = plan["controls"]["prompts"]
    refs = raw["references"]
    require(
        set(refs) == set(prompts)
        and digest(raw["after_sha256"]) == digest({a: digest(refs) for a in ARMS}),
        "missing prompt or restoration mismatch",
    )
    answers = {}
    for key, ids in prompts.items():
        local = dict(
            spec, input_sha256=digest(ids), prompt_tokens=len(ids), decode_steps=max(OUTPUTS) - 1
        )
        steps = refs[key]
        require(
            len(steps) == max(OUTPUTS)
            and digest(steps[:4]) == plan["controls"]["prefix_sha256"][key],
            "changed original prompt or first four generation states",
        )
        for i, row in enumerate(steps):
            trace._step(row, i, case, local, steps[i - 1] if i else None)
        answers[key] = [s["token_sha256"] for s in steps]
    return answers


def _events(plan, raw, arm, samples):
    active = arm in ("placebo", "patched")
    placebo = arm == "placebo"
    built = plan["controls"]["placebo"] if placebo else plan["built"]
    base = dict(
        kind="placebo" if placebo else "chunk",
        pid=raw["pid"],
        role="cpu-worker",
        **{k: built[k] for k in compare.HASHES},
    )
    counts = [0, 0]
    events = []

    def event(tag):
        if active:
            events.append(dict(base, event="MST_GDN_" + tag, hit=counts[0], fallback=counts[1]))

    event("ACTIVE")
    for row in samples:
        require(digest(row["before"]) == digest(counts), "changed start counters")
        fallback = int(len(plan["controls"]["prompts"][row["key"]]) >= 64)
        for stage in ("warm_counts", "after") if row["stage"] == "timing" else ("after",):
            if active:
                for _ in gdn.LAYERS:
                    counts[fallback] += 1
                    if counts[fallback] == 1:
                        event("FALLBACK" if fallback else "HIT")
            require(digest(row[stage]) == digest(counts), "wrong hit or fallback")
    event("ROLLBACK")
    require(
        digest(raw["stats"][arm])
        == digest(
            dict(
                pid=raw["pid"],
                active=active,
                restored=True,
                hit=counts[0],
                fallback=counts[1],
                events=events,
            )
        ),
        "dispatch identity, cumulative events or rollback drift",
    )


def _worker(raw, plan, index, answers, blocks, windows):
    order = list(schedule(plan, index))
    require(
        type(raw["index"]) is int
        and raw["index"] == index
        and raw["worker_switch"] == "1"
        and raw["package_present"] is True
        and digest(raw["slots"]) == digest(slots(index))
        and len(raw["samples"]) == len(order)
        and set(raw["stats"]) == set(ARMS),
        "changed worker assignment, switch or block count",
    )
    clock = 0
    common = {"stage", "key", "outputs", "block", "arm", "active_layers", "before", "after"}
    for row, slot in zip(raw["samples"], order):
        stage, key, num, block, arm = slot
        n = len(plan["controls"]["prompts"][key])
        profile = stage == "profile"
        extras = (
            {"windows", "reference_sha256"} if profile else {"warm_counts", "warmup", "measured"}
        )
        require(
            set(row) == common | extras
            and digest([row[k] for k in ("stage", "key", "outputs", "block", "arm")])
            == digest(slot)
            and digest(row["active_layers"])
            == digest(list(gdn.LAYERS) if arm in ("patched", "placebo") else []),
            "changed arm, activation, prompt, stage or order",
        )
        if profile:
            require(
                row["reference_sha256"] == digest(raw["references"][key])
                and digest([(w["step"], w["layer"]) for w in row["windows"]])
                == digest([(i, layer) for i in range(num) for layer in gdn.LAYERS]),
                "changed profile state or coverage",
            )
            for w in row["windows"]:
                a, b = w["start_ns"], w["end_ns"]
                require(type(a) is type(b) is int and clock <= a < b, "overlapping profile windows")
                clock = b
                windows[n][arm].append(w)
        else:
            clock, _ = _clock(row["warmup"], clock, answers[key], num)
            clock, metrics = _clock(row["measured"], clock, answers[key], num)
            blocks[n, num].setdefault((index, key, block), {})[arm] = metrics
    for arm in ARMS:
        _events(plan, raw, arm, [s for s in raw["samples"] if s["arm"] == arm])


def _contrast(blocks, ref, candidate):
    require(
        len(blocks) == PAIRS and all(set(b) == set(ARMS) for b in blocks.values()), "missing block"
    )
    rows = list(blocks.items())
    first = [list(b).index(ref) < list(b).index(candidate) for _, b in rows]
    require(sum(first) == len(rows) // 2, "unbalanced relative order")
    result = {}
    for metric in (RATE, FIRST, DECODE):
        left = [b[ref][metric] for _, b in rows]
        right = [b[candidate][metric] for _, b in rows]
        change = [y / x - 1 for x, y in zip(left, right)]
        center = median(change)

        def by_axis(axis):
            return {
                str(k): median(d for d, (key, _) in zip(change, rows) if key[axis] == k)
                for k in sorted({key[axis] for key, _ in rows})
            }

        result[metric] = dict(
            reference=median(left),
            candidate=median(right),
            paired_change=center,
            median_difference=median(y - x for x, y in zip(left, right)),
            mad=median(abs(x - center) for x in change),
            improved=sum(x > 0 if metric == RATE else x < 0 for x in change),
            reference_first=median(x for x, f in zip(change, first) if f),
            candidate_first=median(x for x, f in zip(change, first) if not f),
            by_process=by_axis(0),
            by_prompt=by_axis(1),
        )
    return result


def _interpret(n, comparisons):
    """Diagnose, never promote. A repeat is a noise indicator, not an additive correction."""
    total = comparisons["overall"]
    rate = total[RATE]
    null = comparisons["native_repeat"]

    def strata(metric):
        return [
            metric["reference_first"],
            metric["candidate_first"],
            *metric["by_process"].values(),
            *metric["by_prompt"].values(),
        ]

    if n >= 64:
        return "fallback_only"
    if 3 * rate["improved"] < 2 * PAIRS or min(strata(rate)) <= 0:
        return "hold_throughput"
    if any(max(strata(total[k])) > 0 for k in (FIRST, DECODE)):
        return "hold_latency"
    if rate["paired_change"] <= max(null[RATE]["mad"], abs(null[RATE]["paired_change"])):
        return "hold_native_variation"
    if min(strata(comparisons["skip_rows"][RATE])) <= 0:
        return "hold_dispatch_contrast"
    return "new_inputs_needed"


def _profile(arms, n, sites):
    result = {}
    for phase in ("prefill", "decode"):
        profiles = {}
        for arm in ARMS:
            samples = [w for w in arms[arm] if (w["step"] == 0) == (phase == "prefill")]
            stats = gdn._phase(samples, n if phase == "prefill" else 1, sites)
            leader = stats["dominant_tracked"]
            peak = stats["groups"][leader]["exclusive_ns"]
            stats["ambiguous"] = (
                stats["unattributed_ns"] >= peak
                or sum(g["exclusive_ns"] == peak for g in stats["groups"].values()) != 1
            )
            profiles[arm] = stats
        a, b = profiles["native"], profiles["patched"]
        result[phase] = dict(
            arms=profiles,
            shifted=None
            if a["ambiguous"] or b["ambiguous"]
            else a["dominant_tracked"] != b["dominant_tracked"],
        )
    return result


def summarize(plan, workers, restart, spec, case):
    require(len(workers) == PROCESSES, "need four independent workers")
    seen = set()
    blocks = {(n, o): {} for n in LENGTHS for o in OUTPUTS}
    windows = {n: {a: [] for a in ARMS} for n in LENGTHS}
    compare.check_worker(restart, "restart", plan, seen)
    require(
        restart["package_present"] is False and restart["worker_switch"] is None,
        "still installed on restart",
    )
    for i, raw in enumerate(workers):
        compare.check_worker(raw, "controls", plan, seen)
        answers = _trajectory(raw, plan, spec, case)
        require(
            digest(raw["references"]) == restart["reference_sha256"],
            "different original or post-uninstall trajectory",
        )
        _worker(raw, plan, i, answers, blocks, windows)
    rows = {}
    for (n, o), data in blocks.items():
        metrics = {k: _contrast(data, *v) for k, v in CONTRASTS.items()}
        rows[f"{n}-{o}"] = dict(
            input_tokens=n,
            output_tokens=o,
            exceeds_example_limit=n + o > 64,
            pairs=PAIRS,
            comparisons=metrics,
            decision=_interpret(n, metrics),
        )
    return dict(
        schema="switch-gdn-controls/v1",
        plan_sha256=digest(plan),
        workers_sha256=[digest(w) for w in workers],
        restart_sha256=digest(restart),
        rows=rows,
        profile={str(n): _profile(windows[n], n, plan["sites"]) for n in LENGTHS},
        action="retain_native",
        synthetic=True,
        scope="offline",
        operator_enabled=False,
        service_evidence=False,
        device_requested=False,
        deployment_permitted=False,
    )
