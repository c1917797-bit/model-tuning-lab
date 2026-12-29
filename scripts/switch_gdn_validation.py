"""Validate independent CPU workers and report order, process and prompt sensitivity."""

from statistics import median

import switch_gdn_compare as original
import switch_gdn_profile as gdn
import switch_hybrid_study as study
import switch_improve as feedback
import switch_state_trace as trace
from switch_trial import digest, require

LENGTHS = (5, 16, 32, 48, 63, 64, 65, 120)
PROCESSES = 3
PROMPTS = 2
PAIRS = 4
ARMS = study.ARMS
RATE, FIRST, DECODE = feedback.RATE, feedback.FIRST, feedback.DECODE


def inputs():
    # Domain separate each length and variant. Never extend the tuning prefix.
    return {
        f"{length:03d}-{variant}": [
            3 + int(digest(["holdout-v1", length, variant, i])[:8], 16) % 125 for i in range(length)
        ]
        for length in LENGTHS
        for variant in range(PROMPTS)
    }


def schedule(plan, index):
    keys = sorted(plan["holdout"]["prompts"])
    # Change length order between rounds. Each prompt gets AB and BA twice per process.
    for stage, count in (("profile", 1), ("timing", PAIRS)):
        for pair in range(count):
            order = sorted(keys, key=lambda k: digest([index, stage, pair, k]))
            for key in order:
                reverse = (index + pair + keys.index(key)) % 2
                for arm in ARMS[::-1] if reverse else ARMS:
                    yield stage, key, pair, arm


def _references(raw, prompts, spec, case):
    refs = raw["references"]
    require(
        set(refs) == set(prompts) and digest(refs) == raw["after_sha256"],
        "incomplete inputs or changed restored state",
    )
    answers = {}
    for key, ids in prompts.items():
        local = dict(spec, input_sha256=digest(ids), prompt_tokens=len(ids), decode_steps=3)
        rows = refs[key]
        require(len(rows) == 4, "incomplete holdout answer")
        for i, step in enumerate(rows):
            trace._step(step, i, case, local, rows[i - 1] if i else None)
        answers[key] = digest([s["token_sha256"] for s in rows])
    return answers


def _read_sample(item, slot, plan, raw, previous, answer):
    stage, key, pair, arm = slot
    active = arm == "patched"
    n = len(plan["holdout"]["prompts"][key])
    timing = stage == "timing"
    common = {"stage", "key", "pair", "arm", "active_layers", "stats"}
    fields = {"warm_counts", "warmup", "measured"} if timing else {"windows", "reference_sha256"}
    require(
        set(item) == common | fields
        and digest([item[k] for k in ("stage", "key", "pair", "arm")]) == digest(slot)
        and digest(item["active_layers"]) == digest([0, 2] if active else []),
        "wrong sample fields, order or layer activation",
    )
    hits, fallback = ((2, 0) if n < 64 else (0, 2)) if active else (0, 0)
    count = 2 if timing else 1
    original.counter(
        item["stats"], "chunk", active, raw["pid"], plan["built"], count * hits, count * fallback
    )
    if timing:
        require(digest(item["warm_counts"]) == digest([hits, fallback]), "unexpected warmup")
        previous = original._step(item["warmup"], previous, answer)
        return original._step(item["measured"], previous, answer)
    require(
        digest(raw["references"][key]) == item["reference_sha256"]
        and digest([[w["step"], w["layer"]] for w in item["windows"]])
        == digest([[s, i] for s in range(4) for i in gdn.LAYERS]),
        "state or profile coverage changed",
    )
    for window in item["windows"]:
        start, stop = window["start_ns"], window["end_ns"]
        require(type(start) is type(stop) is int and previous <= start < stop, "bad profile clock")
        previous = stop
    return previous


def _statistics(pairs, n):
    # _aggregate expects the two orders interleaved. Keep both members of every pair together.
    orders = [[r for r in pairs if r["first"] == a] for a in ARMS]
    require(all(len(group) == original.TIMING_PAIRS // 2 for group in orders), "unbalanced orders")
    ordered = [r for pair in zip(*orders) for r in pair]
    metrics = original._aggregate({a: [r[a] for r in ordered] for a in ARMS})

    def group(axis, expected):
        keys = sorted({r[axis] for r in pairs})
        require(len(keys) == expected, "missing prompt or process")
        result = {}
        for key in keys:
            rows = [r for r in pairs if r[axis] == key]
            require(len(rows) * expected == original.TIMING_PAIRS, "unbalanced stratum")
            result[str(key)] = {
                name: median(r["patched"][name] / r["native"][name] - 1 for r in rows)
                for name in (RATE, FIRST, DECODE)
            }
        return result

    processes = group("process", PROCESSES)
    prompts = group("key", PROMPTS)
    decision = original.decision(metrics)
    if n >= 64:
        # No kernel hit is possible. Expose both dispatch cost and noise, never credit a gain.
        decision = "fallback_only"
    elif decision == "independent_cpu_review":
        if any(s[RATE] <= 0 or s[FIRST] > 0 for s in (*processes.values(), *prompts.values())):
            decision = "hold_inconsistent"
        else:
            decision = "replicated_on_cpu"
    return dict(
        timing=metrics,
        by_process=processes,
        by_prompt=prompts,
        action=decision,
        pairs=len(ordered),
        expected_dispatch="hit" if n < 64 else "fallback",
        exceeds_example_limit=n + 4 > 64,
    )


def _profile(arms, n, sites):
    result = {}
    for phase in ("prefill", "decode"):
        seq = n if phase == "prefill" else 1
        stats = {}
        for arm in ARMS:
            matching = [w for w in arms[arm] if (w["step"] == 0) == (phase == "prefill")]
            profile = gdn._phase(matching, seq, sites)
            dominant = profile["dominant_tracked"]
            top = profile["groups"][dominant]["exclusive_ns"]
            ambiguous = (
                profile["unattributed_ns"] >= top
                or sum(g["exclusive_ns"] == top for g in profile["groups"].values()) != 1
            )
            stats[arm] = dict(profile, ambiguous=ambiguous)
        a, b = stats.values()
        stats["shifted"] = (
            None
            if a["ambiguous"] or b["ambiguous"]
            else a["dominant_tracked"] != b["dominant_tracked"]
        )
        result[phase] = stats
    return result


def summarize(plan, workers, spec, case):
    prompts = plan["holdout"]["prompts"]
    require(
        digest(prompts) == digest(inputs()) and len(workers) == PROCESSES, "wrong protocol size"
    )
    seen = set()
    measurements = {n: [] for n in LENGTHS}
    profiles = {n: {a: [] for a in ARMS} for n in LENGTHS}
    for index, raw in enumerate(workers):
        original.check_worker(raw, "holdout", plan, seen)
        slots = list(schedule(plan, index))
        require(
            type(raw["index"]) is int
            and raw["index"] == index
            and raw["package_present"] is True
            and raw["worker_switch"] == "1"
            and len(raw["samples"]) == len(slots)
            and raw["after_sha256"] == workers[0]["after_sha256"],
            "process index, dispatch, sample count or cross-worker reference drift",
        )
        answers = _references(raw, prompts, spec, case)
        previous = 0
        for i, (item, slot) in enumerate(zip(raw["samples"], slots)):
            stage, key, pair, arm = slot
            n = len(prompts[key])
            previous = _read_sample(item, slot, plan, raw, previous, answers[key])
            if stage == "profile":
                profiles[n][arm].extend(item["windows"])
            else:
                if i % 2 == 0:
                    measurements[n].append(dict(first=arm, key=key, process=index, pair=pair))
                measurements[n][-1][arm] = study._metrics(item["measured"]["stamp_ns"])
    rows = {
        str(n): dict(
            **_statistics(measurements[n], n), profile=_profile(profiles[n], n, plan["sites"])
        )
        for n in LENGTHS
    }
    replicated = [int(n) for n, r in rows.items() if r["action"] == "replicated_on_cpu"]
    return dict(
        schema="switch-gdn-holdout-result/v1",
        scope="offline",
        synthetic=True,
        plan_sha256=digest(plan),
        workers_sha256=[digest(w) for w in workers],
        archive_sha256=plan["built"]["archive_sha256"],
        source_commit=plan["holdout"]["commit"],
        rows=rows,
        replicated_lengths=replicated,
        next_action="inspect_length_gate" if replicated else "retain_native",
        fallback_lengths=[n for n in LENGTHS if n >= 64],
        control="native",
        service_evidence=False,
        operator_enabled=False,
        deployment_permitted=False,
        device_requested=False,
    )
