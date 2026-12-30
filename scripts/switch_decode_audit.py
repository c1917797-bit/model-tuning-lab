"""Audit the tiny CPU replication panel before changing a schedule recommendation."""

from collections import Counter, defaultdict

import switch_decode_costs as costs
import switch_decode_metrics as metrics
import switch_decode_trial as worker
import switch_prefill_audit as audit
from switch_prefill_choice import _checked
from switch_prefill_review import probe
from switch_trial import digest, require

trial = worker.trial

CONTROLS = {(1, 6), (1, 8), (5, 6), (8, 5), (16, 2), (16, 5), (16, 8)}


def cells(timed, source, screened):
    """Freeze the actual earlier winner plus prospectively selected negative controls."""
    table = {(r["batch"], r["limit"]): r for r in screened["candidates"]}
    designs = {(c["batch"], c["limit"]): c for c in source["cells"]}
    require(table.keys() <= designs.keys(), "missing prior candidate")
    selected = set(table) | CONTROLS
    require(selected <= designs.keys(), "missing control schedule")
    earlier = {(r["batch"], r["limit"]): r for r in timed["results"]}
    result = []
    for b, n in sorted(selected):
        c = designs[b, n]
        previous = earlier[b, n]
        if (b, n) in table:
            old = table[b, n]
            label, cuts = old["disposition"], old["cuts"]
            require(
                previous["action"] == "review_patch" and previous["cuts"] == cuts,
                "different chosen schedule",
            )
        else:
            label, cuts = "negative_control", c["patched"]
            require(previous["action"] == "retain_native", "not a negative control")
        require(
            cuts in (c["patched"], c["placebo"])
            and cuts[-1] == 1
            and sum(cuts) == 17
            and cuts[1] > 1
            and max(cuts) <= n
            and c["native"] == [n] + [1] * (17 - n),
            "misaligned decode relay",
        )
        for family in worker.FAMILIES:
            result.append(
                dict(
                    input=f"{family}-{b}",
                    family=family,
                    batch=b,
                    limit=n,
                    previous=label,
                    prior_reason=previous["reason"],
                    native=c["native"][:-1] + [1] * worker.STEPS,
                    patched=cuts[:-1] + [1] * worker.STEPS,
                )
            )
    return result


def _stamp(t, previous):
    require(
        type(t) is list
        and len(t) == 2 + worker.STEPS
        and all(type(v) is int for v in t)
        and 0 <= previous < t[0]
        and t[-1] < 2**63
        and all(x < y for x, y in zip(t, t[1:])),
        "invalid, missing or overlapping decode clock",
    )
    return dict(prefill_ns=t[1] - t[0], steps_ns=[y - x for x, y in zip(t[1:], t[2:])])


def _header(plan, data, mode, answers):
    require(
        set(data)
        == {"pid", "mode", "threads", "plan_sha256", "answers", "activation", "rollback", "rows"}
        and type(data["pid"]) is int
        and data["pid"] > 0
        and data["mode"] == mode
        and data["plan_sha256"] == digest(plan)
        and type(data["threads"]) is int
        and data["threads"] == 1
        and digest(data["answers"]) == digest(answers)
        and set(answers) == set(worker.subjects()),
        "different worker, plan or greedy reference",
    )
    restored = data["rollback"]
    require(type(restored) is dict and restored.keys() == answers.keys(), "missing restored oracle")
    for key, prompts in worker.subjects().items():
        result = answers[key]
        require(
            type(result) is list
            and len(result) == len(prompts)
            and all(
                type(r) is list and len(r) == 24 and all(type(t) is int and 0 <= t < 128 for t in r)
                for r in result
            )
            and digest(restored[key]) == digest(dict(answers=digest(result), max_abs=0.0)),
            "wrong greedy answers or changed model after rollback",
        )


def collect(plan, data, mode, answers, blocks, profiles):
    _header(plan, data, mode, answers)
    spec = list(worker.descriptors(plan, mode))
    rows = data["rows"]
    require(type(rows) is list and len(rows) == len(spec), "missing decode records")
    previous = hits = fallbacks = 0
    peak = 0.0
    for (cell, block, arm), row in zip(spec, rows):
        b, n, key = cell["batch"], cell["limit"], cell["input"]
        active, cuts = worker.program(cell, arm)
        h, f = trial.dispatch(cuts) if active else (0, 0)
        hits += h
        fallbacks += f
        meta = dict(
            input=key,
            limit=n,
            block=block,
            arm=arm,
            cuts=cuts,
            dispatch=[h, f],
            answers=digest(answers[key]),
        )
        detail = "profile" if mode == trial.DIAGNOSTIC else "stamps"
        extra = {"alignment"} if mode == worker.CHECK else {detail, "max_abs"}
        require(
            type(row) is dict
            and row.keys() == meta.keys() | extra
            and digest({k: row[k] for k in meta}) == digest(meta),
            "different decode schedule, answer or activation counts",
        )
        if mode == worker.CHECK:
            obs = row["alignment"]
            require(
                _checked(obs) == (b, tuple(cuts)) and obs["aligned"] is True,
                "prefix or continuation drift",
            )
            for step in obs["steps"]:
                peak = max(
                    peak,
                    step["max_logit_delta"],
                    *step["layer_max_abs"],
                    *step["cache_max_abs"].values(),
                )
            continue
        error = row["max_abs"]
        require(type(error) in (float, int) and 0 <= error <= probe.LIMIT, "logit drift")
        peak = max(peak, error)
        if mode == trial.DIAGNOSTIC:
            profiles[key, active, tuple(cuts)] = costs.validate(row["profile"], b, cuts, active)
            continue
        times = _stamp(row["stamps"], previous)
        previous = row["stamps"][-1]
        if block < 0:
            continue
        index = trial.TIMING.index(mode)
        entry = blocks[key, n].setdefault(
            (index, block), dict(worker=index, block=block, order=[], times={})
        )
        entry["order"].append(arm)
        entry["times"][arm] = times
    audit._markers(data, plan["package"], hits, fallbacks)
    return dict(rows=len(rows), hits=hits, fallbacks=fallbacks, max_abs=peak)


def _cost(phases):
    out = {}
    for phase, data in phases.items():
        values = data["exclusive_ns"]
        tracked = {k: v for k, v in values.items() if k != "other"}
        out[phase] = dict(
            wall_ns=data["wall_ns"],
            recurrence_share=values["recurrence"] / data["wall_ns"],
            largest_tracked=max(sorted(tracked), key=tracked.get),
            exclusive_ns=values,
        )
    return out


def feedback(rows):
    """Use only previously shortlisted schedules confirmed on both prompt families."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["batch"], row["limit"]].append(row)
    result = []
    for (b, n), pair in groups.items():
        first = pair[0]
        require(
            [r["family"] for r in pair] == list(worker.FAMILIES)
            and all(r[k] == first[k] for r in pair for k in ("native", "patched", "previous")),
            "missing or different replication stratum",
        )
        count = sum(r["decision"]["passed"] for r in pair)
        if first["previous"] == "negative_control":
            action = "inspect_reversal" if count else "retain_native"
        elif count == len(pair):
            action = "review_patch"
        else:
            action = "retain_native"
        result.append(
            dict(
                batch=b,
                limit=n,
                previous=first["previous"],
                confirmed=count,
                action=action,
                cuts=first["patched" if action == "review_patch" else "native"],
                reasons={r["family"]: r["decision"]["reason"] for r in pair},
            )
        )
    return result


def summarize(plan, workers):
    require(
        set(workers) == set(worker.MODES)
        and len({d["pid"] for d in workers.values()}) == len(worker.MODES),
        "missing or reused decode worker",
    )
    blocks, profiles = defaultdict(dict), {}
    answers = workers[worker.CHECK]["answers"]
    logs = {
        mode: collect(plan, workers[mode], mode, answers, blocks, profiles) for mode in worker.MODES
    }
    rows = []
    for c in plan["cells"]:
        key = c["input"]
        pairs = list(blocks[key, c["limit"]].values())
        profile = {
            arm: _cost(profiles[key, arm == "patched", tuple(c[arm])])
            for arm in ("native", "patched")
        }
        rows.append(dict(**c, decision=metrics.decide(pairs), diagnostics=profile))
    choices = feedback(rows)
    require(
        len(rows) == len(blocks) == 2 * len(choices)
        and len(profiles) == logs[worker.CHECK]["rows"],
        "incomplete decode audit",
    )
    return dict(
        schema="switch-decode-replication/v1",
        scope="tiny_qwen3_next_cpu",
        synthetic=True,
        plan_sha256=digest(plan),
        observations_sha256=digest(workers),
        pairs=sum(len(v) for v in blocks.values()),
        distinct_profiles=len(profiles),
        logs=logs,
        results=rows,
        choices=choices,
        outcomes=dict(Counter(r["action"] for r in choices)),
        required_workload=plan["required_workload"],
        business_requests_credited=0,
        device_requested=False,
        deployment_permitted=False,
        default_enabled=False,
        service_evidence=False,
        quality_accepted=False,
        query_rewrite_measured=False,
    )
