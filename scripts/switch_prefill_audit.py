"""Audit CPU clocks and isolated profiles, then revise the call-count ordering."""

from collections import Counter, defaultdict
from statistics import median

import switch_prefill_extend as extend
import switch_prefill_metrics as metrics
import switch_prefill_trial as trial
from switch_prefill_review import BATCHES, choose, probe
from switch_trial import digest, require


def eligible(extension):
    """Compare only complete, previously aligned sequences from the same prompt family."""
    cells = []
    seen = []
    native, patched = extension["native"], extension["patched"]
    for b in BATCHES:
        for n in extend.LIMITS:
            result = choose(native, patched, batch=b, limit=n)
            seen.append(dict(batch=b, limit=n, **result))
            if result["action"] != "review_patch":
                continue
            packed, serial = extend.schedules(n)
            require(
                result["native_alternative"] == list(serial)
                and any(
                    r["batch"] == b and r["cuts"] == list(packed) and r["aligned"] is True
                    for r in patched
                ),
                "missing aligned native or packed evidence",
            )
            # Preserve the established square's arm names. The third slot here
            # carries the previous call-count winner, not a null intervention.
            cells.append(
                dict(
                    batch=b,
                    limit=n,
                    native=list(serial),
                    repeat=list(serial),
                    placebo=result["cuts"],
                    patched=list(packed),
                )
            )
    require(
        digest(seen) == digest(extension["choices"])
        and len(cells) == 52
        and len(native) == 116
        and len(patched) == 52,
        "different prefill panel",
    )
    return cells


def _markers(worker, package, hits, fallbacks):
    pid = worker["pid"]
    pins = {
        k: package[k] for k in ("manifest_sha256", "patch_sha256", "kernel_sha256", "source_sha256")
    }
    events = [
        dict(
            **pins,
            kind="prefill",
            role="cpu-worker",
            pid=pid,
            event="MST_PREFILL_" + tag,
            hit=h,
            fallback=f,
        )
        for tag, h, f in (
            ("ACTIVE", 0, 0),
            ("FALLBACK", 0, 1),
            ("HIT", 1, 2),
            ("ROLLBACK", hits, fallbacks),
        )
    ]
    expected = dict(
        pid=pid, active=True, restored=True, hit=hits, fallback=fallbacks, events=events
    )
    require(
        digest(worker["activation"]) == digest(expected), "changed activation, archive or rollback"
    )


def _stamp(t, previous):
    require(
        type(t) is list
        and len(t) == 3
        and all(type(v) is int for v in t)
        and 0 <= previous < t[0] < t[1] < t[2] < 2**63,
        "invalid or overlapping CPU clock",
    )
    return dict(total_ns=t[2] - t[0], prefill_ns=t[1] - t[0], last_ns=t[2] - t[1])


def _audit_worker(plan, worker, mode, answers, blocks, profiles):
    require(
        worker["mode"] == mode
        and worker["plan_sha256"] == digest(plan)
        and type(worker["threads"]) is int
        and worker["threads"] == 1
        and digest(worker["answers"]) == digest(answers),
        "different worker plan, answers or CPU threads",
    )
    spec = list(trial.descriptors(plan, mode))
    rows = worker["rows"]
    require(type(rows) is list and len(rows) == len(spec), "partial CPU worker")
    clock = hits = fallbacks = 0
    profiling = mode == trial.DIAGNOSTIC
    if profiling:
        import switch_prefill_costs as costs
    for (cell, block, arm), row in zip(spec, rows):
        b, n, cuts = cell["batch"], cell["limit"], cell[arm]
        active = arm in ("placebo", "patched")
        h, f = trial.dispatch(cuts) if active else (0, 0)
        hits += h
        fallbacks += f
        key = "profile" if profiling else "stamps"
        error = row["max_abs"]
        meta = dict(
            batch=b,
            limit=n,
            block=block,
            arm=arm,
            cuts=cuts,
            dispatch=[h, f],
            answers=answers[str(b)],
        )
        require(
            set(row) == set(meta) | {key, "max_abs"}
            and digest({k: row[k] for k in meta}) == digest(meta)
            and type(error) in (float, int)
            and 0 <= error <= probe.LIMIT,
            "changed timing arm, dispatch, shape or output",
        )
        if profiling:
            summary = costs.validate(row["profile"], b, cuts, active)
            profiles[b, active, tuple(cuts)] = summary
            continue
        times = _stamp(row["stamps"], clock)
        clock = row["stamps"][-1]
        if block < 0:
            continue
        index = trial.TIMING.index(mode)
        entry = blocks[b, n].setdefault(
            (index, block), dict(worker=index, block=block, order=[], times={})
        )
        entry["order"].append(arm)
        entry["times"][arm] = times
    _markers(worker, plan["package"], hits, fallbacks)


def _cost(summary):
    counts = summary["exclusive_ns"]
    tracked = {k: v for k, v in counts.items() if k != "other"}
    return dict(
        wall_ns=summary["wall_ns"],
        exclusive_ns=counts,
        largest_tracked=max(tracked, key=tracked.get),
        last_ns=summary["last"]["wall_ns"],
    )


def summarize(plan, workers):
    require(set(workers) == set((*trial.TIMING, trial.DIAGNOSTIC)), "incomplete prefill lifecycle")
    pids = [r["pid"] for r in workers.values()]
    require(
        len(set(pids)) == 3 and all(type(p) is int and p > 0 for p in pids), "reused CPU worker"
    )
    answers = workers[trial.TIMING[0]]["answers"]
    require(
        set(answers) == {str(b) for b in BATCHES}
        and all(
            type(x) is str
            and len(x) == 64
            and x != "0" * 64
            and all(t in "0123456789abcdef" for t in x)
            for x in answers.values()
        ),
        "invalid answer commitments",
    )
    blocks, profiles = defaultdict(dict), {}
    for mode in (*trial.TIMING, trial.DIAGNOSTIC):
        _audit_worker(plan, workers[mode], mode, answers, blocks, profiles)
    reports = []
    choices = []
    for previous in plan["before"]:
        b, n = previous["batch"], previous["limit"]
        if previous["action"] != "review_patch":
            choices.append(
                dict(
                    batch=b,
                    limit=n,
                    cuts=previous["cuts"],
                    action=previous["action"],
                    reason="no_call_count_advantage",
                    timed=False,
                )
            )
            continue
        cell = next(c for c in plan["cells"] if c["batch"] == b and c["limit"] == n)
        pairs = list(blocks[b, n].values())
        result = metrics.decide(pairs, cell["native"], cell["patched"], cell["placebo"])
        measured = {
            arm: {
                metric: median(row["times"][arm][metric] for row in pairs)
                for metric in ("total_ns", "prefill_ns", "last_ns")
            }
            for arm in trial.ARMS
        }
        costs = {
            arm: _cost(profiles[b, arm != "native", tuple(cell[arm])])
            for arm in ("native", "placebo", "patched")
        }
        reports.append(dict(batch=b, limit=n, median_ns=measured, diagnostics=costs, **result))
        choices.append(
            dict(
                batch=b,
                limit=n,
                cuts=result["cuts"],
                action=result["action"],
                reason=result["reason"],
                timed=True,
            )
        )
    require(len(reports) == len(blocks) == len(plan["cells"]), "incomplete decision table")
    return dict(
        schema="switch-prefill-timing/v1",
        scope="tiny_qwen3_next_cpu",
        synthetic=True,
        observations_sha256=digest(workers),
        plan_sha256=digest(plan),
        pairs=sum(len(v) for v in blocks.values()),
        distinct_profiles=len(profiles),
        outcomes=dict(Counter(row["action"] for row in choices)),
        choices=choices,
        results=reports,
        device_requested=False,
        deployment_permitted=False,
        quality_accepted=False,
        service_evidence=False,
        operator_generated=False,
        default_enabled=False,
    )
