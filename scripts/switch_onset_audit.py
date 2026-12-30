"""Audit CPU first-step evidence without loading a model or executing the archive."""

from collections import Counter, defaultdict

import switch_decode_audit as previous
import switch_onset_policy as policy
import switch_onset_trial as t
from switch_prefill_review import probe
from switch_trial import digest, require


def select(source, history):
    decisions = {(c["batch"], c["limit"]): c for c in history["choices"]}
    keep = {k for k, v in decisions.items() if v["action"] in ("review_patch", "inspect_reversal")}
    keep.update(
        (r["batch"], r["limit"])
        for r in history["findings"]
        if r["action"] == "repeat_clocks" or r["stage"]["shifted"]
    )
    cells = []
    for c in source["cells"]:
        key = c["batch"], c["limit"]
        if key not in keep:
            continue
        chunks = c["patched"][:-8]
        if chunks[-1] > 1:
            chunks = chunks[:-1] + [chunks[-1] - 1, 1]
        require(
            sum(chunks) == 16
            and chunks[1] > 1
            and max(chunks) <= c["limit"]
            and c["patched"][-8:] == [1] * 8,
            "unverified schedule",
        )
        cells.append(dict(c, tail=chunks + [1] * 8, prior_action=decisions[key]["action"]))
    require(
        keep
        and len(cells) == 2 * len(keep)
        and {(c["batch"], c["limit"], c["family"]) for c in cells}
        == {(b, n, f) for b, n in keep for f in ("distinct", "shared")},
        "incomplete first-step panel",
    )
    return cells


def _direct(row, clock):
    stamps = row["stamps"]
    times = previous._stamp(stamps, clock)
    tail, selected = row["tail"], row["selected"]
    require(
        type(tail) is type(selected) is int and stamps[0] < tail < stamps[1] < selected < stamps[2],
        "first-step boundary outside execution",
    )
    return policy.durations(times, stamps[1] - tail, selected - stamps[1]), stamps[-1]


def _cross(row, clock):
    stamps = row["stamps"]
    require(
        type(stamps) is list
        and len(stamps) == 2
        and all(type(n) is int for n in stamps)
        and 0 <= clock < stamps[0] < stamps[1] < 2**63,
        "invalid isolated clock",
    )
    return stamps[1] - stamps[0], stamps[-1]


def _pool(plan, mode):
    if mode in t.DIRECT:
        return 0, 0
    # The crossed workers have already built one patched source per stratum.
    counts = [t.trial.dispatch(c["patched"][:-8]) for c in plan["cells"]]
    return sum(h for h, _ in counts), sum(f for _, f in counts)


def _identity(cell, answers, arm):
    key = cell["input"]
    if arm in t.trial.ARMS:
        active, cuts = t.program(cell, arm)
        return dict(
            cuts=cuts,
            dispatch=list(t.trial.dispatch(cuts)) if active else [0, 0],
            answers=digest(answers[key]),
        )
    return dict(
        token=digest([[a[15]] for a in answers[key]]),
        answers=digest([[a[16]] for a in answers[key]]),
        dispatch=[0, 2 if arm[1] == "p" else 0],
    )


def _trace(row, b, arm, profiles, index):
    detail = row["profile"]
    summary = t.cache.validate(detail, b, arm[1] == "p")
    require(
        row["before"] == digest(detail["before"]) and row["after"] == digest(detail["after"]),
        "unbound cache observation",
    )
    state = (row["before"], row["after"], row["max_abs"])
    if arm[1] == "p":
        require(state == profiles[index][arm[0] + "n"]["state"], "executor changed state or output")
    profiles[index][arm] = dict(state=state, summary=summary)


def collect(plan, data, mode, answers, blocks, profiles):
    if mode == t.decode.CHECK:
        return previous.collect(t.alignment_plan(plan), data, mode, answers, {}, {})
    previous._header(plan, data, mode, answers)
    spec = list(t.descriptors(plan, mode))
    rows = data["rows"]
    require(type(rows) is list and len(rows) == len(spec), "missing first-step clocks or profiles")
    direct = mode in t.DIRECT
    trace = mode == t.PROFILE
    hits, fallbacks = _pool(plan, mode)
    clock = 0
    peak = 0
    for (cell, block, arm), row in zip(spec, rows):
        key, n = cell["input"], cell["limit"]
        index = (key, n)
        meta = dict(input=key, limit=n, arm=arm, block=block, **_identity(cell, answers, arm))
        extra = (
            {"tail", "selected", "stamps"}
            if direct
            else {"before", "after", "profile" if trace else "stamps"}
        )
        require(
            type(row) is dict
            and row.keys() == meta.keys() | extra | {"max_abs"}
            and digest({k: row[k] for k in meta}) == digest(meta)
            and type(row["max_abs"]) in (int, float)
            and 0 <= row["max_abs"] <= probe.LIMIT,
            "different arm, input, dispatch or output",
        )
        hits += row["dispatch"][0]
        fallbacks += row["dispatch"][1]
        peak = max(peak, row["max_abs"])
        if trace:
            _trace(row, cell["batch"], arm, profiles, index)
            continue
        if not direct:
            require(
                (row["before"], row["after"], row["max_abs"]) == profiles[index][arm]["state"],
                "different cache experiment",
            )
        duration, clock = (_direct if direct else _cross)(row, clock)
        if block < 0:
            continue
        worker = (t.DIRECT if direct else t.CROSS).index(mode)
        record = blocks[index, direct].setdefault(
            (worker, block), dict(worker=worker, block=block, order=[], times={})
        )
        record["order"].append(arm)
        record["times"][arm] = duration
    previous.audit._markers(data, plan["package"], hits, fallbacks)
    return dict(rows=len(rows), hits=hits, fallbacks=fallbacks, max_abs=peak)


def summarize(plan, workers):
    require(
        set(workers) == set(t.MODES) and len({w["pid"] for w in workers.values()}) == len(t.MODES),
        "missing or reused first-step process",
    )
    answers = workers[t.decode.CHECK]["answers"]
    blocks, profiles = defaultdict(dict), defaultdict(dict)
    logs = {m: collect(plan, workers[m], m, answers, blocks, profiles) for m in t.MODES}
    groups = defaultdict(list)
    rows = []
    for c in plan["cells"]:
        key = (c["input"], c["limit"])
        direct = policy.compare(list(blocks[key, True].values()), c["tail"] == c["patched"])
        crossed = t.factorial.decide(list(blocks[key, False].values()))
        observed = dict(
            c,
            direct=direct,
            cross=crossed,
            diagnostics={arm: d["summary"] for arm, d in profiles[key].items()},
        )
        groups[c["batch"], c["limit"]].append(observed)
        rows.append(observed)
    require(
        len(rows) == len(profiles) == 2 * len(groups) and len(blocks) == 2 * len(rows),
        "incomplete first-step panel",
    )
    choices = [policy.choose(pair) for pair in groups.values()]
    return dict(
        schema="switch-onset-review/v1",
        scope="tiny_qwen3_next_cpu",
        synthetic=True,
        plan_sha256=digest(plan),
        observations_sha256=digest(workers),
        pairs=16 * len(rows),
        crossed_pairs=16 * len(rows),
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
