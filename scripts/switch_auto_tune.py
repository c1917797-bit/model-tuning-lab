"""Adaptive paired CPU measurements for one model and one frozen batch."""

from copy import deepcopy
import math
import statistics

from switch_planner import search, transfer
from switch_trial import digest, require
from switch_tuning import bound_sha

SCHEMA = "switch-auto-tune/v1"


def _cfg(n, optimized):
    return dict(threads=n, optimized=optimized)


def _pool(limit):
    return [_cfg(n, mode) for n in sorted({1, limit // 2} - {limit, 0}) for mode in (False, True)]


def _sample(row, phases):
    require(
        type(row) is dict
        and row.keys() == {"latency_ns", "profile_ns", "answers_sha256"}
        and type(row["latency_ns"]) is int
        and 0 < row["latency_ns"] < 2**63
        and bound_sha(row["answers_sha256"]),
        "incomplete measured CPU forward",
    )
    times = row["profile_ns"]
    require(
        type(times) is dict
        and times
        and all(type(k) is str and k and type(v) is int and v >= 0 for k, v in times.items())
        and 0 < sum(times.values()) <= row["latency_ns"]
        and (phases is None or times.keys() == phases),
        "different or invalid stage timing",
    )
    return row


def _profile(rows):
    elapsed = sum(row["latency_ns"] for row in rows)
    times = {
        key: sum(row["profile_ns"][key] for row in rows) for key in sorted(rows[0]["profile_ns"])
    }
    return dict(
        dominant=max(times, key=times.get),
        stage_ns=times,
        wall_ns=elapsed,
        shares={k: v / elapsed for k, v in times.items()},
    )


def _review(raw, short, reference):
    rounds = raw["rounds"]
    phases = rounds[0]["native"]["profile_ns"].keys()
    count = 2 if short else 4
    require(0 < len(rounds) <= count, "CPU round count")
    for i, row in enumerate(rounds):
        require(row.keys() == {"native", "candidate"}, "missing paired measurement")
        for sample in row.values():
            if _sample(sample, phases)["answers_sha256"] != reference:
                require(i == len(rounds) - 1, "timed beyond answer mismatch")
                return dict(
                    config=raw["config"],
                    answers_sha256=reference,
                    answer_match=False,
                    mismatch_round=i,
                    eligible=False,
                )
    require(len(rounds) == count, "partial CPU timings")
    # Row zero warms both implementations. It can veto correctness but cannot buy a gain.
    a, b = ([r[arm] for r in rounds[1:]] for arm in ("native", "candidate"))
    p, q = _profile(a), _profile(b)
    native, trial = ([r["latency_ns"] for r in items] for items in (a, b))
    margins = [1 - reduce(trial) / reduce(native) for reduce in (statistics.median, sum, max)]
    gains = [1 - y / x for x, y in zip(native, trial)]
    return dict(
        config=raw["config"],
        answers_sha256=reference,
        answer_match=True,
        trial_sha256=digest(raw),
        eligible=not short and all(y < x for x, y in zip(native, trial)),
        margins=margins,
        gain=min(margins),
        dispersion=statistics.stdev(gains) if not short else None,
        profiles=dict(native=p, candidate=q, shifted=p["dominant"] != q["dominant"]),
    )


def _history(entries, limit, context):
    observations = []
    seen = set()
    blocked = False
    for entry in entries:
        require(
            entry["schema"] == SCHEMA
            and entry["context_sha256"] == context
            and type(entry["max_threads"]) is int
            and entry["max_threads"] == limit
            and type(entry["short"]) is bool
            and entry["sha256"] == digest({k: v for k, v in entry.items() if k != "sha256"}),
            "different CPU history context or changed entry",
        )
        require(
            type(entry["trials"]) is list
            and 1 <= len(entry["trials"]) <= (1 if entry["short"] else 3),
            "invalid CPU trial count",
        )
        reference = entry["trials"][0]["rounds"][0]["native"]["answers_sha256"]
        allowed = [_cfg(limit, True)]
        for i, raw in enumerate(entry["trials"]):
            require(
                any(digest(raw["config"]) == digest(c) for c in allowed),
                "different CPU search space",
            )
            allowed.remove(raw["config"])
            if not i:
                allowed = _pool(limit)
            review = _review(raw, entry["short"], reference)
            if not review["answer_match"]:
                blocked = True
                continue
            key = digest(raw)
            if key in seen:
                continue
            seen.add(key)
            if not entry["short"]:
                observations.append(review)
    return observations, blocked


def _fit(previous, cfg, now=None):
    rows = [
        r
        for r in previous
        if r["config"] == cfg and (now is None or r["trial_sha256"] != now["trial_sha256"])
    ]
    all_rows = rows + ([now] if now else [])
    noise = max([0.01] + [row["dispersion"] for row in all_rows])
    # One independent paired effect per run. Do not treat individual tokens or
    # rounds as additional evidence, or give all configs a shared speedup.
    return dict(
        transfer([([1.0], r["gain"]) for r in rows], [1.0], [now["gain"]] if now else [], noise, 0),
        noise=noise,
        history_runs=len(rows),
    )


def _rank(previous, current, pool, limit, remaining):
    # Features are known before attempting a setting. Use the actual native
    # output-projection exposure, never a post-treatment profile as an input.
    def features(cfg, profile):
        saving = profile["shares"].get("lm_head", 0.0) if cfg["optimized"] else 0.0
        return [math.log2(cfg["threads"] / limit), float(cfg["optimized"]), saving]

    measured = previous[-24:] + current
    native = current[0]["profiles"]["native"]
    x = [features(_cfg(limit, False), native)]
    y = [[0.0, 0.0, 0.0]]
    for row in measured:
        x.append(features(row["config"], row["profiles"]["native"]))
        y.append([max(-1.0, v) for v in row["margins"]])
    mask = [[remaining > 1 and i != j for j in range(len(pool))] for i in range(len(pool))]
    ranked = search(x, y, [features(c, native) for c in pool], successors=mask)
    for score in ranked:
        score["config"] = pool[score["index"]]
        score["prior"] = _fit(previous, score["config"])["prior"]
    return sorted(ranked, key=lambda s: (s["two"], s["prior"], s["one"]), reverse=True)


def optimize(measure, *, max_threads, history=(), short=False, context_sha256=None):
    """Call measure(config) with the same input batch throughout one local run."""
    require(
        type(max_threads) is int
        and 0 < max_threads < 2**31
        and type(short) is bool
        and (context_sha256 is None or bound_sha(context_sha256)),
        "invalid CPU budget",
    )
    native = _cfg(max_threads, False)
    first = _cfg(max_threads, True)
    raw, trials, rankings = [], [], []
    previous, blocked = _history(history, max_threads, context_sha256)

    def finish(action, choice=None):
        entry = None
        if raw:
            entry = dict(
                schema=SCHEMA,
                context_sha256=context_sha256,
                max_threads=max_threads,
                short=short,
                trials=raw,
            )
            entry["sha256"] = digest(entry)
        return dict(
            scope="cpu_diagnostic",
            action=action,
            short=short,
            selected=choice or native,
            performance_pass=choice is not None,
            margin_order=["median_latency", "pooled_latency", "maximum_latency"],
            forward_calls=sum(2 * len(t["rounds"]) for t in raw),
            trials=trials,
            rankings=rankings,
            history_entry=entry,
            prior_observations=len(previous),
            service_evidence=False,
            service_training=False,
            deployment_permitted=False,
            device_requested=False,
        )

    if blocked:
        return finish("review_previous_failure")
    pool = [
        c
        for c in _pool(max_threads)
        if not any(r["config"] == c and r["gain"] <= 0 for r in previous)
    ]
    cfg = first
    reference = phases = None
    for step in range(3):
        rounds = []
        pair = dict(config=cfg, rounds=rounds)
        raw.append(pair)
        for i in range(2 if short else 4):
            order = [("native", native), ("candidate", cfg)]
            if (i + step) % 2:
                order.reverse()
            row = {}
            for arm, setting in order:
                row[arm] = _sample(deepcopy(measure(setting.copy())), phases)
                if reference is None:
                    reference = row[arm]["answers_sha256"]
                    phases = row[arm]["profile_ns"].keys()
                    require(
                        all(r["answers_sha256"] == reference for r in previous),
                        "different native answers from previous CPU run",
                    )
            rounds.append(row)
            if any(sample["answers_sha256"] != reference for sample in row.values()):
                trials.append(
                    dict(config=cfg, answer_match=False, mismatch_round=i, eligible=False)
                )
                return finish("answer_mismatch")
        trial = _review(pair, short, reference)
        trials.append(trial)
        if short:
            return finish("short_budget")
        trial["calibration"] = _fit(previous, cfg, trial)
        if step == 2 or not pool:
            break
        scores = _rank(previous, trials, pool, max_threads, 2 - step)
        rankings.append(scores)
        cfg = scores[0]["config"]
        pool.remove(cfg)
    winners = [r for r in trials if r["eligible"] and r["calibration"]["net_lower"] > 0]
    if not winners:
        return finish("retain_native")
    winner = max(winners, key=lambda r: r["calibration"]["net_lower"])
    return finish("cpu_candidate_only", winner["config"])
