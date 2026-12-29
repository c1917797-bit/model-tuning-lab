"""Paired CPU decision and immutable proof checks for a single GDN treatment."""

import math
from statistics import median

import switch_gdn_profile as gdn
import switch_hybrid_study as study
import switch_improve as feedback
from switch_trial import digest, require

TIMING_PAIRS = 24
PROFILE_PAIRS = 4
MODES = ("disabled", "enabled", "uninstalled")
TARGETS = {"conv": ("decode", gdn.UPDATE, 6), "chunk": ("prefill", gdn.CHUNK, 2)}
HASHES = ("manifest_sha256", "patch_sha256", "kernel_sha256", "source_sha256")


def schedule():
    for stage, count in (("timing", TIMING_PAIRS), ("profile", PROFILE_PAIRS)):
        for pair in range(count):
            for arm in study.ARMS[:: (-1 if pair % 2 else 1)]:
                yield stage, pair, arm


def counter(stats, kind, enabled, pid, built, hit, fallback=0):
    """Match every emitted prefix as well as final counts, not just a success flag."""
    events = []
    if enabled:
        base = dict(kind=kind, pid=pid, role="cpu-worker", **{k: built[k] for k in HASHES})
        events.append(dict(base, event="MST_GDN_ACTIVE", hit=0, fallback=0))
        if hit:
            events.append(dict(base, event="MST_GDN_HIT", hit=1, fallback=0))
        if fallback:
            events.append(dict(base, event="MST_GDN_FALLBACK", hit=hit, fallback=1))
        events.append(dict(base, event="MST_GDN_ROLLBACK", hit=hit, fallback=fallback))
    require(
        digest(stats)
        == digest(
            dict(
                pid=pid,
                active=enabled,
                restored=True,
                hit=hit if enabled else 0,
                fallback=fallback if enabled else 0,
                events=events,
            )
        ),
        "wrong dispatch, event identity or rollback counter",
    )


def check_worker(data, mode, plan, seen):
    require(
        data["mode"] == mode
        and data["plan_sha256"] == digest(plan)
        and data["source_sha256"] == plan["built"]["source_sha256"]
        and data["restored"] is True
        and data["isolated"] is True
        and data["weights_sha256"] == plan["base"]["weights_sha256"]
        and type(data["pid"]) is int
        and data["pid"] > 0,
        "worker identity, restoration or input drift",
    )
    uid = data["run_id"]
    require(
        isinstance(uid, str)
        and len(uid) == 64
        and set(uid) <= set("0123456789abcdef")
        and uid != "0" * 64
        and uid not in seen,
        "missing or reused process identity",
    )
    seen.add(uid)


def check_controls(raw, plan):
    kind = plan["kind"]
    require(set(raw) == set(MODES), "missing activation control")
    seen = set()
    for mode in MODES:
        data = raw[mode]
        check_worker(data, mode, plan, seen)
        active = mode == "enabled"
        require(
            data["package_present"] is (mode != "uninstalled")
            and data["worker_switch"] == ("1" if active else "0" if mode == "disabled" else None)
            and data["reference_sha256"] == data["after_sha256"] == plan["base"]["reference_sha256"]
            and digest(data["active_layers"]) == digest([0, 2] if active else []),
            "different worker switch, output, cache, layer coverage or restored result",
        )
        expected = TARGETS[kind][2]
        counter(data["stats"], kind, active, data["pid"], plan["built"], expected)
        require(len(data["boundary"]) == len(plan["boundary"]), "incomplete boundary control")
        for r, case in zip(data["boundary"], plan["boundary"]):
            require(
                digest(r["case"]) == digest(case)
                and r["native"] == r["actual"] == r["restored"]
                and isinstance(r["native"], str)
                and len(r["native"]) == 64
                and set(r["native"]) <= set("0123456789abcdef")
                and r["native"] != "0" * 64
                and (not case.get("prior_step") or r["first_step"] == case["prior_step"]),
                "length boundary drift",
            )
            counter(
                r["stats"],
                kind,
                active,
                data["pid"],
                plan["built"],
                2 if case["eligible"] else 0,
                0 if case["eligible"] else 2,
            )
    require(
        len(
            {
                digest([[r["native"], r["first_step"]] for r in data["boundary"]])
                for data in raw.values()
            }
        )
        == 1,
        "native boundary checks differ across workers",
    )
    return seen


def _step(row, previous, answer):
    t = row["stamp_ns"]
    require(
        isinstance(t, list)
        and len(t) == 5
        and all(type(x) is int for x in t)
        and all(a < b for a, b in zip([previous] + t, t))
        and digest(row["step_ns"]) == digest([b - a for a, b in zip(t, t[1:])])
        and row["events"] == []
        and row["tokens_sha256"] == answer,
        "clock, timed instrumentation or greedy answer drift",
    )
    return t[-1]


def _aggregate(values):
    out = {}
    for k in (feedback.RATE, feedback.FIRST, feedback.DECODE):
        a, b = ([r[k] for r in values[arm]] for arm in study.ARMS)
        delta = [y / x - 1 for x, y in zip(a, b)]
        med = median(delta)
        require(
            len(a) == len(b) == TIMING_PAIRS and all(map(math.isfinite, delta)),
            "incomplete or nonfinite measurements",
        )
        out[k] = dict(
            native=median(a),
            patched=median(b),
            median_paired_change=med,
            mad=median(abs(x - med) for x in delta),
            native_first=median(delta[::2]),
            patched_first=median(delta[1::2]),
            improved=sum(x > 0 if k == feedback.RATE else x < 0 for x in delta),
            paired_changes=delta,
        )
    return out


def decision(metrics):
    # A local engineering screen. Sampling one prompt does not establish a service gain.
    rate = metrics[feedback.RATE]
    keys = ("native_first", "patched_first")
    if min(rate[k] for k in keys) <= 0 or rate["improved"] * 3 < TIMING_PAIRS * 2:
        return "hold_throughput"
    if any(metrics[m][k] > 0 for m in (feedback.FIRST, feedback.DECODE) for k in keys):
        return "hold_latency"
    return "independent_cpu_review"


def _profile(rows, kind, sites):
    details = {}
    for phase in ("prefill", "decode"):
        arms = {}
        for arm in study.ARMS:
            summary = gdn._phase(rows[phase][arm], 5 if phase == "prefill" else 1, sites)
            leader = summary["dominant_tracked"]
            top = summary["groups"][leader]["exclusive_ns"]
            summary["ambiguous"] = (
                summary["unattributed_ns"] >= top
                or sum(item["exclusive_ns"] == top for item in summary["groups"].values()) != 1
            )
            arms[arm] = summary
        a, b = arms.values()
        details[phase] = dict(
            **arms,
            leader_changed=None
            if a["ambiguous"] or b["ambiguous"]
            else a["dominant_tracked"] != b["dominant_tracked"],
        )
    phase, key, _ = TARGETS[kind]
    focus = details[phase]
    focus["target"] = key
    focus["target_share_delta"] = (
        focus["patched"]["groups"][key]["share"] - focus["native"]["groups"][key]["share"]
    )
    return details


def summarize(controls, raw, plan):
    seen = check_controls(controls, plan)
    check_worker(raw, "measure", plan, seen)
    kind = plan["kind"]
    require(
        raw["controls_sha256"] == digest(controls)
        and raw["worker_switch"] == "1"
        and raw["package_present"] is True
        and raw["reference_sha256"] == raw["after_sha256"] == plan["base"]["reference_sha256"],
        "unbound controls or restored state mismatch",
    )
    order = list(schedule())
    require(len(raw["samples"]) == len(order), "missing paired request")
    values = {a: [] for a in study.ARMS}
    phases = {p: {a: [] for a in study.ARMS} for p in ("prefill", "decode")}
    previous = 0
    hits = TARGETS[kind][2]
    for r, slot in zip(raw["samples"], order):
        stage, pair, arm = slot
        active = arm == "patched"
        require(
            digest([r["stage"], r["pair"], r["arm"]]) == digest(slot)
            and digest(r["active_layers"]) == digest([0, 2] if active else [])
            and digest(r["warm_counts"]) == digest([hits if active else 0, 0]),
            "wrong pairing, layer coverage or warmup",
        )
        counter(r["stats"], kind, active, raw["pid"], plan["built"], 2 * hits)
        previous = _step(r["warmup"], previous, plan["answer"])
        if stage == "timing":
            require("windows" not in r and "measured" in r, "profile mixed into timing")
            previous = _step(r["measured"], previous, plan["answer"])
            values[arm].append(study._metrics(r["measured"]["stamp_ns"]))
        else:
            require(
                "measured" not in r
                and r["reference_sha256"] == plan["base"]["reference_sha256"]
                and digest([(w["step"], w["layer"]) for w in r["windows"]])
                == digest([(s, i) for s in range(4) for i in gdn.LAYERS]),
                "missing or reordered GDN call or state drift",
            )
            for w in r["windows"]:
                start, stop = w["start_ns"], w["end_ns"]
                require(
                    type(start) is type(stop) is int and previous <= start < stop,
                    "overlapping GDN windows",
                )
                previous = stop
                phases["decode" if w["step"] else "prefill"][arm].append(w)
    metrics = _aggregate(values)
    return dict(
        schema="switch-gdn-result/v1",
        kind=kind,
        plan_sha256=digest(plan),
        controls_sha256=digest(controls),
        raw_sha256=digest(raw),
        archive_sha256=plan["built"]["archive_sha256"],
        timing=metrics,
        profile=_profile(phases, kind, plan["sites"]),
        action=decision(metrics),
        state_gate="passed",
        activated=True,
        rollback=True,
        uninstall_restart=True,
        scope="offline",
        synthetic=True,
        service_evidence=False,
        device_requested=False,
        deployment_permitted=False,
    )
