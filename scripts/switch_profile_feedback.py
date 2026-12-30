"""Replay synchronized phases as search context. Instrumented clocks never label a trial."""

from __future__ import annotations

import math

import switch_profile_chunks as chunks
import switch_profile_sync as sync
from switch_joint_contract import activation_settings
from switch_trial import digest, require, script_id
from switch_tuning import bound_sha

PHASES = ("prefill", "decode")
SCHEMA = "switch-profile-feedback/v2"
CHUNK_SCHEMA = "switch-profile-feedback/v3"
KEY = "synchronization"


def _names(mixed):
    return ("prefill", "mixed", "decode") if mixed else PHASES


def phase_names(data):
    """Return capture order independently of JSON key ordering."""
    plan = data["phases"]["prefill"].get("chunks")
    return _names(plan and plan["mixed"])


def aligned(before, after):
    """Two verified captures must share ordered work to compare individual phases."""

    def signature(data):
        return [
            (p, r["step"], r["tokens"], r.get("frame"))
            for p in phase_names(data)
            for r in data["phases"][p]["steps"]
        ]

    return (
        before["prompts_sha256"] == after["prompts_sha256"]
        and before["phases"]["prefill"]["prompt_lengths"]
        == after["phases"]["prefill"]["prompt_lengths"]
        and signature(before) == signature(after)
    )


def _identity(layout):
    common = ("resources", "grant_sha256", "prompts", "clock_sha256")
    return dict(
        layout_sha256=digest(layout),
        prompts_sha256=digest(layout["prompts"]),
        workload_sha256=digest([layout[k] for k in common]),
        treatment_sha256=digest(layout["settings"]),
        lease_sha256=layout["lease_sha256"],
    )


def seal(report, timelines, bounds, layout):
    """The trusted collector has checked one clock, original CSVs and per-rank work."""
    plan = chunks.build([p["tokens"] for p in layout["prompts"]], layout["settings"])
    names = _names(plan and plan["mixed"])
    require(("mixed" in report["phases"]) == ("mixed" in names), "unexpected mixed profile")
    phases = {p: sync.summarize(timelines, bounds, layout, [p]) for p in names}
    data = dict(
        schema=CHUNK_SCHEMA if plan else SCHEMA,
        manifest_sha256=report["evidence_sha256"],
        analyzer_sha256=_analyzer(),
        synthetic=report["synthetic"],
        phases=phases,
        consensus={p: report["phases"][p]["dominant"] for p in names},
        dominant=report["dominant"],
        **_identity(layout),
    )
    report[KEY] = data
    report["evidence_sha256"] = digest(data)
    validate(data, report["evidence_sha256"], layout=layout)


def _analyzer():
    return digest(
        [
            script_id(f"switch_profile{name}.py")
            for name in ("", "_sync", "_feedback", "_export", "_chunks")
        ]
    )


def validate(data, pin, *, layout=None):
    """Recompute every aggregate even when a caller has an independent evidence pin."""
    try:
        names = phase_names(data)
        first = data["phases"]["prefill"]
        plan = first.get("chunks")
        require(
            type(data) is dict
            and data.keys()
            == {
                "schema",
                "manifest_sha256",
                "analyzer_sha256",
                "synthetic",
                "phases",
                "consensus",
                "dominant",
                "layout_sha256",
                "prompts_sha256",
                "workload_sha256",
                "treatment_sha256",
                "lease_sha256",
            }
            and data["schema"] == (CHUNK_SCHEMA if plan else SCHEMA)
            and digest(data) == pin
            and all(bound_sha(v) for k, v in data.items() if k.endswith("_sha256"))
            and data["analyzer_sha256"] == _analyzer()
            and type(data["synthetic"]) is bool
            and data["phases"].keys() == data["consensus"].keys() == set(names)
            and all(
                v in ("communication", "memory", "compute", "gap", "unknown")
                for v in (data["dominant"], *data["consensus"].values())
            )
            and (layout is None or all(data[k] == v for k, v in _identity(layout).items())),
            "changed or incomplete synchronized evidence",
        )
        previous = None
        for p in names:
            group = data["phases"][p]
            sync.validate(group, layout=layout, phases=[p])
            require(
                all(
                    group.get(k) == first.get(k)
                    for k in ("tp", "dp", "prompt_lengths", "chunks", "decode_steps")
                )
                and (previous is None or group["steps"][0]["step"] == previous + 1),
                "different phase topology or discontinuous profile",
            )
            previous = group["steps"][-1]["step"]
        require(
            (plan or len(first["steps"]) == 1)
            and 2 <= len(data["phases"]["decode"]["steps"]) <= 128,
            "incomplete synchronized capture",
        )
    except (AttributeError, IndexError, KeyError, TypeError, ArithmeticError) as exc:
        raise ValueError("invalid synchronized evidence") from exc


def incident(report, manifest, layout, windows):
    """Recover an interrupted collector from its sealed steps without inventing task events."""
    if layout is None:
        require(
            KEY not in report and manifest == report["evidence_sha256"],
            "invalid standalone profile",
        )
        return
    data = report.get(KEY)
    validate(data, report["evidence_sha256"], layout=layout)
    names = phase_names(data)
    require(
        data["manifest_sha256"] == manifest
        and data["synthetic"] is report["synthetic"]
        and data["dominant"] == report["dominant"]
        and set(names) == {b[0]["phase"] for b in windows if b[0]["phase"] != "warmup"}
        and all(data["consensus"][p] == report["phases"][p]["dominant"] for p in names),
        "layout diagnostics disagree with the original profile",
    )
    for phase in names:
        batches = [b for b in windows if b[0]["phase"] == phase]
        records = data["phases"][phase]["steps"]
        require(len(batches) == len(records), "missing synchronized step")
        origin = min(r["start_ns"] for r in batches[0])
        for batch, record in zip(batches, records):
            start = min(r["start_ns"] for r in batch)
            require(
                record["step"] == batch[0]["step"]
                and record["offset_ns"] == start - origin
                and record["rank_starts_ns"] == [r["start_ns"] - start for r in batch]
                and record["rank_ends_ns"] == [r["end_ns"] - start for r in batch],
                "different original rank clocks",
            )


def phase_summary(data, phase):
    group = data["phases"][phase]
    wall = group["wall_ns"]
    work = {}
    if "chunks" in group:
        rows = group["steps"]
        work = dict(
            chunk=group["chunks"]["chunk"],
            prefill_tokens=sum(sum(r["replica_prefill_tokens"]) for r in rows),
            decode_tokens=sum(sum(r["replica_decode_tokens"]) for r in rows),
            context_tokens=sum(sum(r["replica_context_tokens"]) for r in rows),
        )
    return dict(
        **work,
        tp=group["tp"],
        dp=group["dp"],
        steps=len(group["steps"]),
        dominant=group["dominant"],
        consensus=data["consensus"][phase],
        features=group["features"],
        tp_tail=group["tp_tail_ns"] / wall,
        dp_tail=group["dp_tail_ns"] / wall,
        load_confounded=group["load_confounded_ns"] / wall,
        start_skew=group["start_skew_ns"] / wall,
        comm_compute_overlap=group["overlap_ns"] / wall,
    )


def context(data, phase, evidence):
    return dict(
        evidence_sha256=evidence,
        phase=phase,
        synthetic=data["synthetic"],
        prompt_lengths=list(data["phases"]["prefill"]["prompt_lengths"]),
        phases={p: phase_summary(data, p) for p in phase_names(data)},
        inconclusive="unknown" in (data["dominant"], data["consensus"][phase]),
        causal_gain_proven=False,
    )


def _bound(data, case, cfg):
    settings = activation_settings(case, cfg)
    group = data["phases"]["prefill"]
    return (
        data["treatment_sha256"] == digest(settings)
        and settings["pp"] == 1
        and settings["mtp"] == settings["prefix_cache"] == 0
        and (settings["tp"], settings["dp"]) == (group["tp"], group["dp"])
        and group.get("chunks") == chunks.build(group["prompt_lengths"], settings)
    )


def baseline_lengths(case, policy, profile):
    """Only a synchronized, control-bound baseline can steer the first DP draw."""
    if case.get("target_replicas") is not True:
        return None
    if "profile_batch_sha256" in case or "profile_prompts_sha256" in case:
        require(
            bound_sha(case.get("profile_batch_sha256"))
            and bound_sha(case.get("profile_prompts_sha256"))
            and type(profile.get(KEY)) is dict
            and profile[KEY].get("prompts_sha256") == case["profile_prompts_sha256"],
            "native rank inputs differ from calibrated profile batch",
        )
    if KEY not in profile:
        return None
    data = profile[KEY]
    validate(data, policy["profile_sha256"])
    cfg = case["baseline"]
    group = data["phases"]["prefill"]
    require(
        profile["evidence_sha256"] == policy["profile_sha256"]
        and _bound(data, case, cfg)
        and data["synthetic"] is profile["synthetic"]
        and (policy["scope"] == "offline" or not data["synthetic"])
        and data["dominant"] == profile.get("device_dominant", profile["dominant"])
        and all(
            data["consensus"][p] == profile["phases"][p]["dominant"] for p in phase_names(data)
        ),
        "different synchronized baseline",
    )
    return group["prompt_lengths"]


def verify_update(case, policy, profile, request, receipt, row, *, funded):
    """Only a measured treatment may describe the next prefix, never an unused preview."""
    data = receipt.get(KEY)
    enabled = case.get("target_replicas") is True
    if not enabled or "after_profile_sha256" not in receipt:
        require(KEY not in receipt, "unexpected synchronization annotation")
        return
    before = profile.get(KEY)
    validate(before, profile["evidence_sha256"])
    pin = receipt["after_profile_sha256"]
    validate(data, pin)
    cfg = request["treatment"]
    phase = receipt.get("reprofile_phase")
    same = aligned(before, data)
    left, right = (d["phases"]["prefill"] for d in (before, data))
    chunked = CHUNK_SCHEMA in (before["schema"], data["schema"])
    if chunked:
        # A chunked traversal warms up with the whole prompt and one decode.
        # Its single-pass counterpart must have the same logical warmup.
        require(
            all(
                d["schema"] == CHUNK_SCHEMA or d["phases"]["prefill"]["steps"][0]["step"] == 2
                for d in (before, data)
            ),
            "different logical warmup",
        )
    require(
        (funded or policy["scope"] == "offline" and data["synthetic"])
        and profile["evidence_sha256"] == policy["profile_sha256"]
        and _bound(before, case, request["control"])
        and _bound(data, case, cfg)
        and before["workload_sha256"] == data["workload_sha256"]
        and before["prompts_sha256"] == data["prompts_sha256"]
        and before["lease_sha256"] != data["lease_sha256"]
        and before["manifest_sha256"] != data["manifest_sha256"]
        and data["treatment_sha256"] == row.get("profile_treatment_sha256", row["candidate"])
        and data["synthetic"] is before["synthetic"] is profile["synthetic"]
        and (policy["scope"] == "offline" or not data["synthetic"])
        and phase in PHASES
        and left["tp"] * left["dp"] == right["tp"] * right["dp"]
        and left["prompt_lengths"] == right["prompt_lengths"]
        and len(data["phases"]["decode"]["steps"]) == len(before["phases"]["decode"]["steps"])
        and (same or chunked),
        "unpaired, unfunded or mismatched profile feedback",
    )
    row["profile_update"] = context(data, phase, pin)
    if chunked:
        row["profile_update"]["aligned_steps"] = same
    if before["consensus"][phase] == "unknown":
        row["profile_update"]["inconclusive"] = True


def interactions(update, cfg, *, chunked=True):
    """A fixed prefix uses the same covariates for training and both lookahead points."""
    if not update:
        return []
    tp, dp = (math.log2(cfg[k]) for k in ("tp", "dp"))
    chunk = math.log2(1 + cfg["prefill_chunk"]) / 12 if chunked else 0
    clients = math.log2(1 + cfg["concurrency"]) / 8
    features = []
    for p in _names("mixed" in update["phases"]):
        r = update["phases"][p]
        f = r["features"]
        # A mixed window can be sensitive to both prompt shape and decode
        # context. Use the larger skew, never split the observed wall interval.
        projected = max(
            sync.length_skew(update["prompt_lengths"], cfg["dp"], kind)
            for kind in (PHASES if p == "mixed" else (p,))
        )
        features.extend(
            [
                projected,
                tp * r["tp_tail"],
                dp * (r["dp_tail"] - r["load_confounded"]),
                dp * r["load_confounded"],
                clients * r["load_confounded"],
                dp * r["start_skew"],
                tp * r["comm_compute_overlap"],
                tp * f["communication"],
                dp * f["communication"],
                f["compute"] * chunk,
                f["memory"] * math.log2(1 + cfg["kv_cache_gib"]) / 4,
                f["gap"] * int(bool(cfg["graph"])),
            ]
        )
        if "chunk" in r:
            total = r["prefill_tokens"] + r["decode_tokens"]
            features.extend(
                [
                    chunk * r["prefill_tokens"] / total,
                    clients * r["decode_tokens"] / total,
                    dp * math.log2(1 + r["context_tokens"] / total) / 16,
                ]
            )
    return features


def direction(update, cfg):
    """Cold start tie-break. Never turn skewed load into a collective speedup."""
    if not update or update["inconclusive"] or not update.get("aligned_steps", True):
        return 0.0
    phase = update["phase"]
    r = update["phases"][phase]
    if r["dominant"] != r["consensus"] or r["dominant"] != "communication":
        return 0.0
    exposed = r["features"]["communication"]
    gain_hint = exposed * math.log2(r["tp"] / cfg["tp"])
    if gain_hint > 0 and cfg["dp"] > r["dp"]:
        gain_hint *= 1 - sync.length_skew(update["prompt_lengths"], cfg["dp"], phase)
    return gain_hint - r["load_confounded"] * max(0, math.log2(cfg["dp"] / r["dp"]))
