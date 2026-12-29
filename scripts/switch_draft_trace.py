"""Rebuild offline speculative decode summaries from private paired token records."""

from collections import Counter

import switch_speculation as spec
from switch_trial import digest, require

SCHEMA = "switch-draft-trace/v1"
_REQUEST = "id prompt_sha256 input_tokens first_token first_ns finish"
_MAX_NS = 2**63 - 1


def _fields(row, keys):
    require(isinstance(row, dict) and set(row) == set(keys.split()), "invalid draft trace fields")


def _token(value, vocab):
    return spec._int(value, 0, vocab - 1)


def _vocab(value, model):
    declared = model.get("vocab_size", 2**31 if value is None else value)
    require(
        spec._int(declared, 1, 2**31)
        and (value is None or (type(value) is int and value == declared)),
        "invalid or mismatched draft vocabulary",
    )
    return declared


def _time(value):
    return spec._int(value, 1, _MAX_NS)


def _requests(arm, cfg, runtime, width, seen):
    _fields(arm, "sample_sha256 settings runtime_sha256 requests")
    spec._claim(seen, arm["sample_sha256"])
    rows = arm["requests"]
    require(
        arm["runtime_sha256"] == runtime
        and digest(arm["settings"]) == digest(cfg)
        and isinstance(rows, list)
        and len(rows) == width,
        "draft arm identity, settings or cohort drift",
    )
    return rows


def _start(row, ref, inputs, field, vocab):
    _fields(row, _REQUEST + " " + field)
    require(
        type(row["id"]) is type(ref["id"])
        and row["id"] == ref["id"]
        and row["prompt_sha256"] == ref["prompt_sha256"]
        and type(row["input_tokens"]) is int
        and row["input_tokens"] == inputs
        and row["finish"] == "stop"
        and _token(row["first_token"], vocab)
        and _time(row["first_ns"])
        and isinstance(row[field], list),
        "wrong draft request, prefill or termination",
    )
    return row["first_ns"]


def _native(row, ref, inputs, limit, exact, vocab):
    last = _start(row, ref, inputs, "steps", vocab)
    output = [row["first_token"]]
    require(
        1 <= len(row["steps"]) < limit and (not exact or len(row["steps"]) + 1 == limit),
        "wrong native output length",
    )
    for step in row["steps"]:
        _fields(step, "token end_ns")
        require(
            _token(step["token"], vocab) and _time(step["end_ns"]) and last < step["end_ns"],
            "invalid native token or clock",
        )
        output.append(step["token"])
        last = step["end_ns"]
    require(digest(output) == ref["answer_sha256"], "native output differs from reference")
    return output, last


def _treatment(row, ref, inputs, depth, native, bins, counts, vocab):
    last = _start(row, ref, inputs, "rounds", vocab)
    require(
        row["first_token"] == native[0] and 1 <= len(row["rounds"]) < len(native),
        "treatment prefill or verification count mismatch",
    )
    cursor = 1
    for event in row["rounds"]:
        _fields(event, "draft verified accepted emitted rollback draft_end_ns end_ns")
        draft, verified, emitted = (event[k] for k in ("draft", "verified", "emitted"))
        remaining = len(native) - cursor
        require(
            remaining > 0
            and all(isinstance(t, list) for t in (draft, verified, emitted))
            and len(draft) <= depth
            and len(verified) == min(remaining, len(draft) + 1)
            and 1 <= len(emitted) <= len(verified)
            and all(_token(t, vocab) for seq in (draft, verified, emitted) for t in seq),
            "invalid draft, verification width or token",
        )
        middle, end = event["draft_end_ns"], event["end_ns"]
        require(
            _time(middle) and _time(end) and last <= middle < end and (not draft or last < middle),
            "invalid draft or verification clock",
        )
        # Predictions after the first rejection are conditioned on a discarded
        # branch. They cannot be counted even if they agree with the draft.
        accepted = 0
        for guess, target in zip(draft, verified):
            if guess != target:
                break
            accepted += 1
        require(
            type(event["accepted"]) is int
            and event["accepted"] == accepted
            and type(event["rollback"]) is int
            and event["rollback"] == len(draft) - accepted,
            "incorrect accepted prefix or draft rollback",
        )
        count = min(remaining, accepted + 1)
        require(
            emitted == verified[:count] == native[cursor : cursor + count],
            "wrong verified correction, bonus or committed output",
        )
        bins[remaining, len(draft), accepted] += 1
        counts["draft_ns"] += middle - last
        counts["verify_ns"] += end - middle
        counts["rollback"] += len(draft) - accepted
        counts["fallback_rounds"] += int(not draft)
        cursor += count
        last = end
    require(cursor == len(native), "incomplete verified output")
    return last


def _rebuild(raw, settings, runtime, reference, inputs, limit, mode, seen, vocab):
    _fields(raw, "native treatment")
    require(
        isinstance(settings, dict)
        and spec._int(settings.get("mtp"), 1, 32)
        and spec._sha(runtime)
        and spec._int(inputs)
        and spec._int(limit, 2)
        and mode in ("exact", "natural")
        and isinstance(reference, list)
        and 1 <= len(reference) <= 65536,
        "invalid draft run contract",
    )
    width = len(reference)
    baseline = _requests(raw["native"], dict(settings, mtp=0), runtime, width, seen)
    candidate = _requests(raw["treatment"], settings, runtime, width, seen)
    counts, bins, ids = Counter(), Counter(), set()
    native_end = treated_end = 0
    for ref, ctrl, trial in zip(reference, baseline, candidate):
        _fields(ref, "id prompt_sha256 answer_sha256")
        require(
            type(ref["id"]) in (int, str)
            and str(ref["id"]).strip()
            and ref["id"] not in ids
            and spec._sha(ref["prompt_sha256"])
            and spec._sha(ref["answer_sha256"]),
            "invalid draft reference or repeated request id",
        )
        ids.add(ref["id"])
        output, end = _native(ctrl, ref, inputs, limit, mode == "exact", vocab)
        native_end = max(native_end, end)
        counts["native_ns"] += end - ctrl["first_ns"]
        counts["native_steps"] += len(output) - 1
        finish = _treatment(trial, ref, inputs, settings["mtp"], output, bins, counts, vocab)
        treated_end = max(treated_end, finish)
    native_start = min(r["first_ns"] for r in baseline)
    treated_start = min(r["first_ns"] for r in candidate)
    require(
        native_end <= treated_start or treated_end <= native_start,
        "native and draft measurements overlap",
    )
    n = sum(bins.values())
    # Normalize per request-step, never use these costs as wall-clock TPS.
    # Round native down and treatment components up to avoid optimism.
    run = dict(
        sample_sha256=digest(raw),
        native_step_ns=counts["native_ns"] // counts["native_steps"],
        draft_round_ns=(counts["draft_ns"] + n - 1) // n,
        verify_round_ns=(counts["verify_ns"] + n - 1) // n,
        histogram=[
            dict(remaining=r, proposed=p, accepted=a, rounds=bins[r, p, a])
            for r, p, a in sorted(bins, key=lambda t: (-t[0], t[1], t[2]))
        ],
    )
    totals = spec._run(run, settings["mtp"], width, limit - 1, mode == "exact")
    audit = dict(
        requests=width,
        rounds=n,
        proposals=totals["proposals"],
        accepted=totals["accepted"],
        rollback=counts["rollback"],
        fallback_rounds=counts["fallback_rounds"],
    )
    window = (
        min(native_start, treated_start),
        max(native_end, treated_end),
        native_start < treated_start,
    )
    return run, audit, window


def summarize_run(
    raw,
    *,
    settings,
    runtime_sha256,
    reference,
    input_tokens,
    output_tokens,
    output_mode="exact",
    vocab_size=None,
):
    """Recompute a single repetition for review. Never write prompts, tokens or approvals."""
    run, _, _ = _rebuild(
        raw,
        settings,
        runtime_sha256,
        reference,
        input_tokens,
        output_tokens,
        output_mode,
        set(),
        _vocab(vocab_size, {}),
    )
    return run


def verify(case, trace, *, vocab_size=None):
    """Audit the entire frozen history. Raw records never leave the supplied in-memory trace."""
    spec.validate(case)
    vocab = _vocab(vocab_size, case["model"])
    _fields(trace, "schema packets")
    config = case.get("speculation", {})
    history = config.get("history")
    require(
        trace["schema"] == SCHEMA
        and history
        and isinstance(trace["packets"], list)
        and len(trace["packets"]) == len(history),
        "missing or extra draft trace packets",
    )
    index = {digest(w): i for i, w in enumerate(case["workloads"])}
    reserved = spec.evidence_ids(case) | set(config["references"]) | {config["runtime_sha256"]}
    seen, fingerprints, totals = reserved.copy(), set(), Counter()
    for packet, expected in zip(trace["packets"], history):
        _fields(packet, "context_sha256 settings workload_sha256 measured_on reference runs")
        data = expected["payload"]
        i = index[data["workload_sha256"]]
        work = case["workloads"][i]
        width = work["batch"] if case.get("traffic") is None else case["traffic"][i]["concurrency"]
        refs = packet["reference"]
        require(
            all(packet[k] == data[k] for k in ("context_sha256", "workload_sha256", "measured_on"))
            and digest(packet["settings"]) == digest(data["settings"])
            and isinstance(refs, list)
            and len(refs) == width
            and digest(refs) == config["references"][i]
            and isinstance(packet["runs"], list)
            and len(packet["runs"]) == len(data["runs"]),
            "draft trace context, workload, references or repetitions drift",
        )
        previous = 0
        for j, (raw, stored) in enumerate(zip(packet["runs"], data["runs"])):
            run, audit, (start, end, native_first) = _rebuild(
                raw,
                data["settings"],
                config["runtime_sha256"],
                refs,
                work["input_tokens"],
                work["output_tokens"],
                config["output_mode"],
                seen,
                vocab,
            )
            require(
                start >= previous and native_first == (j % 2 == 0),
                "draft pair order or clock drift",
            )
            previous = end
            for name in ("native", "treatment"):
                # Changing the sample label alone is not a new acquisition.
                spec._claim(fingerprints, digest(raw[name]["requests"]))
            require(digest(run) == digest(stored), "draft run differs from reviewed statistics")
            totals.update(audit)
            totals["runs"] += 1
        require(digest(packet) == data["evidence_sha256"], "unbound private draft packet")
    return dict(
        schema="switch-draft-audit/v1",
        scope="offline",
        service_evidence=False,
        trace_sha256=digest(trace),
        packets=len(history),
        sample_ids=sorted(seen - reserved),
        device_requested=False,
        deployment_permitted=False,
        **totals,
    )
