"""Bounded before/after profile collection. Drivers own authorization, clocks and work."""

import argparse
import builtins
from contextlib import contextmanager
from copy import deepcopy
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time

import switch_profile as profile
import switch_profile_chunks as chunks
import switch_profile_export as export
import switch_profile_feedback as feedback
import switch_profile_sync as sync


RECEIPT_LIMIT = 16 * 1024**2
OVERLAP_SCHEMA = "switch-profile-overlap-failure/v1"


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _digest(obj):
    raw = json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def _encode(obj):
    # Hundreds of steps can repeat sixteen slot tuples on every TP rank.
    # Preserve every field and the replay ceiling, dropping only whitespace.
    compact = "mixed" in obj.get("plan", {})
    options = dict(separators=(",", ":")) if compact else dict(indent=2)
    data = json.dumps(obj, sort_keys=True, allow_nan=False, **options).encode()
    if obj.get("status") == "collected":
        _check(len(data) < RECEIPT_LIMIT, "profile receipt exceeds replay limit")
    return data


def _write(path, data):
    with path.open("xb") as stream:
        stream.write(data)


@contextmanager
def torch_npu_capture(raw, run_id, expected_ranks):
    """Single worker, only after the external driver admits the run. Never auto-selected."""
    _check(expected_ranks == 1, "multi-rank drivers must coordinate worker-local contexts")
    from torch_npu import profiler

    with profiler.profile(
        activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
        record_shapes=True,
        profile_memory=False,
        with_stack=False,
        on_trace_ready=profiler.tensorboard_trace_handler(str(Path(raw) / "rank-0")),
    ) as session:
        yield session


def _protocol(
    run_id, identity_sha256, treatment_sha256, expected_ranks, warmup, prefill, decode, mixed=None
):
    _check(isinstance(run_id, str) and re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", run_id), "run id")
    for value in (identity_sha256, treatment_sha256):
        _check(
            isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value) and value != "0" * 64,
            "invalid identity",
        )
    for value, low, high in (
        (expected_ranks, 1, 64),
        (warmup, 1, 16 if mixed is None else chunks.MAX_PASSES + 1),
        (prefill, 1, 16 if mixed is None else chunks.MAX_PASSES),
        (decode, 2, 128),
    ):
        _check(type(value) is int and low <= value <= high, "window budget")
    if mixed is not None:
        _check(
            type(mixed) is int
            and mixed >= 0
            and warmup == prefill + mixed + 1
            and warmup >= 3
            and mixed + decode < chunks.OUTPUT_LIMIT,
            "chunked profiling window budget",
        )
    return dict(
        run_id=run_id,
        identity_sha256=identity_sha256,
        treatment_sha256=treatment_sha256,
        expected_ranks=expected_ranks,
        warmup=warmup,
        prefill=prefill,
        decode=decode,
        **({"mixed": mixed} if mixed is not None else {}),
    )


def _schedule(plan):
    return [
        phase
        for phase in ("warmup", "prefill", "mixed", "decode")
        for _ in range(plan.get(phase, 0))
    ]


def _chunked(layout):
    if layout is None:
        return None
    return chunks.build([p["tokens"] for p in layout["prompts"]], layout["settings"])


def _logical(plan):
    """Keep the original traversal and decode budget when changing the physical chunk size."""
    if "mixed" in plan:
        return dict(warmup=2, prefill=1, decode=plan["decode"])
    return {k: plan[k] for k in ("warmup", "prefill", "decode")}


def _layout(plan, layout):
    """Verify an ordered request partition before accepting uneven rank token counts."""
    settings, prompts = layout["settings"], layout["prompts"]
    tp, dp = settings["tp"], settings["dp"]
    ranks, resources = layout["ranks"], layout["resources"]
    _check(
        set(layout)
        == {
            "settings",
            "prompts",
            "inputs_sha256",
            "grant_sha256",
            "lease_sha256",
            "clock_sha256",
            "ranks",
            "resources",
        }
        and _digest(settings) == plan["treatment_sha256"]
        and all(type(v) is int and v > 0 for v in (tp, dp))
        and settings["pp"] == 1
        and settings["mtp"] == 0
        and settings["prefix_cache"] == 0
        and type(layout["inputs_sha256"]) is list
        and len(layout["inputs_sha256"]) == dp
        and tp * dp == plan["expected_ranks"] == len(resources) == len(set(resources)) == len(ranks)
        and all(type(v) is int and v >= 0 for v in resources)
        and len(prompts) >= dp
        and all(
            set(p) == {"sha256", "tokens"} and type(p["tokens"]) is int and p["tokens"] > 1
            for p in prompts
        )
        and len({r["activation_sha256"] for r in ranks}) == len(ranks),
        "invalid profiling allocation or settings",
    )
    pins = [layout[k] for k in ("grant_sha256", "lease_sha256", "clock_sha256")]
    pins.extend(r["activation_sha256"] for r in ranks)
    if dp > 1:
        pins.extend(r["worker_sha256"] for r in ranks)
        _check(len({r["worker_sha256"] for r in ranks}) == len(ranks), "aliased profile worker")
    pins.extend(p["sha256"] for p in prompts)
    _check(
        all(type(p) is str and re.fullmatch("[a-f0-9]{64}", p) and p != "0" * 64 for p in pins),
        "invalid profiling identity",
    )
    counts = []
    coords = {"rank", "replica", "local_rank", "device", "physical"}
    fields = coords | {"activation_sha256"} | ({"worker_sha256"} if dp > 1 else set())
    for replica in range(dp):
        owns = prompts[replica::dp]
        _check(
            layout["inputs_sha256"][replica] == _digest([p["sha256"] for p in owns]),
            "changed profile prompts",
        )
        counts.append((sum(p["tokens"] for p in owns), len(owns)))
        workers = ranks[replica * tp : (replica + 1) * tp]
        _check({r["device"] for r in workers} == set(range(tp)), "aliased profile device")
        for local, r in enumerate(workers):
            _check(
                set(r) == fields
                and all(type(r[k]) is int for k in coords)
                and (r["rank"], r["replica"], r["local_rank"])
                == (replica * tp + local, replica, local)
                and r["physical"] == resources[replica * tp + r["device"]],
                "changed profiling rank or physical mapping",
            )
    return counts


def _check_rows(
    plan, windows, *, complete=True, layout=None, incremental=False, overlap_failure=False
):
    schedule = _schedule(plan)
    ranks = plan["expected_ranks"]
    if overlap_failure:
        _check(
            not complete and not incremental and layout is not None and windows,
            "missing failed prefix",
        )
    _check(
        len(windows) <= len(schedule) and (not complete or len(windows) == len(schedule)),
        "incomplete steps",
    )
    last = {}
    counts = {}
    loads = _layout(plan, layout) if layout is not None else None
    split = _chunked(layout)
    _check((split is not None) == ("mixed" in plan), "different chunked profile protocol")
    if split is not None:
        _check(
            all(split[k] == plan[k] for k in ("warmup", "prefill", "mixed")),
            "different chunked profile schedule",
        )
        lengths = [p["tokens"] for p in layout["prompts"]]
        dp = layout["settings"]["dp"]
    last_end = 0
    # Prefix checks cover the new frame and its predecessor. Full replay below
    # always starts at zero, including validation of every worker export.
    first = max(0, len(windows) - 2) if incremental and split and not complete else 0
    for index, rows in enumerate(windows[first:], first):
        phase = schedule[index]
        if split:
            expected = chunks.frame(lengths, split, index)
            replicas = [expected[i::dp] for i in range(dp)]
        _check(type(rows) is list and len(rows) == ranks, "missing rank")
        for rank, row in enumerate(rows):
            ints = {"step", "rank", "device", "tokens", "start_ns", "end_ns"}
            _check(
                type(row) is dict
                and set(row) == ints | {"run_id", "phase"} | ({"slots"} if split else set())
                and all(type(row[k]) is int and 0 <= row[k] < 2**63 for k in ints)
                and row["run_id"] == plan["run_id"]
                and row["step"] == index
                and row["phase"] == phase
                and row["rank"] == rank
                and row["start_ns"] < row["end_ns"]
                and row["tokens"] > 0,
                "run, rank, phase or step mismatch",
            )
            if rank in last:
                _check(
                    last[rank]["device"] == row["device"]
                    and last[rank]["end_ns"] <= row["start_ns"],
                    "clock or device changed",
                )
            last[rank] = row
            if loads is None:
                key = index if phase == "warmup" else phase
                _check(
                    counts.setdefault(key, row["tokens"]) == row["tokens"], "unstable token count"
                )
            else:
                worker = layout["ranks"][rank]
                if split:
                    slots = replicas[worker["replica"]]
                    _check(
                        type(row["slots"]) is list
                        and row["slots"] == slots
                        and all(type(n) is int for slot in row["slots"] for n in slot),
                        "profile slot progress differs from scheduler",
                    )
                    tokens = sum(s[1] for s in slots)
                else:
                    fresh = phase == "prefill" or (phase == "warmup" and index % 2 == 0)
                    tokens = loads[worker["replica"]][0 if fresh else 1]
                _check(
                    worker["device"] == row["device"] and row["tokens"] == tokens,
                    "profile tokens differ from actual replica workload",
                )
        if loads is not None:
            _check(
                last_end <= min(r["start_ns"] for r in rows),
                "profiling steps do not overlap across replicas",
            )
            if overlap_failure and index == len(windows) - 1:
                cfg = layout["settings"]
                sync.check_replica_skew(cfg["tp"], cfg["dp"], rows)
            else:
                _check(
                    max(r["start_ns"] for r in rows) < min(r["end_ns"] for r in rows),
                    "profiling steps do not overlap across replicas",
                )
            last_end = max(r["end_ns"] for r in rows)


def verify_overlap_failure(raw):
    """Replay the entire failed prefix, without accepting it as a capture or analysis."""
    try:
        _check(type(raw) is dict, "malformed replica overlap failure")
        record = dict(raw)
        pin = record.pop("receipt_sha256")
        proof = record["overlap_failure"]
        plan = _protocol(**record["plan"])
        windows, completed = proof["windows"], record["completed_steps"]
        _check(
            set(record)
            == set(
                "schema status stage plan error_type completed_steps deployment_permitted overlap_failure".split()
            )
            and record["schema"] == "switch-reprofile/v1"
            and record["status"] == "failed"
            and record["deployment_permitted"] is False
            and record["error_type"] == "ValueError"
            and pin == _digest(record)
            and proof["schema"] == OVERLAP_SCHEMA
            and proof["reason"] == "cross_replica_skew"
            and proof["plan_sha256"] == _digest(plan) == _digest(record["plan"])
            and set(proof) - {"cleanup_error_type"}
            == {"schema", "reason", "plan_sha256", "layout", "windows"}
            and type(windows) is list
            and type(completed) is int
            and 0 <= completed == len(windows) - 1 < len(_schedule(plan))
            and record["stage"] == _schedule(plan)[completed],
            "invalid replica overlap failure",
        )
        if "cleanup_error_type" in proof:
            category = getattr(builtins, proof["cleanup_error_type"], None)
            _check(
                record["stage"] != "warmup"
                and isinstance(category, type)
                and issubclass(category, Exception),
                "invalid failed export category",
            )
        _check_rows(plan, windows, complete=False, layout=proof["layout"], overlap_failure=True)
        return proof
    except (KeyError, TypeError, IndexError, AttributeError, ArithmeticError):
        raise ValueError("malformed replica overlap failure") from None


def _write_steps(file, plan, windows, layout):
    table = csv.writer(file)
    fields = ["rank", "step", "start_ns", "end_ns", "phase", "tokens"]
    table.writerow(fields)
    for batch in windows[plan["warmup"] :]:
        # The shared steps.csv tag denotes the global work for this step.
        # Count each replica once. The original per-rank scheduler rows,
        # clock boundaries and worker exports stay intact in the receipt.
        if layout is not None:
            total = sum(row["tokens"] for row in batch[:: layout["settings"]["tp"]])
        for window in batch:
            if layout is not None:
                window = dict(window, tokens=total)
            table.writerow([window[k] for k in fields])


def _check_exports(plan, windows, layout, exports, hashes):
    ranks = plan["expected_ranks"]
    _check(
        type(exports) is list and len(exports) == ranks == len(set(hashes)),
        "missing worker exports",
    )
    for i, (worker, proof) in enumerate(zip(layout["ranks"], exports)):
        original = [
            dict(
                rows[i],
                rank=worker["local_rank"],
                clock_sha256=layout["clock_sha256"],
                activation_sha256=worker["activation_sha256"],
            )
            for rows in windows[plan["warmup"] :]
        ]
        expected = dict(
            rank=i,
            device=worker["device"],
            run_id=plan["run_id"],
            closed=True,
            activation_sha256=worker["activation_sha256"],
            csv_sha256=hashes[i],
            steps_sha256=_digest(original),
        )
        if layout["settings"]["dp"] > 1:
            expected.update(
                {k: worker[k] for k in ("physical", "local_rank", "replica", "worker_sha256")}
            )
        _check(_digest(expected) == _digest(proof), "local profiling windows or export changed")


def _analyze(raw, plan, windows, *, layout=None, exports=None):
    """Rebuild a private normalized view, keeping every rank's local clock independent."""
    _check_rows(plan, windows, layout=layout)
    ranks = plan["expected_ranks"]
    _check(
        not raw.is_symlink()
        and raw.is_dir()
        and raw.resolve() == raw.absolute()
        and {p.name for p in raw.iterdir()} == {f"rank-{i}" for i in range(ranks)},
        "rank export layout",
    )
    hashes = []
    family = None
    size = 0
    with tempfile.TemporaryDirectory() as work:
        view = Path(work)
        with (view / "steps.csv").open("x", newline="", encoding="utf-8") as file:
            _write_steps(file, plan, windows, layout)
        for rank in range(ranks):
            folder = raw / f"rank-{rank}"
            _check(folder.is_dir() and folder.resolve() == folder.absolute(), "unsafe rank path")
            files = sorted(folder.rglob("*.csv"))
            for key in profile.ms.FAMILIES:
                found = [p for p in files if p.name.lower().startswith(key)]
                if found:
                    break
            _check(len(found) == 1 and family in (None, key), "missing or mixed task export")
            family = key
            (path,) = found
            _check(path.is_file() and path.resolve() == path.absolute(), "unsafe task path")
            size += path.stat().st_size
            _check(size <= 512 * 1024**2, "export budget exceeded")
            sha = profile._sha(path)
            if layout is not None:
                worker = layout["ranks"][rank]
                export.validate(
                    path,
                    device=worker["device"],
                    local_rank=worker["local_rank"],
                    windows=[batch[rank] for batch in windows[plan["warmup"] :]],
                )
            hashes.append(sha)
            target = view / f"{family}_{rank}.csv"
            with (
                path.open(encoding="utf-8-sig", newline="") as src,
                target.open("x", encoding="utf-8", newline="") as dst,
            ):
                reader = csv.reader(src, strict=True)
                header = next(reader)
                writer = csv.writer(dst)
                writer.writerow(header)
                headers = profile.ms.headers(iter([header]))
                device = profile.ms.field(
                    headers, "deviceid", "device", "rankid", "rank", required=True
                )
                for row in reader:
                    if not row:
                        continue
                    if layout is None:
                        _check(
                            profile.ms.integer(row[device]) == windows[0][rank]["device"],
                            "export device mismatch",
                        )
                        row[device] = rank
                    else:
                        for k in ("deviceid", "device", "rankid", "rank"):
                            if k in headers:
                                row[headers[k]] = rank
                    writer.writerow(row)
            _check(sha == profile._sha(path), "concurrent export")
        report = profile.analyze(view, expected_ranks=ranks, synchronized_layout=layout)
    _check(
        report["observed_ranks"] == ranks
        and set(report["phases"]) == set(_schedule(plan)) - {"warmup"}
        and not report["ignored"].get("untimed"),
        "invalid phase evidence",
    )
    record = dict(
        schema="switch-reprofile/v1",
        status="collected",
        plan=plan,
        windows=windows,
        raw_sha256=hashes,
        profile=report,
        collector_sha256=profile._sha(Path(__file__)),
        analyzer_sha256=profile._sha(Path(profile.__file__)),
        deployment_permitted=False,
    )
    if layout is not None:
        _check_exports(plan, windows, layout, exports, hashes)
        record.update(layout=layout, exports=exports)
    return dict(record, receipt_sha256=_digest(record))


def collect(
    out,
    *,
    run_id,
    identity_sha256,
    treatment_sha256,
    expected_ranks,
    step,
    capture,
    warmup=2,
    prefill=1,
    decode=4,
    timeout_s=120,
):
    """One bounded run. A failed export is evidence and never an empty success."""
    plan = _protocol(
        run_id, identity_sha256, treatment_sha256, expected_ranks, warmup, prefill, decode
    )
    _check(type(timeout_s) in (float, int) and 0 < timeout_s <= 600, "timeout budget")
    root = Path(os.path.abspath(out))
    _check(root.resolve() == root, "unsafe output path")
    root.mkdir(parents=True, exist_ok=False)
    raw = root / "raw"
    raw.mkdir()
    windows = []
    layout = deepcopy(getattr(step, "profile_layout", None))
    stage = "warmup"
    deadline = time.monotonic() + timeout_s

    def check_time():
        if time.monotonic() >= deadline:
            raise TimeoutError("profile budget exhausted")

    def execute(index):
        nonlocal stage
        stage = _schedule(plan)[index]
        check_time()
        result = step(run_id, stage, index)
        check_time()
        _check(type(result) is list and len(result) == expected_ranks, "rank count")
        windows.append(sorted(deepcopy(result), key=lambda row: row["rank"]))
        _check_rows(plan, windows, complete=False, layout=layout, incremental=True)

    try:
        split = _chunked(layout)
        if split:
            _check((warmup, prefill) == (2, 1), "multi-step profile needs one full traversal")
            plan = _protocol(
                run_id,
                identity_sha256,
                treatment_sha256,
                expected_ranks,
                split["warmup"],
                split["prefill"],
                decode,
                mixed=split["mixed"],
            )
            warmup = plan["warmup"]
            _check_rows(plan, [], complete=False, layout=layout)
        for i in range(warmup):
            execute(i)
        stage = "start"
        check_time()
        with capture(raw, run_id, expected_ranks) as session:
            for i in range(warmup, len(_schedule(plan))):
                execute(i)
                if session is not None:
                    session.step()
            stage = "export"
        _check(stage == "export", "capture suppressed an incomplete step")
        check_time()
        stage = "analyze"
        exports = None
        if layout is not None:
            _check(session is step and layout == step.profile_layout, "changed profiling owner")
            exports = deepcopy(session.exports)
        record = _analyze(raw, plan, windows, layout=layout, exports=exports)
        data = _encode(record)
        check_time()
    except Exception as exc:
        record = dict(
            schema="switch-reprofile/v1",
            status="failed",
            stage=stage,
            plan=plan,
            error_type=type(exc).__name__,
            completed_steps=len(windows),
            deployment_permitted=False,
        )
        if (
            type(exc) is ValueError
            and layout is not None
            and type(getattr(step, "failed_frame", None)) is list
            and callable(getattr(step, "overlap_receipt", None))
        ):
            proof = step.overlap_receipt(record, layout, windows)
            if proof is not None:
                record["overlap_failure"] = proof
        record["receipt_sha256"] = _digest(record)
        data = _encode(record)
    _write(root / "receipt.json", data)
    if record["status"] == "collected" and session is step:
        completed = getattr(step, "profile_collected", None)
        if callable(completed):
            completed(record)
    return record


def _read(folder):
    root = Path(os.path.abspath(folder))
    path = root / "receipt.json"
    _check(
        path.resolve() == path and path.is_file() and path.stat().st_size < RECEIPT_LIMIT,
        "invalid receipt",
    )
    receipt = json.loads(path.read_bytes())
    _check(receipt["status"] == "collected", "failed collection")
    replay = _analyze(
        root / "raw",
        _protocol(**receipt["plan"]),
        receipt["windows"],
        layout=receipt.get("layout"),
        exports=receipt.get("exports"),
    )
    _check(_digest(receipt) == _digest(replay), "changed receipt or task data")
    return replay


def pair(before, after, *, target="decode", goal_met=False):
    """Reanalyze both raw exports. An independent gate must supply goal_met."""
    _check(target in ("prefill", "decode") and type(goal_met) is bool, "invalid goal")
    try:
        a, b = _read(before), _read(after)
        for key in ("run_id", "treatment_sha256"):
            _check(a["plan"][key] != b["plan"][key], "replayed run or treatment")
        for key in ("identity_sha256", "expected_ranks"):
            _check(a["plan"][key] == b["plan"][key], "different capture identity")
        _check(_logical(a["plan"]) == _logical(b["plan"]), "different traversal or decode budget")
        segmented = any("mixed" in r["plan"] for r in (a, b))
        cross = False
        if "layout" in a or "layout" in b:
            x, y = a["layout"], b["layout"]
            _check(
                all(x[k] == y[k] for k in ("resources", "grant_sha256", "prompts", "clock_sha256"))
                and x["lease_sha256"] != y["lease_sha256"]
                and not {r["activation_sha256"] for r in x["ranks"]}.intersection(
                    r["activation_sha256"] for r in y["ranks"]
                ),
                "different profiling workload, resources or reused activation",
            )
            cross = x["settings"]["dp"] != y["settings"]["dp"]
            if not cross:
                _check(
                    [r["device"] for r in x["ranks"]] == [r["device"] for r in y["ranks"]],
                    "profile rank device changed",
                )
        if not cross and not segmented:
            for x, y in zip(a["windows"], b["windows"]):
                _check(
                    [(r["device"], r["tokens"]) for r in x]
                    == [(r["device"], r["tokens"]) for r in y],
                    "rank, device or token count changed",
                )
        left, right = a["profile"], b["profile"]
        _check(
            left["source"] == right["source"]
            and left["synthetic"] == right["synthetic"]
            and left["evidence_sha256"] != right["evidence_sha256"]
            and not set(a["raw_sha256"]).intersection(b["raw_sha256"]),
            "reused rank export or mixed sources",
        )
    except (
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        OSError,
        ArithmeticError,
        csv.Error,
        StopIteration,
    ) as exc:
        return dict(
            status="failed",
            error_type=type(exc).__name__,
            next_round=False,
            next_action="inspect_failure",
            shifted=None,
            deployment_permitted=False,
        )
    aligned = not segmented or feedback.aligned(left[feedback.KEY], right[feedback.KEY])
    phases = {}
    for phase in ("prefill", "mixed", "decode"):
        old, new = left["phases"].get(phase), right["phases"].get(phase)
        if old is None and new is None:
            continue
        first, second = old and old["dominant"], new and new["dominant"]
        phases[phase] = dict(
            before=first,
            after=second,
            shifted=None if not aligned or "unknown" in (first, second) else first != second,
            fraction_delta=(
                {k: new["features"][k] - old["features"][k] for k in profile.FEATURES}
                if aligned
                else None
            ),
        )
        if "layout" in a:
            phases[phase][feedback.KEY] = dict(
                before=feedback.phase_summary(left[feedback.KEY], phase) if old else None,
                after=feedback.phase_summary(right[feedback.KEY], phase) if new else None,
                causal_gain_proven=False,
            )
    focus = phases[target]
    uncertain = focus["shifted"] is None
    return dict(
        schema="switch-reprofile-pair/v1",
        status="inconclusive" if uncertain else "compared",
        target=target,
        phases=phases,
        **({"aligned_steps": aligned} if segmented else {}),
        **focus,
        next_round=uncertain or not goal_met,
        next_action="review_schedule"
        if not aligned
        else ("recapture" if uncertain else ("stop" if goal_met else "replan")),
        identity_sha256=a["plan"]["identity_sha256"],
        before_treatment_sha256=a["plan"]["treatment_sha256"],
        after_treatment_sha256=b["plan"]["treatment_sha256"],
        before_sha256=a["receipt_sha256"],
        after_sha256=b["receipt_sha256"],
        synthetic=left["synthetic"],
        deployment_permitted=False,
    )


def retained(case, comparison):
    """Keep ambiguous but independently released synchronized profiles for review."""
    return comparison["status"] == "compared" or (
        comparison["status"] == "inconclusive"
        and case.get("target_replicas") is True
        and feedback.KEY in comparison
    )


def reprofile(
    before,
    out,
    *,
    run_id,
    identity_sha256,
    treatment_sha256,
    step,
    capture,
    target="decode",
    goal_met=False,
    timeout_s=120,
):
    """Reacquire once under the original workload and compare. Never launch another trial."""
    baseline = _read(before)
    plan = baseline["plan"]
    _check(
        plan["identity_sha256"] == identity_sha256
        and plan["run_id"] != run_id
        and plan["treatment_sha256"] != treatment_sha256
        and target in ("prefill", "decode")
        and type(goal_met) is bool,
        "baseline identity, treatment or target mismatch",
    )
    after = collect(
        out,
        run_id=run_id,
        identity_sha256=identity_sha256,
        treatment_sha256=treatment_sha256,
        step=step,
        capture=capture,
        timeout_s=timeout_s,
        expected_ranks=plan["expected_ranks"],
        **_logical(plan),
    )
    result = pair(before, out, target=target, goal_met=goal_met)
    if result["status"] != "failed":
        _check(
            result["before_sha256"] == baseline["receipt_sha256"]
            and result["after_sha256"] == after["receipt_sha256"],
            "capture changed during paired trial",
        )
    _write(Path(os.path.abspath(out)) / "pair.json", _encode(result))
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["pair"])
    cli.add_argument("before", type=Path)
    cli.add_argument("after", type=Path)
    cli.add_argument("--target", choices=["prefill", "decode"], default="decode")
    args = cli.parse_args()
    result = pair(args.before, args.after, target=args.target)
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(2 if result["status"] == "failed" else 0)
