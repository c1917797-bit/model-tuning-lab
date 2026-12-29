"""Bounded before/after profile collection. Drivers own authorization, clocks and work."""

import argparse
from contextlib import contextmanager
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time

import switch_profile as profile


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _digest(obj):
    raw = json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def _write(path, obj):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(obj, stream, sort_keys=True, allow_nan=False, indent=2)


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


def _protocol(run_id, identity_sha256, treatment_sha256, expected_ranks, warmup, prefill, decode):
    _check(isinstance(run_id, str) and re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", run_id), "run id")
    for value in (identity_sha256, treatment_sha256):
        _check(
            isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value) and value != "0" * 64,
            "invalid identity",
        )
    for value, low, high in (
        (expected_ranks, 1, 64),
        (warmup, 1, 16),
        (prefill, 1, 16),
        (decode, 2, 128),
    ):
        _check(type(value) is int and low <= value <= high, "window budget")
    return dict(
        run_id=run_id,
        identity_sha256=identity_sha256,
        treatment_sha256=treatment_sha256,
        expected_ranks=expected_ranks,
        warmup=warmup,
        prefill=prefill,
        decode=decode,
    )


def _schedule(plan):
    return [phase for phase in ("warmup", "prefill", "decode") for _ in range(plan[phase])]


def _check_rows(plan, windows, *, complete=True):
    schedule = _schedule(plan)
    ranks = plan["expected_ranks"]
    _check(
        len(windows) <= len(schedule) and (not complete or len(windows) == len(schedule)),
        "incomplete steps",
    )
    last = {}
    counts = {}
    for index, rows in enumerate(windows):
        phase = schedule[index]
        _check(type(rows) is list and len(rows) == ranks, "missing rank")
        for rank, row in enumerate(rows):
            ints = {"step", "rank", "device", "tokens", "start_ns", "end_ns"}
            _check(
                type(row) is dict
                and set(row) == ints | {"run_id", "phase"}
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
            key = index if phase == "warmup" else phase
            _check(counts.setdefault(key, row["tokens"]) == row["tokens"], "unstable token count")


def _analyze(raw, plan, windows):
    """Rebuild a private normalized view, keeping every rank's local clock independent."""
    _check_rows(plan, windows)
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
            table = csv.writer(file)
            fields = ["rank", "step", "start_ns", "end_ns", "phase", "tokens"]
            table.writerow(fields)
            for batch in windows[plan["warmup"] :]:
                for window in batch:
                    table.writerow([window[k] for k in fields])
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
                    _check(
                        profile.ms.integer(row[device]) == windows[0][rank]["device"],
                        "export device mismatch",
                    )
                    row[device] = rank
                    writer.writerow(row)
            _check(sha == profile._sha(path), "concurrent export")
        report = profile.analyze(view, expected_ranks=ranks)
    _check(
        report["observed_ranks"] == ranks
        and set(report["phases"]) == {"prefill", "decode"}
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
        windows.append(sorted([dict(row) for row in result], key=lambda row: row["rank"]))
        _check_rows(plan, windows, complete=False)

    try:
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
        record = _analyze(raw, plan, windows)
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
        record["receipt_sha256"] = _digest(record)
    _write(root / "receipt.json", record)
    return record


def _read(folder):
    root = Path(os.path.abspath(folder))
    path = root / "receipt.json"
    _check(
        path.resolve() == path and path.is_file() and path.stat().st_size < 16 * 1024**2,
        "invalid receipt",
    )
    receipt = json.loads(path.read_bytes())
    _check(receipt["status"] == "collected", "failed collection")
    replay = _analyze(root / "raw", _protocol(**receipt["plan"]), receipt["windows"])
    _check(_digest(receipt) == _digest(replay), "changed receipt or task data")
    return replay


def pair(before, after, *, target="decode", goal_met=False):
    """Reanalyze both raw exports. An independent gate must supply goal_met."""
    _check(target in ("prefill", "decode") and type(goal_met) is bool, "invalid goal")
    try:
        a, b = _read(before), _read(after)
        for key in ("run_id", "treatment_sha256"):
            _check(a["plan"][key] != b["plan"][key], "replayed run or treatment")
        for key in ("identity_sha256", "expected_ranks", "warmup", "prefill", "decode"):
            _check(a["plan"][key] == b["plan"][key], "different capture identity")
        for x, y in zip(a["windows"], b["windows"]):
            _check(
                [(r["device"], r["tokens"]) for r in x] == [(r["device"], r["tokens"]) for r in y],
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
    phases = {}
    for phase in ("prefill", "decode"):
        old, new = left["phases"][phase], right["phases"][phase]
        first, second = old["dominant"], new["dominant"]
        phases[phase] = dict(
            before=first,
            after=second,
            shifted=None if "unknown" in (first, second) else first != second,
            fraction_delta={k: new["features"][k] - old["features"][k] for k in profile.FEATURES},
        )
    focus = phases[target]
    uncertain = focus["shifted"] is None
    return dict(
        schema="switch-reprofile-pair/v1",
        status="inconclusive" if uncertain else "compared",
        target=target,
        phases=phases,
        **focus,
        next_round=uncertain or not goal_met,
        next_action="recapture" if uncertain else ("stop" if goal_met else "replan"),
        identity_sha256=a["plan"]["identity_sha256"],
        before_treatment_sha256=a["plan"]["treatment_sha256"],
        after_treatment_sha256=b["plan"]["treatment_sha256"],
        before_sha256=a["receipt_sha256"],
        after_sha256=b["receipt_sha256"],
        synthetic=left["synthetic"],
        deployment_permitted=False,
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
        **{k: plan[k] for k in ("expected_ranks", "warmup", "prefill", "decode")},
    )
    result = pair(before, out, target=target, goal_met=goal_met)
    if result["status"] != "failed":
        _check(
            result["before_sha256"] == baseline["receipt_sha256"]
            and result["after_sha256"] == after["receipt_sha256"],
            "capture changed during paired trial",
        )
    _write(Path(os.path.abspath(out)) / "pair.json", result)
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
