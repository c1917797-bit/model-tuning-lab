"""Batch-16 stream collector. This module has no transport or launcher.

The owner supplies a live activation context and a bounded streaming callback.
Neither callable comes from the case, a plugin path, a report or a language model.
"""

from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from copy import deepcopy
import threading
import time
import uuid

from switch_memory import require_service_data
from switch_trial import digest, require
from switch_tuning import (
    ROOT,
    bound_sha,
    check_case,
    evaluate,
    external_stream,
    metrics,
    plan,
    positive,
)

BATCH = 16


def _reference(case, rows):
    check_case(case)
    require(
        case["protocol"] == "paired-stream-v1" and case["target"]["batch"] == BATCH,
        "capture requires paired-stream-v1 batch 16",
    )
    require(
        isinstance(rows, list) and len(rows) == BATCH and digest(rows) == case["dataset_sha256"],
        "reference drift",
    )
    for row in rows:
        require(
            set(row) == {"id", "prompt_sha256", "answer_sha256"}
            and type(row["id"]) in (str, int)
            and str(row["id"]).strip()
            and bound_sha(row["prompt_sha256"])
            and bound_sha(row["answer_sha256"]),
            "invalid reference",
        )
    require(len({x["id"] for x in rows}) == BATCH, "repeated request id")


def _activation(data, sample_id, cfg, runtime, seen):
    require(
        isinstance(data, dict)
        and bound_sha(sample_id)
        and sample_id not in seen
        and data.get("sample_id") == sample_id
        and data.get("runtime_sha256") == runtime
        and digest(data.get("activation")) == digest(cfg)
        and bound_sha(data.get("proof_sha256"))
        and data["proof_sha256"] != sample_id
        and data["proof_sha256"] not in seen,
        "missing, stale or repeated activation proof",
    )
    seen.update((sample_id, data["proof_sha256"]))


def _batch(stream, sample_id, reference, target, timeout):
    width = len(reference)
    require(width == target["batch"] and 1 <= width <= 128, "invalid streaming cohort")
    stop = threading.Event()
    start = None

    def release():
        nonlocal start
        start = time.perf_counter_ns()

    barrier = threading.Barrier(width, action=release, timeout=timeout)

    def capture(ref):
        barrier.wait()
        deadline = start + int(timeout * 1e9)
        first = last = end = final = None
        tokens = []
        events = iter(stream(ref["id"], sample_id, deadline, stop))
        try:
            for event in events:
                now = time.perf_counter_ns()
                require(now < deadline and not stop.is_set(), "batch cancelled or expired")
                require(isinstance(event, dict) and final is None, "invalid or late event")
                if set(event) == {"token_id"}:
                    token = event["token_id"]
                    require(
                        type(token) is int and token >= 0 and len(tokens) < target["output_tokens"],
                        "invalid token or overrun",
                    )
                    if not tokens:
                        first = now
                    last = now
                    tokens.append(token)
                else:
                    require(
                        set(event) == {"id", "sample_id", "input_tokens", "finish", "prompt_sha256"}
                        and type(event["id"]) is type(ref["id"])
                        and event["id"] == ref["id"]
                        and event["sample_id"] == sample_id
                        and event["finish"] in ("stop", "length")
                        and event["prompt_sha256"] == ref["prompt_sha256"]
                        and type(event["input_tokens"]) is int
                        and event["input_tokens"] == target["input_tokens"],
                        "wrong stream or invalid completion",
                    )
                    final, end = dict(event), now
        finally:
            if hasattr(events, "close"):
                events.close()
        require(
            final is not None and len(tokens) >= 2 and time.perf_counter_ns() < deadline,
            "incomplete stream",
        )
        return dict(
            id=ref["id"],
            prompt_sha256=final["prompt_sha256"],
            input_tokens=final["input_tokens"],
            tokens=len(tokens),
            finish=final["finish"],
            answer_sha256=digest(tokens),
            first_ms=(first - start) / 1e6,
            last_ms=(last - start) / 1e6,
            end_ms=(end - start) / 1e6,
        )

    # Do not let the owner tear down an endpoint while a worker is still using
    # it. The callback must enforce the absolute deadline on its own blocking I/O.
    with ThreadPoolExecutor(max_workers=width) as pool:
        futures = [pool.submit(capture, ref) for ref in reference]
        try:
            done, pending = wait(futures, timeout=timeout, return_when=FIRST_EXCEPTION)
            if pending or any(task.exception() is not None for task in done):
                raise ValueError("incomplete or invalid batch; do not score or retry automatically")
            return [task.result() for task in futures]
        finally:
            stop.set()
            barrier.abort()


def verify_capture(case, name, receipt):
    """Check capture-specific evidence in addition to the generic evaluator."""
    _reference(case, receipt["reference"])
    require(receipt.get("capture") == "common-clock-token-stream/v1", "unknown capture mode")
    proofs = set()
    for pair in receipt["rounds"]:
        for batch in pair:
            arm = batch["arm"]
            cfg = case["baseline"] if arm == "control" else case["candidates"][arm]
            _activation(batch, batch["sample_id"], cfg, case["runtime_sha256"], proofs)
            require(
                all(r["finish"] in ("stop", "length") for r in batch["requests"]),
                "missing stream termination",
            )
    return evaluate(case, name, receipt)


def collect(
    case,
    name,
    reference,
    activate,
    stream,
    *,
    history=(),
    timeout_s=30,
    max_requests=4096,
    root=ROOT,
    before=None,
):
    """Capture one planner-selected treatment, including alternating warmup and control.

    activate(arm, config, sample_id) -> context manager providing a proof dictionary.
    stream(request_id, sample_id, absolute_perf_counter_deadline_ns, cancel_event)
    yields one token_id per event and a final proof of input and termination.
    """
    case, reference = deepcopy(case), deepcopy(reference)
    _reference(case, reference)
    require(
        positive(timeout_s)
        and timeout_s <= 3600
        and type(max_requests) is int
        and 2 * BATCH * (1 + case["repeats"]) <= max_requests,
        "invalid timeout or request budget",
    )
    require(len(history) < case["budget"], "experiment budget exhausted")
    for row in history:
        verify_capture(case, row["candidate"], row)
    decision = plan(case, history, root=root, before=before)
    require(
        decision["next_action"] == "screen" and decision["selected"] == name,
        "candidate not selected for screening",
    )
    seen = {
        batch[key]
        for rec in history
        for pair in rec["rounds"]
        for batch in pair
        for key in ("sample_id", "proof_sha256")
    }
    service = external_stream(case)
    rounds = []
    for i in range(case["repeats"] + 1):
        pair = []
        for arm in ("control", name) if i % 2 == 0 else (name, "control"):
            cfg = case["baseline"] if arm == "control" else case["candidates"][arm]
            sid = digest(uuid.uuid4().hex)
            batch = None
            with activate(arm, deepcopy(cfg), sid) as active:
                if service:
                    require_service_data(active)
                _activation(active, sid, cfg, case["runtime_sha256"], seen)
                proof = active["proof_sha256"]
                requests = _batch(stream, sid, reference, case["target"], timeout_s)
                if service:
                    require_service_data(active)
                require(
                    active.get("proof_sha256") == proof
                    and active.get("sample_id") == sid
                    and active.get("runtime_sha256") == case["runtime_sha256"]
                    and digest(active.get("activation")) == digest(cfg),
                    "activation changed during batch",
                )
                batch = dict(
                    arm=arm,
                    sample_id=sid,
                    settings_sha256=digest(cfg),
                    runtime_sha256=active["runtime_sha256"],
                    proof_sha256=proof,
                    activation=deepcopy(active["activation"]),
                    requests=requests,
                )
                metrics(batch, case["target"], reference)
            require(batch is not None, "activation or stream failed")
            if service:
                require_service_data(active)
            pair.append(batch)
        rounds.append(pair)
    receipt = dict(
        candidate=name,
        case_sha256=digest(case),
        reference=reference,
        rounds=rounds,
        capture="common-clock-token-stream/v1",
        deployment_permitted=False,
    )
    verify_capture(case, name, receipt)
    return receipt
