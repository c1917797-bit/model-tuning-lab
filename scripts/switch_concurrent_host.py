"""Metered service sessions. Only a trusted in-process supervisor can supply a live owner."""

from copy import deepcopy
from contextlib import nullcontext
from functools import partial
from pathlib import Path
import time

import switch_concurrent_capture as collector
import switch_concurrent_client as client
import switch_concurrent_frontend as frontend
import switch_rewrite_engine as engine
from switch_ascend_lease import Meter, _check, _flush, _private
from switch_auto_workload import _publish
from switch_probe import endpoint
from switch_query_rewrite import _load
from switch_rewrite_concurrent import (
    CANDIDATE,
    CONTROL,
    INCUMBENT,
    Matrix,
    PURPOSE,
    S,
    WIDTHS,
    _arm_stops,
    corpus,
    sample_id,
)
from switch_rewrite_preflight import ROLES
from switch_trial import digest, require
from switch_tuning import bound_sha


def _binding(matrix, grant):
    spec = matrix.plan["arms"][CONTROL]
    require(
        grant["scope"] == matrix.approval["scope"]
        and grant["hardware_sha256"] == spec["hardware_sha256"]
        and len(grant["resources"]) == spec["devices"]
        and grant["review_sha256"] == digest(matrix.approval),
        "different service scope, cards or review",
    )


def _request(job, approval, previous):
    return dict(job=job, review_sha256=digest(approval), previous=previous)


def _records(root, grant):
    return Path(root) / ("concurrent-" + grant["allocation_sha256"])


def _restore(matrix, grant, root, state, clock, *, snapshot=None):
    """Match progress against every durable charge, including a failed last session."""
    _binding(matrix, grant)
    folder = _records(root, grant)
    closed = state["closed"]
    require(
        not state.get("quarantined") and not state["sections"], "different or quarantined grant"
    )
    if folder.exists():
        _private(folder)
        require(len(list(folder.glob("*.json"))) == len(closed), "unreconciled service receipt")
    previous = None
    spent = 0
    reserve = matrix.approval["session_s"] * S * len(grant["resources"])
    for i, record in enumerate(closed):
        require(spent + reserve <= grant["limit_ns"], "insufficient session reserve")
        path = folder / f"{i:08d}.json"
        require(path.is_file() and not path.is_symlink(), "missing service record")
        receipt = _load(path)
        pin = receipt.pop("sha256")
        lease, owner = record["lease"], record["owner"]
        expected = _request(matrix.next_job(), matrix.approval, previous)
        require(
            record["purpose"] == owner["purpose"] == PURPOSE
            and owner["grant_sha256"] == digest(grant)
            and owner["request_sha256"] == digest(expected)
            and owner["start_ns"] == lease["start_ns"]
            and lease["clock_sha256"] == clock
            and lease["lease_sha256"] == digest(owner)
            and pin == digest(receipt) == record["proof_sha256"]
            and lease["release_sha256"] == digest([digest(owner), pin, lease["end_ns"]]),
            "changed service record, chain or lease",
        )
        matrix.add(receipt, lease)
        if snapshot is not None:
            snapshot(i)
        spent += matrix.charges[-1]["card_ns"]
        previous = pin
    return previous


def _settled(matrix, head):
    result = matrix.report()
    if result["scope"] == "ascend":
        result["timing_measured"] = bool(result["comparisons"])
        result["online_passed"] = (
            not result["failure"]
            and result["sessions"] == result["required_sessions"]
            and len(result["comparisons"]) == 2 * len(WIDTHS)
            and all(row["comparison"]["passed"] for row in result["comparisons"])
        )
    return dict(result, head_sha256=head)


def replay(
    plan, approval, grant, grant_sha256, root, *, head_sha256, _audit=None, _prior_head=None
):
    """Read an exported private settlement on any machine. Never acquire a new lease."""
    _check(grant, grant_sha256)
    folder = Path(root) / grant["allocation_sha256"]
    _private(Path(root))
    _private(folder)
    require(
        bound_sha(head_sha256)
        and not (Path(root) / (grant["allocation_sha256"] + ".busy")).exists(),
        "need the independently recorded settled head",
    )
    paths = sorted(folder.iterdir())
    require(paths, "missing service history")
    previous = clock = None
    closed, heads = [], []
    for i, path in enumerate(paths):
        require(
            path.name == f"{i:08d}.json" and path.is_file() and not path.is_symlink(),
            "invalid service history",
        )
        row = _load(path)
        pin = row.pop("sha256")
        state = row["state"]
        require(
            pin == digest(row)
            and row["previous"] == previous
            and row["grant"] == grant_sha256
            and bound_sha(row["clock"])
            and (not i or row["clock"] == clock)
            and state.keys() == {"closed", "sections"}
            and state["sections"] == []
            and len(state["closed"]) == i + 1
            and digest(state["closed"][:-1]) == digest(closed),
            "missing or changed settlement",
        )
        previous, clock, closed = pin, row["clock"], state["closed"]
        heads.append(pin)
    require(previous == head_sha256, "changed settlement head")
    matrix = Matrix(plan, approval)

    def snapshot(index):
        # Capture the verified prefix during the same replay. Later updates
        # append to both the comparison and charge lists.
        if heads[index] == _prior_head:
            _audit["prior"] = deepcopy(_settled(matrix, heads[index]))

    _restore(
        matrix,
        grant,
        root,
        row["state"],
        row["clock"],
        snapshot=snapshot if _audit is not None else None,
    )
    result = _settled(matrix, head_sha256)
    require(result["settled_card_ns"] <= grant["limit_ns"], "over-budget settlement")
    if _audit is not None:
        _audit["leases"] = [record["lease"] for record in closed]
    return result


def _admit(matrix, meter, job, approve):
    grant = meter.grant
    cap = matrix.approval["session_s"] * S
    require(approve(meter.pin, job.copy()) is True, "service session not approved")
    meter.guard()
    require(
        meter.report()["settled_card_ns"] + cap * len(grant["resources"]) <= grant["limit_ns"]
        and time.time_ns() + cap < grant["expires_unix_ns"],
        "insufficient session reserve",
    )


def _capture(matrix, meter, handle, body, prompts, approve, tap):
    job, deadline = body["job"], body["deadline_ns"]
    name, width = job["arm"], job["concurrency"]
    stops = _arm_stops(matrix.approval, name)
    if meter.grant["scope"] == "ascend":
        address, model = endpoint(handle.base_url), handle.model

        def send(prompt, **settings):
            try:
                return client.request(address, model, prompt, stop_ids=stops, **settings)
            except client.UnsupportedStream:
                raise collector.Rejected("unsupported_stream") from None
            except ValueError:
                raise collector.Rejected("invalid_stream") from None

        identify = partial(client.identity, address, model)
    else:
        send, identify = handle.send, handle.identity

    def guard():
        meter.guard()
        require(
            approve(meter.pin, job.copy()) is True
            and digest(handle.state()) == digest(body["start"]),
            "service ownership or activation changed",
        )
        due = min(deadline, time.perf_counter_ns() + matrix.approval["timeout_s"] * S)
        actual = identify(deadline_ns=due)
        require(actual == matrix.approval["aliases"][name], "different served alias")
        body["alias"] = actual

    refs = matrix.plan["preflight"]["tokens"][ROLES[name]]["requests"]
    answers = matrix.answers.copy()

    def validate(row):
        ref = refs[row["request_sha256"]]
        if not all(row[k] == v for k, v in ref.items()):
            raise collector.Rejected("input_drift")
        if row["tokens"] >= matrix.plan["max_tokens"]:
            raise collector.Rejected("output_at_limit")
        key = (name == INCUMBENT, row["prompt_sha256"])
        signature = (row["answer_sha256"], row["tokens"])
        if answers.setdefault(key, signature) != signature:
            raise collector.Rejected("output_drift")

    def run(batch, phase):
        guard()
        if tap:
            tap.begin()
        try:
            rows = collector.capture(
                batch,
                send=send,
                concurrency=width,
                max_tokens=matrix.plan["max_tokens"],
                timeout_s=matrix.approval["timeout_s"],
                deadline_ns=deadline,
                validate=validate,
                stop_ids=stops,
            )
        except (ValueError, TimeoutError) as exc:
            if hasattr(exc, "diagnostic"):
                body["diagnostic"] = dict(exc.diagnostic, phase=phase)
            raise
        if tap:
            tap.seal(batch, rows, deadline)
        return rows

    for _ in range(matrix.plan["warmups"]):
        warm = run({key: prompts[key] for key in matrix.keys[:width]}, "warmup")
        body["warmups"].append(warm)
    body["rows"] = run(prompts, "measurement")
    guard()


def _session(matrix, meter, job, previous, prompts, factory, approve):
    rule = matrix.approval
    _admit(matrix, meter, job, approve)
    head = meter.head
    lease_id = meter.begin(PURPOSE, _request(job, rule, previous))
    require(meter.head == head, "changed serving ledger during admission")
    name = job["arm"]
    spec = matrix.plan["arms"][name]
    sid = sample_id(digest(spec), "benchmark", lease_id)
    hard = meter.active["start_ns"] + rule["session_s"] * S
    deadline = hard - rule["cleanup_s"] * S
    body = dict(job=job, deadline_ns=deadline, failure=None, alias=None, warmups=[], rows=[])
    # The factory is inert. Its owner enforces the hard deadline independently
    # of Python and returns ranks read from actual workers, never the expected plan.
    handle = factory(name, sid, hard)
    release = handle.release
    seen = matrix.seen.copy()
    try:
        _admit(matrix, meter, job, approve)
        require(time.perf_counter_ns() < deadline, "no time for activation")
        body["start"] = deepcopy(handle.start())
        engine._launch(
            body["start"],
            spec,
            sid,
            matrix.plan["preflight"]["settings_sha256"][name],
            seen,
        )
        monitor = nullcontext(None)
        patch = rule["patch_sha256"] if name == CANDIDATE else None
        if meter.grant["scope"] == "ascend":
            body["frontend"] = None
            from switch_concurrent_process import Session

            # Only the built-in child can proxy the reviewed middleware. Other
            # factories still expose a real in-process app to our own observer.
            observe = Session.observe if type(handle) is Session else frontend.observe
            monitor = observe(
                handle,
                rule["source"],
                body["start"],
                max_tokens=matrix.plan["max_tokens"],
                patch_sha256=patch,
                stop_ids=_arm_stops(rule, name),
                deadline_ns=deadline,
            )
        try:
            with monitor as tap:
                _capture(matrix, meter, handle, body, prompts, approve, tap)
            if tap:
                body["frontend"] = tap.record
                frontend.verify(
                    tap.record,
                    rule["source"],
                    body["start"],
                    [*body["warmups"], body["rows"]],
                    seen.copy(),
                    patch_sha256=patch,
                    stop_ids=_arm_stops(rule, name),
                )
            meter.guard()
            if time.perf_counter_ns() >= deadline:
                raise TimeoutError
        except Exception as exc:
            body["failure"] = body.get("diagnostic", {}).get(
                "reason", "timeout" if isinstance(exc, TimeoutError) else "capture"
            )
    finally:
        body["release"] = deepcopy(release())
    engine._exit(body["start"], body["release"], seen)
    if time.perf_counter_ns() >= hard or time.time_ns() >= meter.grant["expires_unix_ns"]:
        body["failure"] = "overrun"
        body.pop("diagnostic", None)
    proof = digest(body)
    folder = _records(meter.root, meter.grant)

    def commit(_lease):
        require(_publish(folder, len(matrix.charges), body) == proof, "changed during settlement")
        _flush(folder)

    lease = meter.finish(proof, commit=commit)
    meter.assert_released()
    matrix.add(body, lease)
    return proof


def run(plan, approval, meter, *, factory, approve, sessions=1):
    """Resume a dedicated, bounded grant. Never retry a failed or uncertain session."""
    require(
        type(meter) is Meter
        and type(sessions) is int
        and sessions > 0
        and callable(factory)
        and callable(approve),
        "need dedicated grant and supervisor",
    )
    matrix = Matrix(deepcopy(plan), deepcopy(approval))
    meter.assert_released()
    previous = _restore(matrix, meter.grant, meter.root, meter.state, meter.clock_sha256)
    folder = _records(meter.root, meter.grant)
    folder.mkdir(mode=0o700, exist_ok=True)
    _private(folder)
    prompts = corpus()
    for _ in range(sessions):
        job = matrix.next_job()
        if job is None:
            break
        try:
            previous = _session(matrix, meter, job, previous, prompts, factory, approve)
        except BaseException:
            meter.abort()
            raise
    report = meter.assert_released()
    result = _settled(matrix, report["head_sha256"])
    require(result["settled_card_ns"] == report["settled_card_ns"], "unreconciled time")
    return result
