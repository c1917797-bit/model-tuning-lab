"""Private evidence for one interrupted reprofile. No allocator, review or retry logic."""

import builtins
from copy import deepcopy
import hashlib
import io
import json
import math
from pathlib import Path

import switch_joint_evidence as joint
import switch_joint_contract as contract
import switch_reprofile as collector_api
from switch_trial import digest, require
from switch_tuning import bound_sha

SCHEMA = "switch-reprofile-incident/v1"
STAGES = ("activation", "collect", "release", "compare", "attribution")
_MALFORMED = (KeyError, TypeError, IndexError, AttributeError, ArithmeticError, StopIteration)
_ERRORS = frozenset(
    k for k, v in vars(builtins).items() if isinstance(v, type) and issubclass(v, BaseException)
) | {"Error", "CancelledError", "OutOfMemoryError", "LinAlgError"}
_FIELDS = (
    "schema step request_sha256 stream_sha256 run_id run_sha256 runtime_sha256 treatment_sha256 "
    "devices reprofile_phase stage error_type released collector collector_sha256 incident_sha256"
)


def _fields(row, names):
    require(
        type(row) is dict and row.keys() == set(names.split()), "invalid reprofile incident fields"
    )


def _hash(row, key):
    return digest({k: v for k, v in row.items() if k != key})


def _run(name):
    return digest(["switch-reprofile-run/v1", name])


def _stream(receipt, pin, request=None):
    """The ordinary verified stream carries the runtime on every activation, not on the request."""
    _fields(receipt, "scope protocol request_sha256 candidate cells")
    candidate, cells = receipt["candidate"], receipt["cells"]
    require(
        receipt["scope"] in ("offline", "service")
        and receipt["protocol"] in (contract.PROTOCOL, contract.ARRIVALS)
        and receipt["request_sha256"] == pin
        and bound_sha(candidate)
        and type(cells) is list
        and cells
        and (receipt["protocol"] != contract.ARRIVALS or len(cells) == 1),
        "different screen stream",
    )
    if request is not None:
        require(
            digest(request["treatment"]) == request["candidate"] == candidate,
            "different screen treatment",
        )
    rounds = len(cells[0]["pairs"])
    require(4 <= rounds <= 11, "incomplete screen pairs")
    seen = set()
    configs = {}
    runtime = None
    for cell in cells:
        pairs = cell["pairs"]
        require(type(pairs) is list and len(pairs) == rounds, "different screen rounds")
        for j, pair in enumerate(pairs):
            order = (candidate, "control") if j % 2 else ("control", candidate)
            require(type(pair) is list and len(pair) == 2, "incomplete screen pair")
            for arm, label in zip(pair, order):
                require(arm["arm"] == label and arm["released"] is True, "screen order or release")
                cfg = configs.setdefault(label, arm["activation"])
                if runtime is None:
                    runtime = arm["runtime_sha256"]
                    require(bound_sha(runtime), "missing runtime")
                dims = [cfg[k] for k in ("tp", "pp", "dp")]
                require(
                    all(type(x) is int and 0 < x <= 64 for x in dims) and math.prod(dims) <= 64,
                    "invalid screen topology",
                )
                joint.check_activation(arm, arm["sample_id"], cfg, runtime, seen)

    # A mode is shared by both arms and committed separately from the raw knob ID.
    def knobs(cfg):
        return {k: v for k, v in cfg.items() if k not in ("chunked_prefill", "hypic_replay_sha256")}

    treatment = configs[candidate]
    control = configs["control"]
    require(
        digest(knobs(treatment)) == candidate
        and digest(knobs(control)) != candidate
        and digest(contract.activation_settings(control, knobs(treatment))) == digest(treatment),
        "different treatment activation",
    )
    if request is not None:
        require(
            digest(control) == digest(contract.activation_settings(request, request["control"]))
            and request.get("runtime_sha256", runtime) == runtime,
            "different screen control or runtime",
        )
    return runtime, digest(treatment), math.prod(treatment[k] for k in ("tp", "pp", "dp"))


def _collected(raw, plan):
    """Validate embedded clocks and source hashes. Original rank CSVs remain external evidence."""
    windows, report = raw["windows"], raw["profile"]
    count = plan["expected_ranks"]
    require(type(windows) is list, "missing profile windows")
    layout = raw.get("layout")
    collector_api._check_rows(plan, windows, layout=layout)
    if "layout" in raw:
        require(type(layout) is dict, "missing profile layout")
        collector_api._check_exports(plan, windows, layout, raw["exports"], raw["raw_sha256"])
    profile = collector_api.profile
    require(
        raw["collector_sha256"] == profile._sha(Path(collector_api.__file__))
        and raw["analyzer_sha256"] == profile._sha(Path(profile.__file__))
        and type(raw["raw_sha256"]) is list
        and len(raw["raw_sha256"]) == count
        and all(map(bound_sha, raw["raw_sha256"])),
        "different collector or missing rank exports",
    )
    _fields(
        report,
        "schema expected_ranks observed_ranks source warnings synthetic risks ignored "
        "included_phases evidence_sha256 parser_sha256 inputs deployment_permitted "
        "dominant features overlap_fraction unknown_fraction hotspots ranks rank_span_spread_us phases"
        + (" synchronization" if layout is not None else "")
        + (" phase_timing" if "phase_timing" in report else ""),
    )
    inputs = report["inputs"]
    require(
        report["schema"] == "switch-profile/v1"
        and report["deployment_permitted"] is False
        and type(report["synthetic"]) is bool
        and report["source"] in profile.ms.FAMILIES
        and report["parser_sha256"] == profile._sha(profile._PATH)
        and type(report["observed_ranks"]) is int
        and type(report["expected_ranks"]) is int
        and report["observed_ranks"] == report["expected_ranks"] == count
        and report["included_phases"] == sorted(set(collector_api._schedule(plan)) - {"warmup"})
        and sorted(report["phases"]) == report["included_phases"]
        and not report["ignored"].get("untimed")
        and type(inputs) is list
        and len(inputs) == count + 1,
        "invalid collected profile identity",
    )
    collector_api.feedback.incident(
        report,
        hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest(),
        layout,
        windows,
    )
    for view in (report, *report["phases"].values()):
        require(
            [r["rank_index"] for r in view["ranks"]] == list(range(count)), "missing profile rank"
        )
    # Bind the collector's normalized steps.csv back to the exact embedded rank clocks.
    stream = io.StringIO(newline="")
    collector_api._write_steps(stream, plan, windows, layout)
    csv_bytes = stream.getvalue().encode()
    names = ["steps.csv", *(f"{report['source']}_{i}.csv" for i in range(count))]
    for file, name in zip(inputs, sorted(names)):
        _fields(file, "file_id size sha256")
        require(
            file["file_id"] == hashlib.sha256(name.encode()).hexdigest()
            and bound_sha(file["sha256"])
            and type(file["size"]) is int
            and file["size"] > 0,
            "invalid profile input",
        )
        if name == "steps.csv":
            require(
                file["size"] == len(csv_bytes)
                and file["sha256"] == hashlib.sha256(csv_bytes).hexdigest(),
                "profile steps differ from collector windows",
            )


def _collector(event):
    raw = event["collector"]
    stage = event["stage"]
    if raw is None:
        require(
            event["collector_sha256"] is None and stage in ("activation", "collect", "release"),
            "missing collector receipt",
        )
        return
    require(stage != "activation", "unexpected collector before activation")
    failed = raw["status"] == "failed"
    _fields(
        raw,
        "schema status plan deployment_permitted receipt_sha256 "
        + (
            "stage error_type completed_steps"
            + (" overlap_failure" if "overlap_failure" in raw else "")
            if failed
            else "windows raw_sha256 profile collector_sha256 analyzer_sha256"
            + (" layout exports" if "layout" in raw else "")
        ),
    )
    require(
        raw["schema"] == "switch-reprofile/v1"
        and raw["status"] in ("failed", "collected")
        and raw["deployment_permitted"] is False
        and event["collector_sha256"] == raw["receipt_sha256"] == _hash(raw, "receipt_sha256"),
        "invalid original collector digest",
    )
    plan = collector_api._protocol(**raw["plan"])
    require(
        plan["run_id"] == event["run_id"]
        and plan["identity_sha256"] == event["runtime_sha256"]
        and plan["treatment_sha256"] == event["treatment_sha256"]
        and plan["expected_ranks"] == event["devices"],
        "collector plan differs from screen",
    )
    if not failed:
        _collected(raw, plan)
        return
    # A row can already have been appended when its own validation fails.
    warm = plan["warmup"]
    split = warm + plan["prefill"]
    decode = split + plan.get("mixed", 0)
    end = decode + plan["decode"]
    bounds = {
        "warmup": (0, warm),
        "start": (warm, warm),
        "prefill": (warm, split),
        **({"mixed": (split, decode)} if plan.get("mixed") else {}),
        "decode": (decode, end),
        "export": (end, end),
        "analyze": (end, end),
    }
    require(
        stage in ("collect", "release") and raw["stage"] in bounds and raw["error_type"] in _ERRORS,
        "invalid failed collector stage",
    )
    low, high = bounds[raw["stage"]]
    require(
        type(raw["completed_steps"]) is int and low <= raw["completed_steps"] <= high,
        "invalid failed collector step count",
    )
    if "overlap_failure" in raw:
        collector_api.verify_overlap_failure(raw)


def build(request, receipt, run_id, phase, stage, error_type, released, collector=None):
    """Record only a bounded exception category. Never copy an exception message or traceback."""
    try:
        pin = digest(request)
        runtime, treatment, devices = _stream(receipt, pin, request)
        step = request["step"]
    except _MALFORMED:
        raise ValueError("invalid reprofile incident inputs") from None
    require(
        collector is None
        or (type(collector) is dict and bound_sha(collector.get("receipt_sha256"))),
        "missing collector digest",
    )
    raw = deepcopy(collector)
    event = dict(
        schema=SCHEMA,
        step=step,
        request_sha256=pin,
        stream_sha256=digest(receipt),
        run_id=run_id,
        run_sha256=_run(run_id),
        runtime_sha256=runtime,
        treatment_sha256=treatment,
        devices=devices,
        reprofile_phase=phase,
        stage=stage,
        error_type=error_type if type(error_type) is str and error_type in _ERRORS else "Exception",
        released=released,
        collector=raw,
        collector_sha256=None if raw is None else raw["receipt_sha256"],
    )
    event["incident_sha256"] = digest(event)
    verify(event, pin, receipt)
    return event


def identities(incident):
    """Claim these in the outer history; retrying the same request requires a new run."""
    output = {incident["incident_sha256"], incident["run_sha256"]}
    if incident["collector"] is not None:
        output.add(incident["collector_sha256"])
        if incident["collector"]["status"] == "collected":
            output.add(incident["collector"]["profile"]["evidence_sha256"])
    return output


def verify(incident, request_sha256, receipt=None):
    """Verify one incident, optionally re-binding it to the caller's original ordinary stream."""
    try:
        _verify(incident, request_sha256, receipt)
    except _MALFORMED:
        raise ValueError("invalid reprofile incident structure") from None


def _verify(event, pin, receipt):
    _fields(event, _FIELDS)
    require(
        event["schema"] == SCHEMA
        and type(event["step"]) is int
        and 0 <= event["step"] < 64
        and bound_sha(pin)
        and event["request_sha256"] == pin
        and bound_sha(event["stream_sha256"])
        and event["run_sha256"] == _run(event["run_id"])
        and event["reprofile_phase"] in ("prefill", "decode")
        and event["stage"] in STAGES
        and event["error_type"] in _ERRORS
        and type(event["released"]) is bool
        and (event["released"] or event["stage"] in ("activation", "collect", "release"))
        and event["incident_sha256"] == _hash(event, "incident_sha256"),
        "invalid reprofile incident",
    )
    collector_api._protocol(
        event["run_id"],
        event["runtime_sha256"],
        event["treatment_sha256"],
        event["devices"],
        1,
        1,
        2,
    )
    _collector(event)
    if receipt is not None:
        require(
            event["stream_sha256"] == digest(receipt)
            and _stream(receipt, pin)
            == (event["runtime_sha256"], event["treatment_sha256"], event["devices"]),
            "different reprofile incident stream",
        )
        if (
            receipt["scope"] == "service"
            and event["collector"]
            and event["collector"]["status"] == "collected"
        ):
            require(not event["collector"]["profile"]["synthetic"], "synthetic service capture")
    proofs = identities(event)
    expected = (
        2
        + int(event["collector"] is not None)
        + int(event["collector"] is not None and event["collector"]["status"] == "collected")
    )
    require(
        len(proofs) == expected
        and proofs.isdisjoint(
            [pin, event["runtime_sha256"], event["treatment_sha256"], event["stream_sha256"]]
        ),
        "reused reprofile incident identity",
    )
