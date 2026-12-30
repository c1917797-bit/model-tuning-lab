"""Replay the three ordered TP state arms. No device, service or approval side effects."""

import switch_ascend_probe_worker as probe
import switch_ascend_trace_merge as shards
import switch_state_trace as trace
from switch_trial import digest, require
from switch_tuning import bound_sha


ARMS = ("disabled", "enabled", "restarted")
_RUN = set("scope run_id steps workers ranks job_sha256 complete released internal".split())
_RANK = set(
    "scope run_id rank device frames complete released state_sha256 worker_sha256 "
    "request_sha256 mapping_sha256 steps_sha256".split()
)


def _contract(ticket):
    require(
        type(ticket) is dict
        and ticket.keys() == {"schema", "case", "prompt_ids", "integration_request", "patch_sha256"}
        and ticket["schema"] == "switch-patch-state/v1"
        and bound_sha(ticket["patch_sha256"])
        and type(ticket["integration_request"]) is dict
        and ticket["integration_request"].keys() == {"state_probe"},
        "invalid patch state ticket",
    )
    case = ticket["case"]
    cfg = case["baseline"]
    spec = ticket["integration_request"]["state_probe"]
    ids = ticket["prompt_ids"]
    chunked = case.get("chunked_prefill", True)
    layout = shards.make_layout(case)
    probe.expected_settings(dict(cfg, chunked_prefill=chunked))
    require(
        layout["tp"] > 1
        and layout["dtype"] == "BF16"
        and cfg["dp"] == cfg["pp"] == 1
        and all(type(cfg[k]) is int and cfg[k] == 0 for k in ("graph", "mtp", "prefix_cache"))
        and all(
            type(cfg[k]) is int and cfg[k] > 0
            for k in ("max_model_len", "max_num_seqs", "max_num_batched_tokens")
        )
        and cfg["max_num_seqs"] <= cfg["max_num_batched_tokens"]
        and cfg.get("chunked_prefill", chunked) is chunked
        and digest(trace.freeze(case, spec["layer_types"])) == digest(spec)
        and spec["layer_types"]
        and set(spec["layer_types"]) <= {"linear_attention", "full_attention"}
        and cfg["max_num_batched_tokens"] >= spec["prompt_tokens"]
        and (not chunked or cfg["prefill_chunk"] >= spec["prompt_tokens"])
        and type(ids) is list
        and len(ids) == spec["prompt_tokens"]
        and all(type(i) is int and 0 <= i < spec["vocab_size"] for i in ids)
        and digest(ids) == spec["input_sha256"]
        and (
            "checkpoints" not in case
            or case["checkpoints"]["target"]["weights_sha256"] == spec["weights_sha256"]
        ),
        "different model, input or unsupported patch state configuration",
    )
    return case, spec, digest(dict(config=cfg, chunked_prefill=chunked))


def _unique(value, seen):
    require(bound_sha(value) and value not in seen, "missing or reused patch state proof")
    seen.add(value)


def _verify(data, case, spec, pin, seen):
    tp = case["baseline"]["tp"]
    require(
        type(data) is dict
        and data.keys() == _RUN
        and data["scope"] == "device_capture"
        and data["complete"] is True
        and data["released"] is True
        and type(data["steps"]) is list
        and len(data["steps"]) == spec["decode_steps"] + 1
        and type(data["ranks"]) is list
        and type(data["workers"]) is list
        and len(data["workers"]) == len(data["ranks"]) == tp
        and type(data["internal"]) is str
        and data["internal"].strip(),
        "incomplete patch state observation",
    )
    request = digest(data["internal"])
    for key in (data["job_sha256"], data["run_id"], request):
        _unique(key, seen)
    steps = data["steps"]
    for i, step in enumerate(steps):
        trace._step(step, i, case, spec, steps[i - 1] if i else None, paged=True)
    signature = digest(steps)
    frames = (2 * spec["decode_steps"] + 1) * len(spec["layer_types"])
    devices = set()
    runs = []
    for i, (worker, rank) in enumerate(zip(data["workers"], data["ranks"])):
        require(
            type(rank) is dict
            and rank.keys() == _RANK
            and rank["scope"] == "device_capture"
            and rank["complete"] is True
            and rank["released"] is True
            and type(rank["rank"]) is int
            and rank["rank"] == i
            and type(rank["device"]) is str
            and type(rank["frames"]) is int
            and rank["frames"] == frames
            and rank["state_sha256"] == worker
            and rank["worker_sha256"] == pin
            and rank["request_sha256"] == request
            and rank["steps_sha256"] == signature
            and bound_sha(rank["mapping_sha256"]),
            "changed TP worker, request, frame count, logical state or release",
        )
        _unique(worker, seen)
        _unique(rank["run_id"], seen)
        devices.add(rank["device"])
        runs.append(rank["run_id"])
    require(
        devices == {f"npu:{i}" for i in range(tp)} and data["run_id"] == digest(runs),
        "different TP devices or aggregate run",
    )
    return steps


def compare(ticket, observations, *, worker_sha256):
    """Compare every run to the first disabled run, including repeats and restart.

    The caller separately verifies each permit, actual patch settings and lease.
    A valid prefix can expose a mismatch early but cannot establish parity.
    """
    try:
        case, spec, settings = _contract(ticket)
        total = spec["repeats"] * len(ARMS)
        require(
            bound_sha(worker_sha256) and type(observations) is list and len(observations) <= total,
            "unexpected patch state inventory",
        )
        ticket_pin = digest(ticket)
        seen = {
            worker_sha256,
            ticket_pin,
            ticket["patch_sha256"],
            settings,
            spec["weights_sha256"],
            spec["input_sha256"],
        }
        baseline = first = None
        for i, data in enumerate(observations):
            steps = _verify(data, case, spec, worker_sha256, seen)
            if baseline is None:
                baseline = steps
            elif first is None:
                difference = trace.difference(baseline, steps)
                if difference:
                    repeat, arm = divmod(i, len(ARMS))
                    first = dict(arm=ARMS[arm], repeat=repeat, **difference)
        complete = len(observations) == total
        return dict(
            passed=complete and first is None,
            complete=complete,
            first_difference=first,
            observed_runs=len(observations),
            required_runs=total,
            ticket_sha256=ticket_pin,
            settings_sha256=settings,
            observations_sha256=digest(observations),
        )
    except (AttributeError, IndexError, KeyError, TypeError, OverflowError) as exc:
        raise ValueError("malformed patch state evidence") from exc
