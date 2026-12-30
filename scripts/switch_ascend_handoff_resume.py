"""Resume the exact private calibration files published by switch_ascend_calibration."""

import json
from pathlib import Path

import switch_ascend_handoff as handoff
from switch_ascend_lease import _private
from switch_checkpoint import _unique
from switch_trial import digest, require
from switch_tuning import bound_sha


def _sealed(path):
    require(
        path.is_file() and not path.is_symlink() and path.resolve() == path,
        "missing or linked calibration original",
    )
    row = json.loads(path.read_bytes(), object_pairs_hook=_unique)
    require(type(row) is dict, "invalid calibration original")
    pin = row.pop("sha256", None)
    require(bound_sha(pin) and digest(row) == pin, "changed calibration original")
    return row, pin


def _load(folder, packet, expected_sha256, previous):
    """Do not skip an incomplete directory or re-run a calibration to fill a gap."""
    folder = Path(folder).absolute()
    _private(folder)
    require(
        folder.resolve() == folder and digest(packet) == expected_sha256, "wrong private handoff"
    )
    order = packet["contract_sha256"]
    found = {p.name for p in folder.iterdir()}
    require(
        len(set(order)) == len(order)
        and all(map(bound_sha, order))
        and found == set(order[: len(found)])
        and len(found) <= len(order),
        "unknown or out-of-order calibration directory",
    )
    results, pins = [], []
    for expected in order[: len(found)]:
        path = folder / expected
        _private(path)
        require(
            not (path / "failure.json").exists()
            and not any(p.name.startswith(".pending-") for p in path.iterdir()),
            "interrupted calibration, reconcile first",
        )
        original, proof = _sealed(path / "00000000.json")
        result, pin = _sealed(path / "00000001.json")
        require(
            result["proof_sha256"] == proof == digest(result["original"])
            and digest(result["contract"]) == expected,
            "different original or contract in calibration journal",
        )
        del original
        results.append(result)
        pins.append(pin)
    require(list(previous) == pins[: len(previous)], "lost or changed earlier calibration")
    return dict(packet=packet, expected_sha256=expected_sha256, results=results, result_pins=pins)


def resume(
    source,
    target,
    folder,
    *,
    packet,
    expected_sha256,
    old_original,
    previous=(),
    authorization=None,
    dispatch=None,
):
    """No authorization means inspect only. An explicit grant pays for at most one new arm."""
    require(authorization is None or dispatch is None, "separate execution and dispatch approvals")
    args = _load(folder, packet, expected_sha256, previous)
    status = handoff.assess(**args)
    if authorization is not None:
        require(
            status["action"] == "review_next_calibration"
            and authorization.keys() == {"grant", "grant_sha256", "shared", "approve", "archive"},
            "unexpected authorization or no remaining calibration",
        )
        _, pin = handoff.run_next(
            source, target, folder, **args, old_original=old_original, **authorization
        )
        prior = [*args["result_pins"], pin]
        args = _load(folder, packet, expected_sha256, prior)
        require(args["result_pins"] == prior, "overlapping calibration")
        status = handoff.assess(**args)
        status["device_requested"] = True
        status["collected_sha256"] = pin
    if dispatch is not None:
        require(
            dispatch.keys() == {"selection", "selection_sha256", "catalog"}
            and status["action"] == "review_captures",
            "dispatch review requires all settled captures",
        )
        status.update(
            action="review_dispatch",
            draft=handoff.draft(**args, old_original=old_original, **dispatch),
        )
    return dict(status, result_pins=args["result_pins"], handoff_sha256=expected_sha256)
