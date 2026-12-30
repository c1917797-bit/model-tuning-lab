"""Rebuild private patch-state observations, activations and physical lease journals."""

import json
from pathlib import Path
import time

import switch_ascend_patch_state as job
import switch_ascend_lease as leases
from switch_trial import digest, require
from switch_tuning import bound_sha


def fresh_processes(raw, used):
    """PID reuse within this small same-boot probe is ambiguous. Withhold approval."""
    snapshot = raw["before"]
    group = {snapshot["process"]["pid"], *(r["pid"] for r in snapshot["ranks"])}
    require(
        len(group) == 1 + len(snapshot["ranks"]) and not used.intersection(group),
        "cannot prove a fresh patch process group",
    )
    used.update(group)


def validate(proof, pin, *, scope="ascend"):
    """Read-only cross-host replay. A test ledger never admits a service."""
    require(type(proof) is dict and digest(proof) == pin, "changed patch-state proof")
    c, grant, bill = proof["contract"], proof["grant"], proof["settlement"]
    ticket = c["ticket"]
    raws = proof["raws"]
    closed = proof["closed"]
    n = len(closed)
    gp = digest(grant)
    leases._check(grant, gp)
    require(
        scope == grant["scope"] == bill["scope"]
        and digest(c) == grant["review_sha256"]
        and c["hardware_sha256"] == grant["hardware_sha256"]
        and c["patch_sha256"] == ticket["patch_sha256"]
        and ticket["case"]["state_probe"]["weights_sha256"] == c["weights_sha256"]
        and c["settings"]["tp"] == len(grant["resources"])
        and c["pins"] == job.trace.rpc.pins()
        and n == len(raws) == 3 * ticket["case"]["state_probe"]["repeats"]
        and bound_sha(bill["clock_sha256"]),
        "different patch grant, scope or incomplete triplets",
    )
    head = clock = None
    floor = 0
    sums = {}
    seen = set()
    used = set()
    for i, (raw, record) in enumerate(zip(raws, closed)):
        op = raw["operation"]
        nonce = op["permit"]["nonce"]
        expected = job.operation(c, gp, head, i, nonce)
        purpose = "patch_state_" + expected["permit"]["arm"]
        owner, lease = record["owner"], record["lease"]
        actual = digest(raw)
        start, end = lease["start_ns"], lease["end_ns"]
        require(
            bound_sha(nonce)
            and bound_sha(raw["request_id"])
            and nonce != raw["request_id"]
            and not seen.intersection((nonce, raw["request_id"]))
            and digest(op) == digest(expected)
            and raw["released"] is True
            and "failure" not in raw
            and owner["grant_sha256"] == gp
            and owner["request_sha256"] == digest(op)
            and owner["purpose"] == record["purpose"] == purpose
            and record["proof_sha256"] == actual
            and digest(owner) == lease["lease_sha256"] == raw["lease_sha256"]
            and type(start) is type(end) is int
            and floor <= start < end
            and owner["start_ns"] == start
            and lease["release_sha256"] == digest([digest(owner), actual, end])
            and lease["hardware_sha256"] == c["hardware_sha256"]
            and lease["clock_sha256"] == bill["clock_sha256"]
            and type(lease["devices"]) is int
            and lease["devices"] == len(grant["resources"]),
            "unbound patch approval, observation or release",
        )
        seen.update((nonce, raw["request_id"]))
        for rows in (raw["before"]["ranks"], raw["active"], raw["after"]["ranks"]):
            for worker in rows:
                token = worker["activation_sha256"]
                require(token not in seen, "reused rank activation")
                seen.add(token)
        current = job.activation.verify(c, raw)
        fresh_processes(raw, used)
        require(bound_sha(current) and clock in (None, current), "different patch worker clocks")
        clock = current
        floor = end
        sums[purpose] = sums.get(purpose, 0) + (end - start) * lease["devices"]
        head = digest(
            dict(
                previous=head,
                grant=gp,
                clock=bill["clock_sha256"],
                state=dict(closed=closed[: i + 1], sections=[]),
            )
        )
    spent = sum(sums.values())
    require(
        0 < spent <= grant["limit_ns"]
        and digest(bill)
        == digest(
            dict(
                scope=scope,
                clock_sha256=bill["clock_sha256"],
                allocation_sha256=grant["allocation_sha256"],
                settled_card_ns=spent,
                overrun_card_ns=0,
                by_purpose_card_ns=sums,
                settlements=n,
                head_sha256=head,
                pending=False,
            )
        ),
        "patch charges or closing head changed",
    )
    result = job.parity.compare(
        ticket, [r["observation"] for r in raws], worker_sha256=c["pins"]["observer"]
    )
    require(result["passed"], "patch-state divergence")
    return dict(
        patch_state_sha256=pin,
        head_sha256=head,
        settled_card_ns=spent,
        worker_clock_sha256=clock,
        end_ns=floor,
        runtime_sha256=c["runtime_sha256"],
        comparison_sha256=digest(result),
    )


def parent_check(pair, *, grant, clock_sha256, start_ns, runtime_sha256, patch_sha256):
    require(
        type(pair) in (tuple, list) and len(pair) == 2, "independent patch-state proof required"
    )
    proof, pin = pair
    summary = validate(proof, pin)
    sub = proof["grant"]
    require(
        grant["scope"] == "ascend"
        and grant["hardware_sha256"] == sub["hardware_sha256"]
        and grant["resources"] == sub["resources"]
        and grant["allocation_sha256"] != sub["allocation_sha256"]
        and proof["settlement"]["clock_sha256"] == clock_sha256
        and summary["end_ns"] <= start_ns
        and summary["runtime_sha256"] == runtime_sha256
        and proof["contract"]["patch_sha256"] == patch_sha256,
        "different patch configuration, hardware, allocation or time",
    )
    return summary


def _original(folder, i, pin):
    path = folder / f"{i:08d}.json"
    require(
        path.is_file() and not path.is_symlink() and path.stat().st_size <= 128 * 1024**2,
        "missing or linked patch original",
    )
    row = json.loads(path.read_bytes(), object_pairs_hook=leases._unique)
    require(
        type(row) is dict and row.pop("sha256", None) == pin == digest(row),
        "changed private patch original",
    )


def admit(
    pair,
    *,
    parent,
    target,
    case,
    config,
    chunked_prefill,
    patch_sha256,
    image,
    archive_sha256,
    physical,
    visible,
):
    """Match the current host and reopen the external ledger before the parent can spend."""
    runtime = job.host.candidate_identity(
        image, archive_sha256, config, chunked_prefill, patch_sha256
    )
    start = (
        parent.state["closed"][0]["lease"]["start_ns"]
        if parent.state["closed"]
        else time.perf_counter_ns()
    )
    summary = parent_check(
        pair,
        grant=parent.grant,
        clock_sha256=parent.clock_sha256,
        start_ns=start,
        runtime_sha256=runtime,
        patch_sha256=patch_sha256,
    )
    proof, pin = pair
    c = proof["contract"]
    grant = proof["grant"]
    ticket = c["ticket"]
    rebuilt = job.prepare(
        target,
        case=case,
        config=config,
        chunked_prefill=chunked_prefill,
        patch_sha256=patch_sha256,
        image=image,
        archive_sha256=archive_sha256,
        hardware_sha256=grant["hardware_sha256"],
        physical=physical,
        visible=visible,
        resources=grant["resources"],
        timeout_s=c["timeout_s"],
        prompt_ids=ticket["prompt_ids"] if "state_probe" in case else None,
    )
    require(
        digest(rebuilt) == digest(c)
        and summary["worker_clock_sha256"] == job.host.probe.clock_domain(),
        "different patch contract, inputs or worker clock",
    )
    folder = Path(parent.root) / ("patch-state-" + grant["allocation_sha256"])
    leases._private(folder)
    for i, raw in enumerate(proof["raws"]):
        _original(folder, i, digest(raw))
    _original(folder, len(proof["raws"]), pin)
    leases._private(Path(parent.root) / grant["allocation_sha256"])
    meter = leases.Meter(parent.root, grant=grant, grant_sha256=digest(grant))
    require(
        digest(meter.assert_released()) == digest(proof["settlement"])
        and digest(meter.state["closed"]) == digest(proof["closed"]),
        "changed live patch journal",
    )
    return summary
