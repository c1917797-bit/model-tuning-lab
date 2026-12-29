"""In-memory fixed-batch history for tests only. No engine measurements or adoption."""

from tempfile import TemporaryDirectory
from pathlib import Path

import switch_rewrite_task_cases as tasks


paid = tasks.paid


def _layout(rows, cfg):
    """Rebuild the tiny DP workers for each call from its own prompt lengths."""
    replicas = []
    for replica in range(cfg["dp"]):
        remaining = {i: r["input_tokens"] for i, r in enumerate(rows) if i % cfg["dp"] == replica}
        steps = []
        while remaining:
            step = []
            for i, left in list(remaining.items()):
                take = min(max(left, 0), cfg["prefill_chunk"])
                emit = int(left <= take)
                step.append([i, take, 0, emit])
                remaining[i] -= take + emit
                if remaining[i] == -rows[i]["tokens"]:
                    del remaining[i]
            steps.append(step)
        replicas.append(steps)
    return replicas


def _trace(arm, cfg, faster_control):
    arm.update(measurement_purpose="benchmark", sample_nonce=arm["sample_sha256"])
    arm["sample_sha256"] = paid.q.metrics.sample_id(
        arm["arm_sha256"], "benchmark", arm["sample_nonce"]
    )
    for index, group in enumerate(arm["groups"]):
        start, rows = group["start_ns"], group["requests"]
        for row in rows:
            if faster_control:
                for field in ("first_ns", "last_ns", "end_ns"):
                    row[field] = start + (row[field] - start) // 4
            row["visible_ns"] = [
                row["first_ns"],
                (row["first_ns"] + row["last_ns"]) // 2,
                row["last_ns"],
            ]
        group["execution"] = paid.trace(
            rows,
            _layout(rows, cfg),
            cfg=cfg,
            sample=arm["sample_sha256"],
            activation=arm["activation_sha256"],
            index=index,
            start=start + 1,
        )


def _plan(root):
    arms, profiles = paid.prepare_test(root)
    for side in paid.prep.SIDES:
        case = profiles[side]
        case["hardware"].update(devices=4, tp_group_size=4)
        case["baseline"].update(dp=4, prefill_chunk=4096)
        case["space"] = {k: [v] for k, v in case["baseline"].items()}
    profiles["new"]["space"]["prefill_chunk"].append(2048)
    for name, side in paid.prep.ROLES.items():
        arms[name].update(devices=4, execution_schema=paid.engine.SCHEMA)
        profiles["configs"][name] = profiles[side]["baseline"].copy()
    profiles["configs"]["new_optimized"]["prefill_chunk"] = 2048
    return paid.prep.prepare(
        paid.q.plan(arms, scope="fixture"),
        profiles,
        new=root / "new",
        old=root / "old",
        verify_weights=True,
    )


def build(root, *, regression=True):
    """Return a fixture plan, four independently identified receipts and private accounting."""
    with TemporaryDirectory(dir=root) as tmp:
        plan = _plan(Path(tmp))
    profiles = plan["preflight"]["profiles"]
    receipts = paid.receipts(plan)
    for i, receipt in enumerate(receipts):
        if i >= 2:
            # The trace and fresh sample identities are part of the frozen front receipt.
            receipt["prior_sha256"] = tasks.digest(receipts[0])
        for batch in receipt["batches"]:
            for pair in batch["rounds"]:
                for arm in pair:
                    name = arm["name"]
                    faster = regression and name == "old_best" and batch["batch"] == 16
                    _trace(arm, profiles["configs"][name], faster)
    price = paid.example_price(plan)
    limit = tasks.budget.cost.estimate(plan, price)["total_ns"]
    ledger = tasks.closed(paid.example_ledger(plan, receipts))
    accounting = dict(price=price, limit_ns=limit, ledger=ledger)
    manifest = tasks.register(dict(accounting, plan=plan), limit)
    accounting.update(task_manifest=manifest, task_sha256=tasks.digest(manifest))
    return plan, receipts, accounting
