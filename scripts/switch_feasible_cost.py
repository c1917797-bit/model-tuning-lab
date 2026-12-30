"""Account for verified direct CPU arm windows, never device or service time.

Worker clocks have separate origins. Charge each arm's complete prefill and
greedy decode window once, including selection, excluding setup and gaps.
Skipped costs describe an observed panel, not realized future savings.
"""

from collections import defaultdict

import switch_onset_audit as audit
import switch_onset_trial as trial
from switch_trial import digest, require


def _panel(plan, selected):
    require(
        type(plan) is dict and type(plan.get("cells")) is list and plan["cells"],
        "missing direct panel",
    )
    for field, expected in (
        ("warmup", 1),
        ("blocks", 8),
        ("steps", 8),
        ("prompt", 16),
        ("synthetic", True),
        ("device_requested", False),
        ("scope", "tiny_qwen3_next_cpu"),
    ):
        require(digest(plan.get(field, expected)) == digest(expected), "different CPU protocol")
    identities = {}
    groups = defaultdict(set)
    for cell in plan["cells"]:
        require(type(cell) is dict, "bad direct cell")
        b, n, f = cell.get("batch"), cell.get("limit"), cell.get("family")
        require(
            type(b) is type(n) is int
            and b in trial.decode.BATCHES
            and 1 <= n <= 16
            and f in trial.decode.FAMILIES
            and cell.get("input") == f"{f}-{b}"
            and (cell["input"], n) not in identities,
            "invalid or repeated direct cell",
        )
        identities[cell["input"], n] = b, n
        groups[b, n].add(f)
    require(
        all(names == set(trial.decode.FAMILIES) for names in groups.values()),
        "missing prompt family",
    )
    require(type(selected) is list, "selection must be a list")
    keep = set()
    for pair in selected:
        require(
            type(pair) in (tuple, list)
            and len(pair) == 2
            and all(type(x) is int for x in pair)
            and tuple(pair) in groups
            and tuple(pair) not in keep,
            "unknown or repeated selection",
        )
        keep.add(tuple(pair))
    return identities, keep


def _total(rows):
    return {
        name: sum(row[name] for row in rows)
        for name in (
            "active_ns",
            "warmup_ns",
            "blocks",
            "warmup_blocks",
            "windows",
            "warmup_windows",
        )
    }


def account(plan, workers, selected):
    """One block is one worker, family, combination and replicate with all four arms."""
    identities, keep = _panel(plan, selected)
    require(
        type(workers) is dict
        and set(workers) == set(trial.DIRECT)
        and all(type(w) is dict and type(w.get("pid")) is int for w in workers.values())
        and len({w["pid"] for w in workers.values()}) == 2,
        "missing or reused direct worker",
    )
    rows = {key: _total([]) for key in sorted(set(identities.values()))}
    answers = workers[trial.DIRECT[0]].get("answers")
    require(type(answers) is dict, "missing greedy references")
    for mode in trial.DIRECT:
        worker = workers[mode]
        # collect binds plan, arm order, full block coverage, dispatch and exact
        # clock boundaries, but deliberately drops warmup from comparison rows.
        try:
            audit.collect(plan, worker, mode, answers, defaultdict(dict), {})
        except (KeyError, IndexError, TypeError, AttributeError) as exc:
            raise ValueError("incomplete CPU worker record") from exc
        for row in worker["rows"]:
            total = rows[identities[row["input"], row["limit"]]]
            stamps = row["stamps"]
            duration = stamps[-1] - stamps[0]
            total["active_ns"] += duration
            total["windows"] += 1
            if row["block"] < 0:
                total["warmup_ns"] += duration
                total["warmup_windows"] += 1
    for total in rows.values():
        for prefix, count in (("", 9), ("warmup_", 1)):
            blocks = count * len(trial.DIRECT) * len(trial.decode.FAMILIES)
            require(
                total[prefix + "windows"] == blocks * len(trial.trial.ARMS), "incomplete CPU block"
            )
            total[prefix + "blocks"] = blocks
    return dict(
        schema="switch-feasible-cost/v1",
        scope="tiny_qwen3_next_cpu",
        synthetic=True,
        cells=[dict(batch=b, limit=n, **value) for (b, n), value in rows.items()],
        all=_total(rows.values()),
        selected=_total([row for key, row in rows.items() if key in keep]),
        skipped=_total([row for key, row in rows.items() if key not in keep]),
        business_requests_credited=0,
        device_requested=False,
        service_evidence=False,
        query_rewrite_measured=False,
        deployment_permitted=False,
    )
