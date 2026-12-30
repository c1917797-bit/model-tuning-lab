"""Direct-window accounting with full synthetic onset worker records, no model."""

from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_feasible_cost as cost
    import switch_onset_audit as audit
    import switch_onset_trial as t
    from switch_trial import digest


def fixture(pairs=((1, 8), (5, 5))):
    pins = {key + "_sha256": digest(key) for key in ("manifest", "patch", "kernel", "source")}
    cells = []
    for b, n in pairs:
        chunks = [8, 8] if n == 8 else [5, 5, 5, 1]
        for family in t.decode.FAMILIES:
            cells.append(
                dict(
                    batch=b,
                    limit=n,
                    family=family,
                    input=f"{family}-{b}",
                    native=[n] + [1] * (24 - n),
                    patched=chunks + [1] * 8,
                    tail=([8, 7, 1] if n == 8 else chunks) + [1] * 8,
                )
            )
    plan = dict(package=pins, cells=cells, warmup=1, blocks=8, steps=8, prompt=16)
    answers = {k: [[1] * 24 for _ in v] for k, v in t.decode.subjects().items()}
    workers = {}
    for pid, mode in enumerate(t.DIRECT, 1):
        hits = fallbacks = 0
        rows = []
        for i, (cell, block, arm) in enumerate(t.descriptors(plan, mode)):
            meta = audit._identity(cell, answers, arm)
            hits += meta["dispatch"][0]
            fallbacks += meta["dispatch"][1]
            # Deliberately overlapping process-relative origins, large gaps,
            # unequal worker/family durations and disproportionately costly warmup.
            start = 2**54 + i * 100000
            span = (
                (1000 if block < 0 else 100) + pid + cell["batch"] + int(cell["family"] == "shared")
            )
            end = start + span
            rows.append(
                dict(
                    input=cell["input"],
                    limit=cell["limit"],
                    block=block,
                    arm=arm,
                    tail=start + 20,
                    selected=end + 70,
                    stamps=[start] + [end + j * 100 for j in range(9)],
                    max_abs=0.0,
                    **meta,
                )
            )
        events = [
            dict(
                **pins,
                kind="prefill",
                role="cpu-worker",
                pid=pid,
                event="MST_PREFILL_" + tag,
                hit=h,
                fallback=f,
            )
            for tag, h, f in (
                ("ACTIVE", 0, 0),
                ("FALLBACK", 0, 1),
                ("HIT", 1, 2),
                ("ROLLBACK", hits, fallbacks),
            )
        ]
        workers[mode] = dict(
            pid=pid,
            mode=mode,
            threads=1,
            plan_sha256=digest(plan),
            rows=rows,
            answers=deepcopy(answers),
            rollback={k: dict(answers=digest(v), max_abs=0.0) for k, v in answers.items()},
            activation=dict(
                pid=pid, active=True, restored=True, hit=hits, fallback=fallbacks, events=events
            ),
        )
    return plan, workers


class FeasibleCost(unittest.TestCase):
    def test_exact_cost_includes_all_four_arms_both_families_and_warmup(self):
        plan, workers = fixture()
        pin = digest([plan, workers])
        report = cost.account(plan, workers, [(5, 5)])
        self.assertEqual(digest([plan, workers]), pin)
        self.assertEqual(json.loads(json.dumps(report)), report)
        for group, b in (("selected", 5), ("skipped", 1)):
            warm = 16 * (1800 + 2 + b)
            self.assertEqual(
                report[group],
                dict(
                    active_ns=warm + 128 * (900 + 2 + b),
                    warmup_ns=warm,
                    blocks=36,
                    warmup_blocks=4,
                    windows=144,
                    warmup_windows=16,
                ),
            )
            self.assertIn(dict(batch=b, limit=5 if b == 5 else 8, **report[group]), report["cells"])
        for key, value in report["all"].items():
            self.assertEqual(value, report["selected"][key] + report["skipped"][key])
        self.assertFalse(report["device_requested"] or report["service_evidence"])
        self.assertEqual(report["business_requests_credited"], 0)

    def test_partial_panel_and_empty_selection(self):
        plan, workers = fixture(((1, 8),))
        for selection, empty in (([], "selected"), ([[1, 8]], "skipped")):
            result = cost.account(plan, workers, selection)
            self.assertEqual(len(result["cells"]), 1)
            self.assertEqual(set(result[empty].values()), {0})

    def test_reject_ambiguous_or_unpaired_selection(self):
        plan, workers = fixture()
        for selected in (
            [(True, 8)],
            [(1, 8), (1, 8)],
            [(5, 8)],
            [(1, 8.0)],
            [(1, 8, "shared")],
            None,
        ):
            with self.assertRaises(ValueError):
                cost.account(plan, workers, selected)
        for cells in (plan["cells"][:-1], plan["cells"] * 2, []):
            with self.assertRaises(ValueError):
                cost.account(dict(plan, cells=cells), workers, [])

    def test_reject_missing_duplicate_or_unbound_windows_even_when_skipped(self):
        plan, workers = fixture()
        for mutate in (
            lambda w: w.pop("direct1"),
            lambda w: w["direct1"].update(pid=1),
            lambda w: w["direct1"].update(plan_sha256="0" * 64),
            lambda w: w["direct1"]["rows"].pop(0),
            lambda w: w["direct1"]["rows"].pop(),
            lambda w: w["direct1"]["rows"].__setitem__(1, w["direct1"]["rows"][0]),
            lambda w: w["direct1"]["rows"][2].pop("tail"),
            lambda w: w["direct1"]["rows"][2].update(selected=False),
            lambda w: w["direct1"]["rows"][2]["stamps"].__setitem__(0, 2**54),
            lambda w: w["direct0"]["rows"][0]["stamps"].pop(),
        ):
            changed = deepcopy(workers)
            mutate(changed)
            with self.assertRaises(ValueError):
                cost.account(plan, changed, [])


if __name__ == "__main__":
    unittest.main()
