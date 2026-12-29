"""Fixture-only closed leases. No allocator, device, model, or measured runtime."""

from copy import deepcopy
from fractions import Fraction
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
with patch.object(sys, "path", [str(ROOT / "scripts"), str(Path(__file__).parent), *sys.path]):
    import switch_rewrite_budget_cases as paid
    import switch_rewrite_separation as separation
    import switch_screen_leases as leases
    import switch_screen_usage_cases as samples
    from switch_trial import digest


def example_screen_ledger(plan, decision, *, clock_sha256=None, start_ns=1, receipts=None):
    """Synthesize enough time for each activation. Only usable in an isolated test."""
    if plan["scope"] != "fixture":
        raise ValueError("fixture plan required")
    clock = digest("example clock") if clock_sha256 is None else clock_sha256
    result = dict(
        schema="switch-screen-leases/v1",
        plan_sha256=digest(plan),
        decision_sha256=digest(decision),
        clock_sha256=clock,
        leases=[],
    )
    for i, (row, proofs) in enumerate(zip(decision["observations"], decision["screen_proofs"])):
        by_arm = row["screen_usage"]["by_arm"]
        if receipts is not None:
            arms = [arm for cell in receipts[i]["cells"] for pair in cell["pairs"] for arm in pair]
        cells = 1 if "wall" in row else len(row["cells"])
        rounds = len(proofs) // (2 * cells)
        cursor = start_ns + 5
        marks = []
        for j, (sample, ranks) in enumerate(proofs):
            turn = j // 2 % rounds
            data = by_arm[("control", "treatment")[(turn + j) % 2]]
            warmup = data["warmup_floor_ns"]
            demand = warmup if turn == 0 else data["observed_floor_ns"] - warmup
            units = cells * len(ranks) * (1 if turn == 0 else rounds - 1)
            end = cursor + max(1, (demand + units - 1) // units)
            if receipts is not None:
                requests = arms[j]["requests"]
                groups = requests if "wall" in row else [requests]
                end = cursor + math.ceil(
                    10**6
                    * max(
                        Fraction(str(r.get("arrival_ms", 0))) + Fraction(str(r["end_ms"]))
                        for group in groups
                        for r in group
                    )
                )
            marks.append(
                dict(sample_sha256=sample, ranks_sha256=digest(ranks), start_ns=cursor, end_ns=end)
            )
            cursor = end + 1
        result["leases"].append(
            dict(
                step=i,
                lease_sha256=digest(["screen lease", row["evidence"]]),
                release_sha256=digest(["screen release", row["evidence"]]),
                clock_sha256=clock,
                hardware_sha256=plan["arms"]["new_native"]["hardware_sha256"],
                devices=max(len(ranks) for _, ranks in proofs),
                start_ns=start_ns,
                end_ns=cursor + 5,
                activations=marks,
            )
        )
        start_ns = cursor + 7
    return result


class ScreenStep(unittest.TestCase):
    def example(self, fixture):
        f, request, receipt = fixture()
        request["step"] = 3
        receipt["request_sha256"] = digest(request)
        row, usage = samples.ScreenUsage().assess(f, request, receipt)
        row["screen_usage"] = usage
        proofs = separation.identities(receipt)
        hardware = digest("test hardware")
        plan = dict(scope="fixture", arms={"new_native": {"hardware_sha256": hardware}})
        decision = dict(observations=[row], screen_proofs=[proofs])
        lease = example_screen_ledger(plan, decision)["leases"][0]
        lease["step"] = request["step"]
        return dict(
            request=request,
            row=row,
            proofs=proofs,
            lease=lease,
            receipt=receipt,
            hardware_sha256=hardware,
            clock_sha256=lease["clock_sha256"],
        )

    def test_move_one_ns_between_adjacent_control_activations(self):
        for fixture, elapsed in ((samples._fixed, 6_000_000), (samples._arrivals, 130_000_000)):
            args = self.example(fixture)
            self.assertFalse(args["row"]["screening_pass"])
            full = leases.verify_step(**args)
            self.assertTrue(full["activation_floor_checked"])
            marks = args["lease"]["activations"]
            self.assertEqual(marks[3]["end_ns"] - marks[3]["start_ns"], elapsed)
            marks[3]["end_ns"] -= 1
            marks[4]["start_ns"] -= 1
            self.assertEqual(
                leases.verify_step(**dict(args, receipt=None)),
                dict(full, activation_floor_checked=False),
            )
            with self.assertRaisesRegex(ValueError, "activation floor"):
                leases.verify_step(**args)

    def test_step_rejects_relabelled_timings_topology_and_proofs(self):
        base = self.example(samples._fixed)
        for key in ("hardware_sha256", "clock_sha256"):
            with self.assertRaises(ValueError):
                leases.verify_step(**dict(base, **{key: digest("other")}))
        for edit in ("receipt", "request", "proof", "step", "identity", "ranks", "devices"):
            args = deepcopy(base)
            if edit == "receipt":
                args["receipt"]["cells"][0]["pairs"][0][0]["requests"][0]["end_ms"] -= 1
            elif edit == "request":
                args["request"]["control"]["tp"] = 2
            elif edit == "proof":
                args["proofs"][0][0] = digest("other")
            elif edit == "step":
                args["lease"]["step"] = 0
            elif edit == "identity":
                args["lease"]["release_sha256"] = args["proofs"][0][1]["0"]
            elif edit == "ranks":
                args["row"]["screen_usage"]["by_arm"]["control"]["cards"] = 2
            else:
                args["lease"]["devices"] = 3
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                leases.verify_step(**args)


class ClosedScreens(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base = paid.RewriteBudget
        base.setUpClass()
        cls.addClassCleanup(base.doClassCleanups)
        trial = base()
        trial.setUp()
        cls.addClassCleanup(trial.doCleanups)
        first = trial.replay()["decision"]["request"]
        history = [trial.f.simulate(first, (1.15, 1.3))]
        second = trial.replay(history)["decision"]["request"]
        cls.receipts = [*history, trial.f.simulate(second)]
        cls.decision = trial.replay(cls.receipts)
        key = cls.decision["decision"]["rewrite_validation"]["plan_sha256"]
        cls.plan = next(e["plan"] for e in trial.entries if digest(e["plan"]) == key)
        cls.ledger = example_screen_ledger(cls.plan, cls.decision)

    def verify(self, ledger, decision=None, store=None):
        return leases.verify(
            self.plan,
            decision or self.decision,
            ledger,
            executions=store or separation.Executions(),
        )

    def test_unequal_workloads_require_actual_activation_times_before_next_step(self):
        i = 0
        args = dict(
            request=self.decision["requests"][i],
            row=self.decision["observations"][i],
            proofs=self.decision["screen_proofs"][i],
            receipt=self.receipts[i],
            hardware_sha256=self.plan["arms"]["new_native"]["hardware_sha256"],
            clock_sha256=self.ledger["clock_sha256"],
        )
        with self.assertRaisesRegex(ValueError, "activation floor"):
            leases.verify_step(**args, lease=self.ledger["leases"][i])
        full = example_screen_ledger(self.plan, self.decision, receipts=self.receipts)
        report = leases.verify_step(**args, lease=full["leases"][i])
        self.assertEqual(report, dict(self.verify(full)["steps"][i], activation_floor_checked=True))

    def test_bill_warmups_and_idle_per_step_and_register_only_leases(self):
        ledger = deepcopy(self.ledger)
        bills = self.decision["decision"]["screen_budget"]["screen_charges_ns"]
        last = ledger["leases"][-1]
        last["end_ns"] += bills[-1]
        store = separation.Executions()
        report = self.verify(ledger, store=store)
        costs = [(r["end_ns"] - r["start_ns"]) * r["devices"] for r in ledger["leases"]]
        self.assertEqual(report["total_ns"], sum(costs))
        self.assertEqual(report["charged_ns"], bills[0] + costs[1])
        self.assertGreater(report["charged_ns"], max(sum(costs), sum(bills)))
        self.assertEqual(len(store.windows), 2)
        self.assertEqual(len(store.ids), 4)
        self.assertTrue(store.ids.isdisjoint(self.decision["verified_ids"]))
        other = separation.Executions()
        other._leases([last])
        with self.assertRaisesRegex(ValueError, "proof reused"):
            store.compare(other)

    def test_asymmetric_arms_and_odd_repeats_restart_at_each_fixed_workload(self):
        for mixed in (False, True):
            cells = 1 if mixed else 2
            arms = dict(control=4, treatment=2)
            data = {
                name: dict(
                    cards=cards,
                    activations=5 * cells,
                    observed_floor_ns=5 * cells * cards,
                    warmup_floor_ns=cells * cards,
                )
                for name, cards in arms.items()
            }
            row = dict(
                cells=[{}, {}],
                screen_usage=dict(
                    schema="switch-screen-usage/v1",
                    by_arm=data,
                    observed_floor_ns=30 * cells,
                    declared_overhead_ns=0,
                    quoted_ns=100,
                    charged_ns=100,
                ),
            )
            if mixed:
                row["wall"] = {"control": [], "treatment": []}
            proofs, stamps = [], []
            for cards in [4, 2, 2, 4, 4, 2, 2, 4, 4, 2] * cells:
                i = len(stamps)
                ranks = {str(r): digest([i, r]) for r in range(cards)}
                proofs.append([digest(i), ranks])
                stamps.append(
                    dict(
                        sample_sha256=digest(i),
                        ranks_sha256=digest(ranks),
                        start_ns=i + 1,
                        end_ns=i + 2,
                    )
                )
            lease = dict(step=0, start_ns=1, end_ns=1 + len(stamps), devices=6, activations=stamps)
            self.assertEqual(leases._step(row, proofs, lease, 100)["actual_ns"], 60 * cells)
            # Keep order and digests aligned but change which arm owns four cards.
            proofs[:2] = proofs[1::-1]
            for target, (sample, ranks) in zip(stamps, proofs):
                target.update(sample_sha256=sample, ranks_sha256=digest(ranks))
            with self.assertRaisesRegex(ValueError, "topology"):
                leases._step(row, proofs, lease, 100)

    def test_closed_order_and_identity_or_nothing(self):
        for field in ("plan_sha256", "decision_sha256", "clock_sha256"):
            with self.assertRaises(ValueError):
                self.verify(dict(self.ledger, **{field: digest("other")}))
        for field, value in (
            ("hardware_sha256", digest("other")),
            ("clock_sha256", digest("other")),
            ("devices", 3),
            ("devices", True),
            ("step", False),
            ("start_ns", -1),
            ("end_ns", 5),
            ("end_ns", 2**63),
            ("release_sha256", "0" * 64),
            ("lease_sha256", self.decision["verified_ids"][0]),
        ):
            ledger = deepcopy(self.ledger)
            ledger["leases"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.verify(ledger)
        for action in ("drop", "repeat", "swap", "omit", "clock", "rank", "overlap", "open"):
            ledger = deepcopy(self.ledger)
            a, b = ledger["leases"]
            marks = b["activations"]
            if action == "drop":
                ledger["leases"].pop()
            elif action == "repeat":
                b["release_sha256"] = a["lease_sha256"]
            elif action == "swap":
                marks[0]["sample_sha256"], marks[1]["sample_sha256"] = (
                    marks[1]["sample_sha256"],
                    marks[0]["sample_sha256"],
                )
            elif action == "omit":
                marks.pop()
            elif action == "clock":
                marks[1]["start_ns"] = marks[0]["end_ns"] - 1
            elif action == "rank":
                marks[0]["ranks_sha256"] = digest("other")
            elif action == "overlap":
                b["start_ns"] = a["end_ns"] - 1
            else:
                del b["release_sha256"]
            store = separation.Executions()
            with self.subTest(action=action), self.assertRaises(ValueError):
                self.verify(ledger, store=store)
            self.assertFalse(store.ids or store.windows)

    def test_spare_time_cannot_hide_a_short_arm_or_warmup(self):
        for index in (0, 1, 2, 3, 8, 15):
            ledger = deepcopy(self.ledger)
            lease = ledger["leases"][-1]
            marks = lease["activations"]
            marks[index]["end_ns"] -= 1
            lease["end_ns"] += 10**12
            with self.subTest(index=index), self.assertRaisesRegex(ValueError, "floor"):
                self.verify(ledger)

    def test_failed_rows_and_accounting_drift_are_not_zero(self):
        for edit in ("hard", "charge", "quote", "usage", "scope"):
            decision = deepcopy(self.decision)
            row = decision["observations"][0]
            if edit == "hard":
                row["hard_failures"].append("termination")
            elif edit == "charge":
                decision["decision"]["screen_budget"]["screen_charges_ns"][0] -= 1
            elif edit == "quote":
                row["screen_usage"]["quoted_ns"] += 10**14
            elif edit == "usage":
                row["screen_usage"]["observed_floor_ns"] = 0
            else:
                row["scope"] = "service"
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                self.verify(dict(self.ledger, decision_sha256=digest(decision)), decision)


if __name__ == "__main__":
    unittest.main()
