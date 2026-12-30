"""Exercise mixed path and cost feedback on disposable offline receipts."""

from copy import deepcopy
import unittest

import switch_hypic_joint_cases as fixture
from switch_joint_cases import digest, evidence, switch_space


class MixedReplay(unittest.TestCase):
    def setUp(self):
        self.base = fixture.ReplayJoint()
        self.base.setUp()
        self.addCleanup(self.base.doCleanups)
        self.fx = self.base.fx
        self.case, self.policy = self.fx.case, self.fx.policy
        self.policy.update(budget=7, gp_calibration=True)
        self.case["price"] = dict(prefill_tps=10**9, decode_tps=10**9, setup_s=0, card_seconds=1000)
        self.case["baseline"]["prefill_chunk"] = 256
        self.case["space"]["prefill_chunk"] = [256]
        spec = self.case["hypic_replay"]
        spec["schema"] = evidence.mix.SCHEMA
        for row, paths in zip(spec["workloads"], (("build",), ("build", "replay", "bypass"))):
            row["routes"] = [
                dict(id=i, path=path, prefix_sha256=None if path == "bypass" else digest("prefix"))
                for i, path in enumerate(paths)
            ]
        self.base.refresh()

    def attach(self, batch, index, fallback=False):
        work = self.case["workloads"][index]
        cfg = batch["activation"]
        events = []
        for r in self.case["hypic_replay"]["workloads"][index]["routes"]:
            i, path = r["id"], r["path"]
            if path == "replay" and not fallback:
                events.append(
                    dict(
                        id=i,
                        step=2,
                        path=path,
                        source_id=0,
                        restored_tokens=120,
                        physical_tokens=392,
                    )
                )
            else:
                start = 2 if path == "replay" else 0
                for j in range(work["input_tokens"] // cfg["prefill_chunk"]):
                    events.append(
                        dict(
                            id=i,
                            step=start + j,
                            path="bypass" if path == "replay" else path,
                            source_id=None,
                            restored_tokens=0,
                            physical_tokens=cfg["prefill_chunk"],
                        )
                    )
        events.sort(key=lambda e: e["step"])
        batch["hypic_hits"] = {
            k: dict(replica=0, events=deepcopy(events)) for k in batch["rank_proofs"]
        }

    def seal(self, receipt):
        for cell in receipt["cells"]:
            w = cell["workload_sha256"]
            for j, pair in enumerate(cell["pairs"]):
                for batch in pair:
                    for k, row in batch.get("hypic_hits", {}).items():
                        row["trace_sha256"] = evidence.switch_hypic.rank_pin(batch, k, w, row)
                    batch["hypic_observation_sha256"] = evidence.mix.seal(
                        batch, receipt["request_sha256"], w, j
                    )

    def simulate(self, prior=(), *, fallback=False, delay=0, scale=1.2):
        req = self.fx.plan(prior)["decision"]["request"]
        rec = self.fx.simulate(req, (scale, scale))
        for index, cell in enumerate(rec["cells"]):
            for j, pair in enumerate(cell["pairs"]):
                for batch in pair:
                    batch["activation"] = evidence.jc.activation_settings(
                        self.case, batch["activation"]
                    )
                    treatment = batch["arm"] != "control"
                    batch["hypic_tail_ns"] = {
                        k: (delay if k == "2" else delay // 2) if treatment else 0
                        for k in batch["rank_proofs"]
                    }
                    if j:
                        self.attach(batch, index, fallback and treatment)
        self.seal(rec)
        return rec

    def test_capture_binds_ids_before_execution_and_seals_after_release(self):
        releases = []

        def finish(proof, index, offset):
            releases.append((index, offset))
            proof["hypic_tail_ns"] = {k: 120 for k in proof["rank_proofs"]}
            if offset >= 2:
                self.attach(proof, index)
                for k, row in proof["hypic_hits"].items():
                    row["trace_sha256"] = evidence.switch_hypic.rank_pin(
                        proof, k, digest(self.case["workloads"][index]), row
                    )

        rec = self.base.collect(True, finish)
        row = self.fx.plan([rec])["observations"][0]
        self.assertTrue(row["replay_mix"]["matched"])
        self.assertEqual(row["screen_usage"]["by_arm"]["control"]["drain_card_ns"], 8 * 4 * 120)
        releases.clear()
        self.case["hypic_replay"]["workloads"][1]["routes"][2]["id"] = 42
        self.base.refresh()
        with self.assertRaisesRegex(ValueError, "unbound HYPIC route IDs"):
            self.base.collect(True, finish)
        self.assertEqual(releases, [])

    def test_build_replay_bypass_and_no_credit_for_warmup(self):
        self.assertEqual(self.fx.space["hypic_replay"]["required_tokens"], [0, 392])
        rec = self.simulate()
        row = self.fx.plan([rec])["observations"][0]
        self.assertTrue(row["replay_mix"]["matched"])
        for arm in row["replay_mix"]["by_arm"].values():
            self.assertEqual(
                [arm[k] for k in ("requests", "build", "replay", "bypass", "fallback")],
                [12, 6, 3, 3, 0],
            )
            self.assertEqual(arm["restored_tokens"], 360)
            self.assertEqual(arm["physical_tokens"], 3 * (4096 + 512 * 3) - 360)
            self.assertAlmostEqual(arm["token_coverage"], 360 / (3 * (4096 + 512 * 3)))
        self.assertIsNotNone(row["calibration"].get("target_noise"))

    def test_drain_reverses_gain_and_changes_affordable_successor(self):
        self.case["price"]["card_seconds"] = 1
        self.base.refresh()
        early = self.fx.plan([self.simulate(scale=0.5)])
        self.assertTrue(early["observations"][0]["screening_pass"])
        self.assertEqual(early["decision"]["action"], "screen")
        late = self.fx.plan([self.simulate(delay=40000000, scale=0.5)])
        row = late["observations"][0]
        self.assertFalse(row["screening_pass"])
        self.assertLess(row["gain"], 0)
        self.assertIsNotNone(row["calibration"].get("target_noise"))
        self.assertEqual(
            row["screen_usage"]["by_arm"]["treatment"]["drain_card_ns"], 8 * 4 * 40000000
        )
        self.assertEqual(
            late["decision"]["screen_budget"]["spent_ns"], 8 * 4 * (6 + 3 + 40) * 1000000
        )
        self.assertEqual(late["decision"]["action"], "budget_review")

    def test_fallback_consumes_attempt_and_cost_but_never_teaches_a_speedup(self):
        rec = self.simulate(fallback=True, scale=0.5)
        result = self.fx.plan([rec])
        row = result["observations"][0]
        self.assertEqual(row["replay_mix"]["by_arm"]["treatment"]["fallback"], 3)
        self.assertGreater(row["gain"], 0)
        self.assertEqual(row["hard_failures"], [])
        self.assertIsNone(row["margins"])
        self.assertIsNone(result["best_screened"])
        self.assertIsNone(row["calibration"].get("posterior"))
        self.assertEqual(result["gp_calibration"]["trials"][0]["status"], "replay_excluded")
        decision = result["decision"]
        self.assertEqual(decision["remaining"], 6)
        self.assertEqual(decision["screen_budget"]["spent_ns"], 288000000)
        self.assertNotEqual(decision["request"]["candidate"], row["candidate"])
        path = [rec]
        path.append(self.simulate(path))
        self.assertEqual(self.fx.plan(path)["decision"]["method"], "profile_seed")
        path.append(self.simulate(path))
        self.assertEqual(self.fx.plan(path)["decision"]["method"], "two")
        path.append(self.simulate(path, fallback=True))
        after = self.fx.plan(path)
        self.assertEqual(after["gp_calibration"]["excluded"], 2)
        self.assertEqual(after["gp_calibration"]["residuals"], 0)
        self.assertEqual(after["decision"]["lookahead_graph"]["candidates"], 3)

    def test_schedule_and_ownership_rechecked_after_refreshing_all_digests(self):
        rec = self.simulate()
        for change in (
            lambda es: es[-1].update(source_id=2),
            lambda es: es[-1].update(step=1),
            lambda es: es[-1].update(restored_tokens=0, physical_tokens=512),
            lambda es: es[0].update(physical_tokens=257),
            lambda es: es.pop(1),
            lambda es: es[2].update(step=0),
            lambda es: es[0].update(id=True),
        ):
            bad = deepcopy(rec)
            for record in bad["cells"][1]["pairs"][2][0]["hypic_hits"].values():
                change(record["events"])
            self.seal(bad)
            with self.assertRaisesRegex(ValueError, "HYPIC"):
                self.fx.plan([bad])

    def test_no_cross_replica_reuse_or_overbooking(self):
        arm = self.simulate()["cells"][1]["pairs"][1][0]
        cfg = dict(arm["activation"], dp=2, tp=2)
        batch = deepcopy(arm)
        batch["activation"] = cfg

        def verify():
            for k, record in batch["hypic_hits"].items():
                record["trace_sha256"] = evidence.switch_hypic.rank_pin(
                    batch, k, digest(self.case["workloads"][1]), record
                )
            evidence.switch_hypic.verify_hits(self.case, batch, cfg, 1, False)

        cfg["max_num_batched_tokens"] = 511
        for k, r in batch["hypic_hits"].items():
            r["replica"] = int(k) // 2
            if r["replica"]:
                r["events"] = []
        with self.assertRaisesRegex(ValueError, "capacity"):
            verify()
        cfg["max_num_batched_tokens"] = 512
        verify()
        for k in ("0", "1"):
            batch["hypic_hits"][str(int(k) + 2)]["events"].append(
                batch["hypic_hits"][k]["events"].pop()
            )
        with self.assertRaisesRegex(ValueError, "local build"):
            verify()

    def test_drain_and_observations_cannot_be_substituted(self):
        rec = self.simulate(delay=3)
        for change in (
            lambda b: b["hypic_tail_ns"].pop("1"),
            lambda b: b["hypic_tail_ns"].update({"1": False}),
            lambda b: b.update(hypic_tail_ns={"0": 0}),
        ):
            bad = deepcopy(rec)
            change(bad["cells"][0]["pairs"][0][0])
            self.seal(bad)
            with self.assertRaisesRegex(ValueError, "drain"):
                self.fx.plan([bad])
        rec["cells"][1]["pairs"][3][0]["hypic_tail_ns"]["2"] = 0
        with self.assertRaisesRegex(ValueError, "HYPIC"):
            self.fx.plan([rec])

    def test_wrong_group_or_untagged_mixture_rejected(self):
        spec = self.case["hypic_replay"]
        spec["workloads"][1]["routes"][1]["prefix_sha256"] = digest("different")
        with self.assertRaisesRegex(ValueError, "build"):
            switch_space.enumerate_space(self.case)
        spec["schema"] = "switch-hypic-replay/v1"
        with self.assertRaisesRegex(ValueError, "misaligned"):
            switch_space.enumerate_space(self.case)
