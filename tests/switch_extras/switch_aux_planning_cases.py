"""Cross-component synthetic planning checks. These packets are never service evidence."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import switch_joint_cases as paired
import switch_speculation_cases as draft
import switch_transition_cases as transitions
import switch_visual_tokens_cases as grids

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import switch_joint as joint
    import switch_joint_evidence as evidence
    import switch_joint_rank as rank
    import switch_profile
    import switch_space as space
    import switch_traffic as traffic
    from switch_trial import digest
finally:
    sys.path.pop(0)


def example():
    """One mixed fixture with matched, costly, unknown and unsupported choices."""
    case = grids.with_vision(joint.load(joint.CONFIG))
    case.pop("evidence")
    case["synthetic"] = True
    case["model"].update(
        name="cpu-planning-example",
        config_sha256=digest("fixture-config"),
        weight_index_sha256=digest("fixture-index"),
    )
    base = case["baseline"]
    case["space"] = {k: [v] for k, v in base.items()}
    case["space"]["mtp"] = [0, 1, 2, 3, 4, 5]
    case["price"] = dict(
        card_seconds=100000,
        prefill_tps=1000,
        decode_tps=300,
        vision_patches_per_s=400,
        draft_tps=300,
        setup_s=1,
    )
    draft.enable(case)
    for n in (1, 2, 3):
        for i in range(len(case["workloads"])):
            draft.add(case, dict(base, mtp=n), index=i, accepted=0 if n == 3 else None)
    return case


class AuxiliaryPlanning(unittest.TestCase):
    def setUp(self):
        self.case = example()
        self.base = self.case["baseline"]
        self.profile = switch_profile.analyze(joint.EXAMPLES / "compute", expected_ranks=4)

    def test_unobserved_steps_do_not_earn_compute_credit(self):
        c = joint.load(joint.CONFIG)
        p = dict(features=dict(compute=1, communication=0, memory=0, gap=0))
        cfg = dict(c["baseline"], mtp=1)
        self.assertEqual(
            rank.priority(c, cfg, p, space.estimate(c, cfg))["hints"]["compute_path"], 0
        )
        self.assertEqual(space.estimate(c, dict(cfg, mtp=2))["reason"], "mtp_layout")

    def test_cold_order_costs_and_features(self):
        c, p = self.case, self.profile
        design = space.enumerate_space(c)
        self.assertEqual(design["rejected"], {"mtp_layout": 1})
        self.assertEqual(design["visual_workloads"][0]["visual_tokens"], 16)
        result = rank.plan(c, design, p, joint.defaults(c, p))
        self.assertFalse(result["device_requested"] or result["deployment_permitted"])
        self.assertEqual(result["observations"], [])
        rows = result["decision"]["ranking"]
        self.assertEqual([r["settings"]["mtp"] for r in rows], [2, 1, 4, 3])
        self.assertAlmostEqual(rows[0]["speculation"]["net_gain"], 3 / 1.3 - 1)
        self.assertEqual(rows[2]["hints"]["compute_path"], 0)
        self.assertLess(rows[-1]["hints"]["compute_path"], 0)
        self.assertEqual(len({len(rank.encode(c, r["settings"], p)) for r in rows}), 1)
        self.assertTrue(all(not r["memory"]["evidence"] and not r["transfer"] for r in rows))
        unobserved = deepcopy(c)
        unobserved["speculation"]["history"] = []
        cfg = rows[0]["settings"]
        self.assertNotEqual(rank.encode(c, cfg, p), rank.encode(unobserved, cfg, p))
        self.assertEqual(traffic.cost(c, cfg, 3), traffic.cost(unobserved, cfg, 3))
        self.assertAlmostEqual(
            rows[0]["card_seconds"] - rows[1]["card_seconds"], 4 * 4 * 66 * 15 / 300
        )
        self.assertEqual(rows[0]["estimate"]["draft_workspace_bytes"], 32 * 2 * 4096)
        c["speculation"]["history"].pop()
        partial = rank.priority(c, rows[-1]["settings"], p, rows[-1]["estimate"])
        self.assertLess(partial["hints"]["compute_path"], 0)
        self.assertFalse(partial["speculation"]["known"])

    def test_expanded_input_once_scratch_and_capacity_guards(self):
        c, cfg = self.case, dict(self.base, mtp=2, max_model_len=8210)
        self.assertTrue(space.estimate(c, cfg)["feasible"])
        self.assertEqual(space.estimate(c, dict(cfg, max_model_len=8209))["reason"], "context")
        c.pop("speculation")
        cfg = dict(self.base)
        text = deepcopy(c)
        text["workloads"][0].pop("vision")
        vis = space.estimate(c, cfg)
        no_pixels = space.estimate(text, cfg)
        self.assertEqual(vis["cache_bytes"], no_pixels["cache_bytes"])
        self.assertEqual(vis["weights_gib"], no_pixels["weights_gib"])
        self.assertAlmostEqual(
            vis["peak_gib"] - no_pixels["peak_gib"], vis["vision_workspace_bytes"] / 2**30
        )
        text["model"].pop("vision_config")
        original = space.estimate(text, cfg)
        self.assertAlmostEqual(
            vis["weights_gib"] - original["weights_gib"], vis["vision_weights_gib"] * 0.98 * 0.75
        )
        c["hardware"]["hbm_gib"] = vis["peak_gib"] + c["hardware"]["reserve_gib"] - 1e-6
        self.assertEqual(space.estimate(c, cfg)["reason"], "hbm")
        self.assertTrue(space.estimate(text, cfg)["feasible"])

    def test_equal_lengths_different_grids_and_arrival_load(self):
        c = self.case
        c.pop("speculation")
        c["workloads"] = [deepcopy(c["workloads"][0]) for _ in range(2)]
        with self.assertRaisesRegex(ValueError, "duplicate workload"):
            space.enumerate_space(c)
        c["workloads"][1]["vision"]["items"][0]["grid_thw"] = [1, 2, 8]
        fixed = space.estimate(c, self.base)
        fixed_cost = traffic.cost(c, self.base, 3)
        c["traffic"] = [
            dict(workload_sha256=digest(w), concurrency=16, cache_hit_rate=0, arrivals_ms=[0] * 16)
            for w in c["workloads"]
        ]
        mixed = space.estimate(c, self.base)
        self.assertEqual(mixed["vision_workspace_bytes"], 32 * fixed["vision_workspace_bytes"])
        self.assertGreater(traffic.cost(c, self.base, 3), fixed_cost)
        text = deepcopy(c)
        for w, row in zip(text["workloads"], text["traffic"]):
            w.pop("vision")
            row["workload_sha256"] = digest(w)
        self.assertAlmostEqual(
            traffic.cost(c, self.base, 3) - traffic.cost(text, self.base, 3),
            2 * 4 * 4 * 32 * 64 / 400,
        )

    def test_no_underpriced_or_service_plans_and_no_future_context(self):
        c, p = self.case, self.profile
        for key in ("draft_tps", "vision_patches_per_s"):
            broken = deepcopy(c)
            broken["price"].pop(key)
            with self.assertRaisesRegex(ValueError, key):
                traffic.cost(broken, dict(self.base, mtp=2), 3)
        policy = joint.defaults(c, p)
        with self.assertRaisesRegex(ValueError, "offline"):
            evidence.validate_policy(c, p, dict(policy, scope="service"))
        with self.assertRaisesRegex(ValueError, "future"):
            rank.plan(c, space.enumerate_space(c), p, policy, before="2026-01-09")
        with self.assertRaisesRegex(ValueError, "speculation"):
            rank.plan(c, space.enumerate_space(c), p, dict(policy, runtime_sha256=digest("other")))

    def test_two_step_replay_keeps_draft_samples_out_of_target_observations(self):
        fixture = paired.Decisions()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        c = fixture.case = draft.enable(grids.with_vision(fixture.case))
        c["space"] = {k: [v] for k, v in c["baseline"].items()}
        c["space"]["mtp"] = [0, 1, 2, 3, 4]
        c["speculation"].update(output_mode="natural", references=list(map(digest, fixture.ref)))
        for i in range(len(fixture.ref)):
            draft.add(c, dict(c["baseline"], mtp=2), index=i)
        fixture.profile = self.profile
        fixture.policy = joint.defaults(c, self.profile)
        fixture.space = space.enumerate_space(c)
        observations = []
        for _ in range(2):
            step = fixture.plan(observations)["decision"]
            self.assertEqual(step["method"], "profile_seed")
            observations.append(fixture.simulate(step["request"]))
        after = fixture.plan(observations)
        self.assertEqual(after["decision"]["method"], "two")
        self.assertEqual(after["scope"], "offline")
        self.assertEqual(len(after["observations"]), 2)
        sample = c["speculation"]["history"][0]["payload"]["runs"][0]["sample_sha256"]
        observations[0]["cells"][0]["pairs"][0][0]["sample_id"] = sample
        with self.assertRaisesRegex(ValueError, "already included in prior"):
            fixture.plan(observations)

    def test_tower_not_declared_by_target_cannot_be_substituted(self):
        fixture = transitions.TransitionTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fixture.case = grids.with_vision(fixture.case)
        result = fixture.route()
        self.assertEqual(result["action"], "reject")
        self.assertIn("vision_config mismatch", result["reason"])

    def test_cli_mixed_plan_and_byte_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            c, out = Path(tmp) / "case.json", Path(tmp) / "result"
            c.write_text(json.dumps(self.case), encoding="utf-8")
            cmd = [
                sys.executable,
                "-B",
                "-X",
                "utf8",
                "scripts/switch_loop.py",
                "joint",
                "plan",
                str(c),
                "examples/switch_profile/compute",
            ]
            for arg in ("--out", "--replay"):
                result = subprocess.run([*cmd, arg, str(out)], cwd=ROOT, capture_output=True)
                self.assertEqual(result.returncode, 0, (result.stderr + result.stdout)[-1500:])
                summary = json.loads(result.stdout)
                self.assertEqual(summary["scope"], "offline")
                self.assertEqual(summary["feasible"], 4)
                self.assertFalse(
                    summary["next_request"]["device_requested"] or summary["deployment_permitted"]
                )
                self.assertEqual(summary["next_request"]["treatment"]["mtp"], 2)
            self.assertTrue(summary["replayed"])
            self.assertFalse(json.loads((out / "report.json").read_bytes())["device_requested"])
            self.assertIn("visual_workloads", json.loads((out / "space.json").read_bytes()))
