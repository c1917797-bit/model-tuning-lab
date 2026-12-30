"""A signed capture must survive replay and steer a real subsequent draw."""

from copy import deepcopy
import unittest

import switch_ascend_replica_profile_cases as processes
import switch_joint_cases as fx

digest = fx.digest
rank = fx.rank


class Feedback(unittest.TestCase):
    def test_tp4_to_two_replicas_preserves_real_layout_in_decision_input(self):
        f = processes.Profiles()
        f.setUp()
        self.addCleanup(f.doCleanups)
        f.collect(1)
        f.collect(2)
        root = f.root
        before = processes.rp._read(root / "baseline")
        after = processes.rp._read(root / "reprofile")
        self.assertIn("synchronization", after["profile"])
        pair = processes.rp.pair(root / "baseline", root / "reprofile")
        for phase in ("prefill", "decode"):
            timing = pair["phases"][phase]["synchronization"]
            self.assertEqual(timing["before"]["dp"], 1)
            self.assertEqual(timing["after"]["dp"], 2)
        for record in (before, after):
            view = record["profile"]
            self.assertEqual(view["evidence_sha256"], digest(view["synchronization"]))
            sync = view["synchronization"]["phases"]["prefill"]
            self.assertEqual(sync["steps"][0]["tokens"], 10)
            self.assertEqual(sum(sync["steps"][0]["replica_tokens"]), 10)


class Replay(unittest.TestCase):
    def setUp(self):
        f = self.f = fx.Decisions()
        f.setUp()
        self.addCleanup(f.doCleanups)
        f.case["target_replicas"] = True
        f.case["space"].update(pp=[1], mtp=[0], prefix_cache=[0])
        f.space = fx.switch_space.enumerate_space(f.case)
        f.profile = self.capture(f.case["baseline"], "comm", "base")
        f.policy.update(case_sha256=digest(f.case), profile_sha256=f.profile["evidence_sha256"])

    def capture(self, cfg, family, token):
        # The histogram fixtures use exactly the same four requests in every round.
        profile = deepcopy(self.f.profile)
        profile.update(evidence_sha256=digest(["csv", token, family]), synthetic=True)
        layout = dict(
            prompts=[dict(tokens=n, sha256=digest(i)) for i, n in enumerate([8, 3, 7, 2])],
            settings=cfg,
            resources=[0, 1, 2, 3],
            grant_sha256=digest("grant"),
            lease_sha256=digest(["fixture lease", token]),
            clock_sha256=digest("boot"),
        )
        timelines = {}
        bounds = {}
        for i in range(4):
            bounds[i] = {}
            timelines[i] = []
            for step, p in enumerate(("prefill", "decode", "decode"), 1):
                begin = step * 200
                end = begin + 100 - 5 * i
                bounds[i][step] = (begin, end, p, 20 if step == 1 else 4)
                timelines[i].append((begin, end, family, "fixture"))
        dominant = fx.switch_profile.KINDS[family]
        profile["dominant"] = dominant
        for p in rank.feedback.PHASES:
            profile["phases"][p]["dominant"] = dominant
        rank.feedback.seal(profile, timelines, bounds, layout)
        return profile

    def paired(self, request, family):
        raw = self.f.simulate(request, (1.25, 1.3))
        after = self.capture(request["treatment"], family, request["candidate"])
        raw.update(
            reprofile_phase="decode",
            after_profile_sha256=after["evidence_sha256"],
            synchronization=after["synchronization"],
        )
        return raw

    def test_paired_update_bound_to_prefix_and_gp_not_training_labels(self):
        from unittest.mock import patch

        initial = self.f.plan()["decision"]["request"]
        first = self.paired(initial, "comm")
        draw = self.f.plan([first])["decision"]
        self.assertEqual(draw["request"]["profile_update_sha256"], digest(draw["profile_update"]))
        self.assertEqual(draw["profile_update"]["phases"]["decode"]["dominant"], "communication")
        self.assertFalse(draw["profile_update"]["causal_gain_proven"])
        second = self.paired(draw["request"], "compute")
        with patch.object(rank, "search", wraps=rank.search) as gp:
            result = self.f.plan([first, second])
        decision = result["decision"]
        self.assertEqual(decision["method"], "two")
        self.assertEqual(
            decision["profile_update"]["evidence_sha256"], second["after_profile_sha256"]
        )
        x, y, q = gp.call_args.args[:3]
        self.assertEqual(y, [r["margins"] for r in result["observations"]])
        self.assertTrue(any(any(row) for row in gp.call_args.kwargs["successors"]))
        extra = rank.feedback.interactions(decision["profile_update"], initial["treatment"])
        self.assertEqual(
            x[0], rank.encode(self.f.case, initial["treatment"], self.f.profile) + extra
        )
        self.assertTrue(all(len(v) == len(x[0]) for v in q))
        self.assertEqual(result, self.f.plan([first, second]))
        changed = self.paired(draw["request"], "comm")
        alternate = self.f.plan([first, changed])
        self.assertNotEqual(
            decision["request"]["candidate"], alternate["decision"]["request"]["candidate"]
        )
        self.assertNotEqual(
            draw["request"]["candidate"],
            self.f.plan([self.paired(initial, "compute")])["decision"]["request"]["candidate"],
        )
        self.assertEqual(y, [r["margins"] for r in alternate["observations"]])
        self.assertNotEqual(
            decision["ranking"][0]["predicted_margins"],
            alternate["decision"]["ranking"][0]["predicted_margins"],
        )
        with self.assertRaises(ValueError):
            self.f.plan([self.paired(initial, "compute"), second])

    def test_incomplete_or_reused_layout_cannot_steer_new_trial(self):
        request = self.f.plan()["decision"]["request"]
        first = self.paired(request, "compute")
        for field in ("workload_sha256", "lease_sha256", "manifest_sha256", "treatment_sha256"):
            changed = deepcopy(first)
            data = changed["synchronization"]
            data[field] = (
                digest("other")
                if field == "workload_sha256"
                else self.f.profile["synchronization"][field]
            )
            changed["after_profile_sha256"] = digest(data)
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.f.plan([changed])
        stale = deepcopy(first)
        stale["synchronization"]["phases"]["prefill"]["tp_tail_ns"] += 1
        for reseal in (False, True):
            if reseal:
                stale["after_profile_sha256"] = digest(stale["synchronization"])
            with self.assertRaises(ValueError):
                self.f.plan([stale])
        missing = deepcopy(first)
        del missing["synchronization"]
        with self.assertRaises(ValueError):
            self.f.plan([missing])

    def test_inconclusive_profile_stops_without_promoting_a_win(self):
        req = self.f.plan()["decision"]["request"]
        raw = self.paired(req, "comm")
        raw["synchronization"]["consensus"]["decode"] = "unknown"
        raw["after_profile_sha256"] = digest(raw["synchronization"])
        result = self.f.plan([raw])
        self.assertEqual(result["decision"]["action"], "profile_review")
        self.assertNotIn("request", result["decision"])
        self.assertEqual(len(result["observations"]), 1)
