"""Scope separation for offline auxiliary inputs. All reviews use disposable fixtures."""

from copy import deepcopy
import unittest

import switch_holdout_cases as fixture
import switch_speculation_cases as speculation
from switch_holdout_cases import digest, jc, memory, transfer


class JointScope(unittest.TestCase):
    def setUp(self):
        self.data = fixture.JointHoldout()
        self.data.setUp()
        self.addCleanup(self.data.doCleanups)
        self.f = self.data.f

    def target(self, case, cfg=None):
        policy = dict(self.f.policy, scope="offline")
        for key in ("runtime_sha256", "references", "output_mode"):
            if "speculation" in case:
                policy[key] = case["speculation"][key]
        return jc.memory_target(case, policy, self.f.profile, cfg or self.f.cfg)

    def visual(self, kind="image", grid=(1, 4, 4)):
        case = deepcopy(self.f.case)
        case["model"]["vision_config"] = dict(
            depth=2,
            hidden_size=16,
            intermediate_size=32,
            num_heads=2,
            in_channels=3,
            patch_size=2,
            temporal_patch_size=2,
            spatial_merge_size=2,
            out_hidden_size=case["model"]["structure"]["hidden_size"],
            num_position_embeddings=16,
            deepstack_visual_indexes=[],
        )
        w = case["workloads"][0]
        w["vision"] = dict(
            text_tokens=w["input_tokens"] - 4,
            items=[dict(kind=kind, grid_thw=list(grid), tokens=4)],
        )
        return case

    def test_legacy_fixed_and_arrival_identity_unchanged(self):
        for mixed in (False, True):
            case = deepcopy(self.f.case)
            if mixed:
                case["traffic"] = [
                    dict(concurrency=1, arrivals_ms=[0], cache_hit_rate=0)
                    for _ in case["workloads"]
                ]
            self.assertFalse(jc.uses_auxiliary(case))
            cfg = dict(self.f.cfg, mtp=1)
            p = jc.contract(case, self.f.policy, self.f.profile, cfg)
            # Reconstruct the original v1 wire layout. New records bind the mode.
            self.assertIs(p.pop("chunked_prefill"), True)
            old = digest(
                [
                    p["name"],
                    p["hardware"],
                    p["control"],
                    p["workloads"],
                    p["weight_index_sha256"],
                    p["config_sha256"],
                    p["output_mode"],
                    p["references"],
                    p["runtime_sha256"],
                    p["scope"],
                    p["limits"]["ttft_ratio"],
                    p["limits"]["tpot_ratio"],
                    p["limits"]["throughput_ratio"],
                    p["dominant"],
                    p["traffic"],
                ]
            )
            self.assertEqual(jc.target_for(case["model"], p)["workload"], "joint-service-" + old)
            self.assertFalse(jc.uses_auxiliary(p))

    def test_visual_model_modality_and_equal_size_grids_are_distinct(self):
        image = self.visual()
        tower_only = deepcopy(image)
        del tower_only["workloads"][0]["vision"]
        other = deepcopy(image)
        other["model"]["vision_config"]["patch_size"] = 4
        cases = (
            self.f.case,
            tower_only,
            image,
            other,
            self.visual("video"),
            self.visual(grid=(1, 2, 8)),
        )
        targets = [self.target(x) for x in cases]
        self.assertEqual(len({t["input_tokens"] for t in targets}), 1)
        self.assertEqual(len({t["workload"] for t in targets}), len(cases))
        p = jc.contract(image, dict(self.f.policy, scope="offline"), self.f.profile, self.f.cfg)
        with self.assertRaisesRegex(ValueError, "visual"):
            jc.target_for(other["model"], p)

    def test_capability_is_not_the_action_or_the_history(self):
        a = speculation.enable(deepcopy(self.f.case))
        b = speculation.enable(deepcopy(self.f.case), max_steps=2)
        c = speculation.enable(deepcopy(self.f.case), workspace=8192)
        cfg = dict(self.f.cfg, mtp=1)
        targets = [self.target(x, cfg) for x in (self.f.case, a, b, c)]
        self.assertEqual(len({t["workload"] for t in targets}), 4)
        self.assertEqual(len({t["strategy"] for t in targets}), 1)
        self.assertNotEqual(self.target(a, self.f.cfg)["strategy"], targets[1]["strategy"])
        later = deepcopy(a)
        speculation.add(later, cfg)
        self.assertNotEqual(digest(a), digest(later))
        self.assertEqual(self.target(a, cfg), self.target(later, cfg))

    def test_partial_or_misplaced_auxiliary_fields_do_not_reduce_to_plain_payload(self):
        case = self.f.case
        offline = dict(self.f.policy, scope="offline")
        for field in ("vision_config_sha256", "speculation_sha256", "vision_config"):
            with self.assertRaises(ValueError):
                jc.contract(
                    dict(case, **{field: digest("pin")}), offline, self.f.profile, self.f.cfg
                )
        p = jc.contract(case, offline, self.f.profile, self.f.cfg)
        for changed in (
            dict(p, speculation={}),
            dict(p, vision_config={}),
            dict(p, vision_config_sha256=digest("tower")),
            dict(p, speculation_sha256=None),
        ):
            with self.assertRaises(ValueError):
                jc.target_for(case["model"], changed)

    def test_service_cannot_import_extensions_or_borrow_plain_history(self):
        self.f.insert()
        self.assertTrue(self.f.hints())
        cases = [self.visual(), speculation.enable(deepcopy(self.f.case))]
        for part in ("vision_config", "vision", "speculation"):
            case = deepcopy(self.f.case)
            if part == "vision_config":
                case["model"][part] = {}
            elif part == "vision":
                case["workloads"][0][part] = None
            else:
                case[part] = None
            cases.append(case)
        for case in cases:
            self.assertTrue(jc.uses_auxiliary(case))
            with self.assertRaisesRegex(ValueError, "offline"):
                jc.contract(case, self.f.policy, self.f.profile, self.f.cfg)
            self.assertEqual(
                transfer.priors(self.f.root, case, self.f.policy, self.f.profile, [self.f.cfg]), {}
            )
        row = transfer._history(self.f.root, None)[0]
        for key in ("vision_config_sha256", "speculation_sha256", "speculation", "vision"):
            changed = deepcopy(row)
            p = changed["record"]["protocol"]
            if key == "vision":
                p["workloads"][0][key] = self.visual()["workloads"][0]["vision"]
            else:
                p[key] = digest("unverified")
            with self.assertRaisesRegex(ValueError, "offline"):
                memory._samples(changed["record"])
            for category in ("paired", "negative"):
                changed["category"] = category
                groups = transfer._groups(
                    [changed], self.f.case, self.f.policy, self.f.profile, [self.f.cfg], None
                )
                group = groups[digest(self.f.cfg)]
                self.assertEqual((group["rows"], group["blocked_by"]), ([], []))

    def test_same_depth_active_mtp_preserves_valid_prior_and_failed_veto(self):
        self.f.cfg["mtp"] = 1
        self.f.insert()
        self.assertTrue(self.f.hints())
        self.f.insert(2, rejected=True)
        self.assertEqual(self.f.hints(), {})

    def test_active_mtp_depth_must_match_for_control_or_treatment(self):
        for arm in ("control", "treatment", "neither"):
            data = fixture.JointHoldout()
            data.setUp()
            self.addCleanup(data.doCleanups)
            if arm == "treatment":
                data.f.cfg["mtp"] = 1
            if arm == "control":
                data.f.case["baseline"]["mtp"] = 1
            data.add(1, "A", ms=40)
            data.f.case["model"]["structure"]["mtp_layers"] = 2
            target = data.add(2, "B", ms=40)
            forecast = data.report()["trials"][-1]
            case = data.cases[target]
            policy = dict(
                data.f.policy,
                references=[digest(["B", case["workloads"][0]])],
                case_sha256=digest(case),
                cost=0,
            )
            links = transfer.priors(
                data.f.root, case, policy, data.f.profile, [data.f.cfg], before="2026-11-02"
            )
            with self.subTest(arm=arm):
                self.assertIs(bool(links), arm == "neither")
                for strategy in ("nearest", "calibrated"):
                    self.assertIs(forecast["attempts"][strategy], arm == "neither")
