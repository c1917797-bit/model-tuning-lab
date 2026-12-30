"""Fixture release identities, original fixed groups and two independent review boundaries."""

from copy import deepcopy
from hashlib import sha256
import json
import sys
import unittest
from unittest.mock import patch

import switch_ascend_aux_review_cases as aux
import switch_ascend_review_cases as inventory

with patch.object(sys, "path", [inventory.SCRIPTS, *sys.path]):
    import switch_ascend_control_bundle as bundle
    from switch_trial import digest

control = bundle.control
pick = control.pick


def _cohort(root, paths, *, case):
    # Test-only slots. Never presented to the device or counted as model evidence.
    screen = bundle.onboard.screen
    texts, slots, pins = [], [], {}
    for w in case["workloads"]:
        group, prompts = [], []
        for i in range(w["batch"]):
            text = f"synthetic-{w['batch']}-{i}"
            key = sha256(text.encode()).hexdigest()
            pins[key] = digest(["ids", text])
            group.append(
                dict(id=screen.ID_PREFIX + key, prompt_sha256=key, input_ids_sha256=pins[key])
            )
            prompts.append(text)
        slots.append(group)
        texts.append(prompts)
    return dict(
        schema="switch-ascend-cohort/v1",
        case=case,
        case_sha256=digest(case),
        slots=slots,
        prompts=texts,
        input_pins=pins,
        source_sha256=digest("unit"),
        source_rows=len(pins),
        screen_source=dict(
            schema="switch-ascend-screen-source/v1",
            purpose="screening_only",
            pins=dict(screen.PINS, query_rewrite=screen.fixed.SHA256),
            retained=len(pins),
            formatter_sha256=screen.benchmark.HYPIC,
        ),
    )


def _encode(root, profile, ref, side, cohort, slots, settings, caps):
    for group, work in zip(slots, profile["workloads"]):
        for slot in group:
            slot["input_tokens"] = work["input_tokens"]


class Bundle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        class Images(inventory.Review):
            _class_cleanups = []

        cls.addClassCleanup(Images.doClassCleanups)
        Images.setUpClass()
        cls.options = Images.base

    def setUp(self):
        test = aux.AuxiliaryReview()
        test.setUp()
        self.addCleanup(test.doCleanups)
        pair = self.pair = test.pair
        pair.policy["framework"] = self.options["case"]["model"]["framework"]
        test.image.clear()
        test.image.update(deepcopy(self.options["image"]))
        test.export["image_sha256"] = digest(test.image)
        for role, side in control.prep.SIDES.items():
            tokens = pair.tokens[role]
            tokens.update(
                weights_verified=False,
                service_evidence=False,
                tokenizer_json_sha256=pair.infos[pair.roots[side]]["tokenizer_files"][
                    "tokenizer.json"
                ],
            )
            for row in tokens["requests"].values():
                row["input_tokens"] = max(20, row["input_tokens"])
        draft = self.draft = test.make()
        self.inputs = dict(
            **pair.roots,
            rootfs=test.root,
            draft=draft,
            expected_draft_sha256=digest(draft),
            paths={},
        )
        self.hardware = self.options["hardware_sha256"]
        self.raw = json.dumps(test.approved()).encode()
        self.approved = dict(review=self.raw, expected_review_sha256=sha256(self.raw).hexdigest())
        pair.start(bundle.onboard.screen, "build", side_effect=_cohort)
        pair.start(control.calibration.screen_check, "encode", side_effect=_encode)
        pair.start(
            control.calibration.refs.templates, "inspect_model", return_value=dict(stop_ids=[1])
        )

        def encoded(roots, report):
            t = pair.tokens
            if roots["source"] == pair.roots["target"]:
                t = dict(new=t["old"], old=t["new"])
            return dict(status="encoded"), t

        pair.start(control.pair, "_encode", side_effect=encoded)

    def test_select_prepare_and_rebuild_launch_contracts(self):
        output = bundle.prepare(**self.inputs, hardware_sha256=self.hardware, **self.approved)
        self.assertEqual(self.pair.inventory.call_count, 4)
        self.assertFalse(
            output["reviewed"] or output["timing_measured"] or output["old_best_verified"]
        )
        plan = output["plan"]
        self.assertTrue(plan["preflight"]["engine_inputs_checked"])
        self.assertEqual(output["action"], "review_calibrations")
        self.assertEqual(set(output["contracts"]), set(control.pricing.ARMS))
        self.assertEqual(output["choices"]["source"], self.draft["source_control"])
        self.assertEqual(output["choices"]["target"], self.draft["target_control"])
        chosen = output["choices"]["source"]["selected"]
        self.assertEqual(chosen, plan["preflight"]["profiles"]["configs"][control.TREATMENT])
        for name, contract in output["contracts"].items():
            self.assertEqual(contract["checkpoint"], self.draft["case"]["checkpoints"]["source"])
            self.assertEqual(list(map(len, contract["slots"])), [1, 5, 8, 16])
            fresh = control.calibration.prepare(
                self.pair.roots["source"],
                output["cohort"],
                name=name,
                old=self.draft["case"],
                config=chosen if name == control.TREATMENT else None,
                image=output["image"],
                archive_sha256=output["archive_sha256"],
                expected_cohort_sha256=output["cohort_sha256"],
                hardware_sha256=self.hardware,
            )
            self.assertEqual(digest(fresh), output["contract_sha256"][name])
        self.assertEqual(self.pair.inventory.call_count, 6)
        self.pair.engine.assert_not_called()

    def test_missing_approval_or_hardware_has_no_contracts(self):
        for kwargs, reason in [
            ({"hardware_sha256": self.hardware}, "independent_layout_references"),
            (self.approved, "hardware_identity"),
        ]:
            result = bundle.prepare(**self.inputs, **kwargs)
            self.assertEqual(result["action"], "review_inputs")
            self.assertIn(reason, result["pending"])
            self.assertNotIn("contracts", result)
            self.assertNotIn("plan", result)
        self.assertEqual(self.pair.inventory.call_count, 2)
        self.pair.engine.assert_not_called()

    def test_changed_release_contract_and_screen_fail_before_calibrations(self):
        prior = deepcopy(self.draft)
        self.draft["capacity"]["old"]["estimates"][0]["headroom_gib"] += 1
        with self.assertRaisesRegex(ValueError, "original draft"):
            bundle.prepare(**self.inputs)
        with self.assertRaisesRegex(ValueError, "capacity screen"):
            bundle.prepare(**dict(self.inputs, expected_draft_sha256=digest(self.draft)))
        self.draft.update(prior)
        self.draft["auxiliary_reference"]["packet"]["export"]["image_sha256"] = digest("impostor")
        with self.assertRaisesRegex(ValueError, "reference bundle"):
            bundle.prepare(**dict(self.inputs, expected_draft_sha256=digest(self.draft)))
        self.pair.engine.assert_not_called()

    def test_group_order_tail_and_engine_aliases(self):
        profile = deepcopy(self.draft["old"])
        profile["baseline"]["max_num_batched_tokens"] = 32768
        profile["space"]["max_num_batched_tokens"].append(32768)
        space = deepcopy(self.draft["capacity"]["old"])
        tokens = deepcopy(self.pair.tokens["old"])
        for row in tokens["requests"].values():
            row["input_tokens"] = 1025
        space["fixed_batches"]["tokens_sha256"] = digest(tokens)
        base = profile["baseline"]
        configs = [
            dict(base, batch=16),
            dict(base, tp=2, dp=2),
            dict(base, prefill_chunk=512),
            dict(base, prefill_chunk=2048),
            dict(base, prefill_chunk=2048, batch=16),
        ]
        space.update(candidates=configs, estimates=[space["baseline_estimate"]] * len(configs))
        result = pick.propose(profile, space, tokens)
        self.assertEqual(
            result["native_rounds"], dict(batches=[640, 128, 80, 40], coverage=[74, 16, 10, 6])
        )
        self.assertEqual(result["selected"]["prefill_chunk"], 2048)
        self.assertEqual(result["candidates"][0]["rounds"]["coverage"], [37, 8, 5, 3])
        self.assertEqual(
            {r for entry in result["deferred"] for r in entry["reasons"]},
            {"same_engine", "duplicate_engine", "dp_frontends_required"},
        )
        space["candidates"].reverse()
        self.assertEqual(pick.propose(profile, space, tokens)["selected"], result["selected"])
        space["candidates"] = [dict(base, tp=2, dp=2)]
        space["estimates"] = space["estimates"][:1]
        self.assertIsNone(pick.propose(profile, space, tokens)["selected"])
        with self.assertRaisesRegex(ValueError, "workload"):
            pick.propose(profile, space, self.pair.tokens["new"])
