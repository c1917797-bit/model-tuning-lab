"""Only offline source fixtures. The version and signature checks never launch an engine."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import switch_ascend_review_cases as inventory

review = inventory.review
STACK = "vllm=0.30.0|vllm_ascend=0.30.0|cann=9.2.1"
PREVIOUS = "vllm=0.23.0|vllm_ascend=0.23.0|cann=9.1.0"


def profile(stack):
    return {"model": {"framework": stack}}


class Framework(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        root = Path(temp.name)
        cls.images = {}
        for release in ("0.23.0", "0.30.0"):
            inventory._fixture(root / release, release)
            cls.images[release] = inventory.inv.inspect_image(root / release)
        registry = root / "test-registry.json"
        registry.write_text(json.dumps(cls.images))
        override = patch.object(review.launch, "REGISTRY", registry)
        override.start()
        cls.addClassCleanup(override.stop)

    def test_registered_stack_and_explicit_local_build_both_match(self):
        for version, stack in (("0.23.0", PREVIOUS), ("0.30.0", STACK)):
            image = self.images[version]
            full = stack.replace("|vllm_ascend", "+empty|vllm_ascend")
            review.require_framework(image, profile(stack), profile(full))
            self.assertIn("intermediate_tensors", image["signatures"]["runner.execute_model"])
            self.assertEqual(len(image["signatures"]), 18)

    def test_registered_image_alone_cannot_validate_either_model(self):
        image = self.images["0.30.0"]
        wrong = [
            PREVIOUS,
            STACK.replace("9.2.1", "9.1.0"),
            STACK.replace("vllm=0.30.0", "vllm=0.30.0+fork"),
            STACK.replace("ascend=0.30.0", "ascend=0.23.0"),
            STACK + "|cann=9.1.0",
            "isolated-test",
            "",
            None,
        ]
        for value in wrong:
            for pair in ((STACK, value), (value, STACK)):
                with self.subTest(pair=pair), self.assertRaisesRegex(ValueError, "framework"):
                    review.require_framework(image, *map(profile, pair))
        with self.assertRaisesRegex(ValueError, "framework"):
            review.require_framework(self.images["0.23.0"], profile(STACK), profile(STACK))
        with self.assertRaisesRegex(ValueError, "framework"):
            review.require_framework(image)
        with self.assertRaisesRegex(ValueError, "framework"):
            review.require_framework(image, {"model": {}})

    def test_prepared_inventory_has_same_required_apis_as_the_source_scan(self):
        for change in (
            lambda s: s.pop("engine.step"),
            lambda s: s.update(wrong="malformed"),
            lambda s: s["runner.execute_model"].remove("scheduler_output"),
            lambda s: s["client.shutdown"].append("timeout"),
            lambda s: s["groups.get_world_group"].append(1),
            lambda s: s.update({"engine.add_request": "request_id prompt params"}),
        ):
            image = deepcopy(self.images["0.30.0"])
            change(image["signatures"])
            with self.assertRaisesRegex(ValueError, "signature"):
                review.require_framework(image, profile(STACK))
            with self.assertRaisesRegex(ValueError, "signature"):
                review._image(image, inventory.digest("unused"))

    def test_source_pins_are_required_even_with_matching_stack_and_signatures(self):
        for change in (
            lambda x: x["sources"].update(args=inventory.digest("other arguments")),
            lambda x: x["worker_pins"].update(worker=inventory.digest("foreign worker")),
            lambda x: x["versions"].update(torch_npu="other build"),
        ):
            image = deepcopy(self.images["0.30.0"])
            change(image)
            with self.assertRaisesRegex(ValueError, "registered image"):
                review.require_framework(image, profile(STACK))


class DispatchFramework(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        class FixtureReview(inventory.Review):
            _class_cleanups = []

        cls.addClassCleanup(FixtureReview.doClassCleanups)
        FixtureReview.setUpClass()
        cls.base = FixtureReview.base
        cls.root = FixtureReview.root

    def test_both_model_profiles_checked_before_pricing(self):
        for side in ("case", "old"):
            data = deepcopy(self.base)
            data[side]["model"]["framework"] = PREVIOUS
            with self.subTest(side=side), self.assertRaisesRegex(ValueError, "framework"):
                review.draft(**data)
        data = deepcopy(self.base)
        data["image"]["signatures"] = {"wrong": "malformed"}
        with self.assertRaisesRegex(ValueError, "signature"):
            review.draft(**data)

    def test_previous_checkpoint_cannot_revalidate_using_another_stack(self):
        import switch_ascend_incumbent_cases as baseline

        args = {
            k: deepcopy(self.base[k])
            for k in ("case", "old", "image", "archive_sha256", "hardware_sha256")
        }
        args["old"]["model"]["framework"] = PREVIOUS
        path = self.root / "stale-incumbent.json"
        pin = baseline.example(path, self.root, args)
        with (
            patch.object(baseline.inc, "_replay") as replay,
            self.assertRaisesRegex(ValueError, "framework"),
        ):
            baseline.inc.select(path, expected_sha256=pin, **args)
        replay.assert_not_called()
