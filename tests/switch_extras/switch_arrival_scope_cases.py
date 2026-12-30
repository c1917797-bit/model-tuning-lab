"""One physical schedule per paired observation. Synthetic clocks, no device access."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from switch_arrival_path_cases import audit, batch
import switch_arrival_replica_fixtures as replicas
from switch_arrival_site_fixtures import build


def _seal(job, j, arm):
    receipt = job["screen"]
    item = batch(job, j, arm, "screen")
    item["arrival_steps"]["trace_sha256"] = audit.steps.seal(item)
    item["arrival_order_sha256"] = audit.tail.order_pin(
        item,
        receipt["request_sha256"],
        receipt["cells"][0]["workload_sha256"],
        j,
        receipt["protocol"],
    )


class PairedPlacement(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        helper = unittest.TestCase()
        cls.addClassCleanup(helper.doCleanups)
        cls.job, cls.model, cls.catalog = build(helper, cls.root)

    def test_same_requests_different_prefill_chunks_are_not_a_reproduction(self):
        for j, arm in ((0, "control"), (2, "treatment")):
            job = deepcopy(self.job)
            item = batch(job, j, arm, "screen")
            for rank in item["arrival_steps"]["ranks"]:
                step = rank["steps"][7]
                first = deepcopy(step)
                first["slots"][0][1] = step["slots"][0][1] = 512
                first["end_ns"] -= 100000
                step["start_ns"] += 100000
                rank["steps"].insert(7, first)
            _seal(job, j, arm)
            # Both traces are independently valid, even with a fresh seal.
            audit.steps.verify(job["case"], item["activation"], item)
            with self.assertRaisesRegex(ValueError, "profiled arrival schedule"):
                audit.replay(job, self.root, model_source=self.model)

    def test_swap_tp_lane_on_both_valid_receipts_is_not_one_shared_schedule(self):
        job = deepcopy(self.job)
        item = batch(job, 1, "control", "screen")
        r = item["arrival_steps"]["ranks"]
        r[0]["lane"], r[1]["lane"] = r[1]["lane"], r[0]["lane"]
        _seal(job, 1, "control")
        audit.steps.verify(job["case"], item["activation"], item)
        with self.assertRaisesRegex(ValueError, "profiled arrival schedule"):
            audit.replay(job, self.root, model_source=self.model)

    def test_reuse_costs_are_bound_to_actual_observed_shape_and_dtype(self):
        for field in ("shape", "dtype"):
            catalog = deepcopy(self.catalog)
            catalog["options"]["fuse"]["cost"] = 9
            if field == "shape":
                catalog["inputs"]["x"][0] = 8
            else:
                catalog["dtype"] = "float16"
            with self.assertRaisesRegex(ValueError, "graph region differs"):
                audit.replay(
                    self.job,
                    self.root,
                    model_source=self.model,
                    catalog=catalog,
                    operator_out=self.root / "invalid",
                )
            self.assertFalse((self.root / "invalid").exists())

    def test_dp_checks_all_ranks_only_on_the_owning_replica_each_round(self):
        for mode, owners in (("split", [1, 1, 1]), ("rotate", [1, 0, 1])):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                job, model, _ = replicas.build(self, root, mode=mode)
                report = audit.replay(job, root, model_source=model)
                decision = report["site_review"]
                self.assertTrue(decision["generation_screen_pass"])
                for arm in decision["arms"].values():
                    self.assertTrue(arm["coverage"]["complete"])
                    self.assertEqual(arm["coverage"]["calls"], 60)
                    (row,) = arm["sites"]
                    self.assertEqual(row["calls_per_round"], [4, 4, 4])
                    self.assertEqual(row["removable_lower_ns"], 3 * 1_679_600)
                    self.assertEqual(arm["path_replicas"], owners)
                    self.assertEqual(arm["participating_ranks"], [2, 2, 2])
                    self.assertEqual(arm["other_calls"], 48)

    def test_equal_slot_data_cannot_hide_a_different_replica(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            job, model, _ = replicas.build(self, root)
            item = batch(job, 2, "treatment", "screen")
            for rank in item["arrival_steps"]["ranks"]:
                rank["replica"] = 1 - rank["replica"]
            _seal(job, 2, "treatment")
            audit.steps.verify(job["case"], item["activation"], item)
            with self.assertRaisesRegex(ValueError, "profiled arrival schedule"):
                audit.replay(job, root, model_source=model)
