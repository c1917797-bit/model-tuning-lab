"""Re-sealed synthetic arrival profiles whose runtime gate associations are wrong."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from switch_arrival_path_cases import audit, batch, bind
from switch_arrival_site_fixtures import build


def _call(doc, launch):
    return next(row for row in doc["site_calls"] if row["launch_id"] == launch)


class ArrivalSiteAdversaries(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        test = unittest.TestCase()
        cls.addClassCleanup(test.doCleanups)
        cls.original, cls.source, _ = build(test, cls.root)

    def setUp(self):
        self.job = deepcopy(self.original)
        self.doc = batch(self.job)["arrival_path"]

    def reject(self, reason, j=1, arm="treatment", *, check_graph=False):
        # A stale order pin or invalid raw device clock must not be the
        # reason we reject an otherwise well-formed association.
        bind(self.job, j, arm)
        if check_graph:
            b = batch(self.job, j, arm)
            doc = b["arrival_path"]
            aligned = audit.devices.align(b, doc["files"], doc["clocks"], self.root, synthetic=True)
            audit.graph.analyze(b, aligned)
        with self.assertRaisesRegex(ValueError, reason):
            audit.replay(self.job, self.root, model_source=self.source)

    def test_schedule_can_cover_a_slot_without_binding_it_to_the_recorded_launch(self):
        # The task serves both slots. The graph sees both launch paths and
        # Sites sees just one direct launch parent, but h0_0 only owns slot 0.
        h = next(row for row in self.doc["host"] if row["id"] == "h0_0")
        self.assertEqual(h["slots"], [0, 1])
        h["slots"] = [0]
        self.doc["host"].extend(
            [
                dict(
                    id="hOther",
                    kind="launch",
                    thread=4,
                    slots=[1],
                    start_ns=240000,
                    end_ns=241000,
                    deps=[],
                ),
                dict(
                    id="hSchedule",
                    kind="schedule",
                    thread=4,
                    slots=[1],
                    start_ns=241000,
                    end_ns=242000,
                    deps=["hOther"],
                ),
            ]
        )
        self.doc["device_deps"]["d0_0"].append("hSchedule")
        self.reject("launch|slot", check_graph=True)

    def test_one_call_cannot_cross_tp_lanes_with_equal_clocks(self):
        # Swap Mul tasks *and* their declared parents so every ID remains
        # unique, explicitly dependent on its own SiLU and time-compatible.
        a = _call(self.doc, "h0_8")["device_ids"]
        b = _call(self.doc, "h1_8")["device_ids"]
        a[1], b[1] = b[1], a[1]
        deps = self.doc["device_deps"]
        deps[a[1]], deps[b[1]] = deps[b[1]], deps[a[1]]
        self.reject("crosses workers or steps", check_graph=True)

    def test_adjacent_tasks_without_the_data_edge_are_not_a_split_gate(self):
        left, right = _call(self.doc, "h0_8")["device_ids"]
        self.doc["device_deps"][right].remove(left)
        # Both tasks still belong to the first-token and completion paths.
        for field in ("first", "finishes"):
            self.doc[field][4].append(left)
        self.reject("data dependency", check_graph=True)

    def test_missing_one_decode_call_on_a_nonwitness_request(self):
        doc = batch(self.job, 3, "control")["arrival_path"]
        doc["site_calls"].remove(_call(doc, "h3_6"))
        self.reject("unmapped target", 3, "control")

    def test_missing_whole_warmup_call_log(self):
        del batch(self.job, 0)["arrival_path"]["site_calls"]
        self.reject("arrival profile or provenance", 0)

    def test_first_warmup_points_at_a_real_but_different_source_line(self):
        # Give every call the same line so a cross-call equality check
        # alone cannot discover the incorrect AST location.
        for j in range(self.job["policy"]["repeats"] + 1):
            for arm in ("control", "treatment"):
                for call in batch(self.job, j, arm)["arrival_path"]["site_calls"]:
                    call["line"] = 15
                bind(self.job, j, arm)
        self.reject("ambiguous silu_mul site", 0, "control")

    def test_second_chunk_claims_an_unobserved_shape(self):
        _call(self.doc, "h2_8")["shape"] = [8, 64]
        self.reject("signature mismatch")

    def test_observation_at_launch_end_is_not_inside_it(self):
        launch = next(row for row in self.doc["host"] if row["id"] == "h3_7")
        _call(self.doc, launch["id"])["observed_ns"] = launch["end_ns"]
        self.reject("source, clock or launch")

    def test_repeated_task_reference_in_a_later_call(self):
        _call(self.doc, "h0_8")["device_ids"][0] = _call(self.doc, "h0_7")["device_ids"][0]
        self.reject("reused runtime device task")


if __name__ == "__main__":
    unittest.main()
