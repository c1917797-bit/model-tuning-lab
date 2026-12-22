"""S71 CPU checks over the synthetic, individually audited S69 arms."""
from copy import deepcopy
import json
import unittest

import focus71 as f
import test_read69 as fixtures


def make(candidate=True, **kwargs):
    view = fixtures.Reader().read(candidate, **kwargs)
    # This fixture is a small table of isolated writes, not a sampler run.
    # Supply explicit terminal markers for compare64's metadata-only checks.
    rows = view["rows"]
    rows["following"] = [dict.fromkeys(range(len(frame))) for frame in rows["layout"]]
    return view


def lose_versions(doc):
    for call in doc["calls"]:
        for v in call["versions"]:
            v[0] = v[3] = None


def target(doc):
    doc["calls"][0]["slots"][11]["score"][0] = fixtures.sha("changed score")


class Focus(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = make(False)
        cls.b = make()

    def compare(self, b, a=None):
        out = f.compare(a or self.a, b)
        self.assertNotRegex(json.dumps(out), "[0-9a-f]{64}")
        self.assertFalse(out["formal"] or out["numerical_gate_passed"] or
                         out["causal_attribution"] or out["timing_authorized"])
        return out

    def test_complete_and_unreadable(self):
        same = self.compare(self.b)
        self.assertTrue(same["exact"])
        self.assertEqual(len(same["by_step"]), 2)
        focus = same["by_step"][0]["focus"]
        self.assertEqual((focus["slot"], focus["target_row"], focus["draft_row"]), (11, 22, 23))
        self.assertTrue(focus["matches_22_23"])
        out = self.compare(make(edit=lose_versions))
        self.assertFalse(out["original_tap_exact"] or out["exact"])
        self.assertTrue(out["original_row_exact"])
        self.assertEqual(out["unreadable_versions"], [{}, {"query": 2, "mask": 2}])
        self.assertEqual(out["next_action"], "retain_unreadable_version_failure")

    def test_target_then_postwrite(self):
        b = make(edit=target, changes=[(0, 1, 4, "ssm", 22), (2, 1, 4, "conv", 46)])
        doc = self.compare(b)
        self.assertFalse(doc["exact"] or doc["original_tap_exact"] or doc["original_row_exact"])
        self.assertEqual(doc["next_action"], "check_target_fia_return_and_dependencies")
        self.assertEqual((doc["inspect_step"], doc["inspect_layer"]), (2, 3))
        step = doc["by_step"][0]
        self.assertEqual(step["first_focus_write"]["query_row"], 22)
        self.assertEqual(step["first_active_write"]["layer"], 4)
        l = step["layers"][0]
        self.assertEqual(l["changed_target_ranks"], [3])
        self.assertEqual(l["changed_draft_ranks"], [])
        self.assertEqual(l["next_layer_changed_ranks"], [0, 2])
        self.assertEqual(l["ranks"][2]["next_gdn"]["focus_fields"], ["conv_target"])
        self.assertTrue(l["all_ranks_visible_inputs_equal"])

    def test_draft_other_slots_and_table(self):
        def changed(doc):
            x = doc["calls"][0]["slots"]
            x[11]["score"][1] = fixtures.sha("draft")
            x[12]["score"][0] = fixtures.sha("other")
        out = self.compare(make(edit=changed))
        self.assertEqual(out["next_action"], "check_rejected_draft_separately_and_trace_target_consumer")
        rank = out["by_step"][0]["layers"][0]["ranks"][3]
        self.assertEqual(rank["focus_score_changed"], dict(target=False, draft=True, other_rows=[24]))
        def page(doc):
            target(doc)
            doc["calls"][0]["slots"][0]["table"] = fixtures.sha("physical")
        out = self.compare(make(edit=page))
        self.assertEqual(out["next_action"], "check_physical_table_and_page_layout")
        self.assertFalse(out["by_step"][0]["layers"][0]["all_ranks_visible_inputs_equal"])

    def test_other_rank_and_slot_veto_same_inputs(self):
        def op(doc):
            target(doc)
            doc["calls"][0]["mask"] = fixtures.sha("mask changed")
            doc["calls"][0]["slots"][12]["value"]["history"] = fixtures.sha("different")
            doc["calls"][0]["slots"][3]["query"][1] = fixtures.sha("other")
        out = self.compare(make(edit=op))
        self.assertEqual(out["next_action"], "check_logical_input_producers")
        rank = out["by_step"][0]["layers"][0]["ranks"][3]
        self.assertEqual(rank["global_changes"], ["mask"])
        self.assertEqual(rank["input_slot_changes"], {"query_draft": [3], "value_history": [12]})
        out = self.compare(make(edit=target, changes=[(1, 1, 3, "v", 24)]))
        self.assertEqual(out["next_action"], "check_logical_input_producers")
        layer = out["by_step"][0]["layers"][0]
        self.assertTrue(layer["ranks"][3]["all_13_visible_inputs_equal"])
        self.assertFalse(layer["all_ranks_visible_inputs_equal"])
        self.assertEqual(layer["ranks"][1]["same_layer_kv"]["other_slots"], [12])
        self.assertIsNone(out["by_step"][0]["first_focus_write"])

    def test_output_same_L12_change_and_upstream(self):
        out = self.compare(make(changes=[(3, 1, 12, "conv", 44), (1, 1, 12, "ssm", 1)]))
        self.assertEqual(out["next_action"], "check_attention_gate_o_reductions_and_gdn_entry")
        self.assertEqual(out["inspect_layer"], 11)
        step = out["by_step"][0]
        self.assertEqual(step["first_active_write"]["role"], "draft")
        self.assertEqual(step["first_focus_write"]["role"], "history")
        self.assertIsNone(step["first_focus_write"]["query_row"])
        self.assertEqual(step["layers"][1]["ranks"][3]["next_gdn"]["focus_fields"],
                         ["conv_history_2"])
        out = self.compare(make(edit=target, changes=[(0, 1, 2, "ssm", 1)]))
        self.assertEqual(out["next_action"], "trace_earlier_active_write")
        self.assertEqual(out["inspect_layer"], 2)

    def test_prefix_and_focus_identity(self):
        b = deepcopy(self.b)
        b["rows"]["outputs"][1]["event"] = 1
        doc = self.compare(b)
        self.assertEqual(doc["paired_steps"], 1)
        self.assertFalse(doc["full_pair_coverage"] or doc["exact"])
        b["rows"]["drafts"][1]["draft"] = 1
        doc = self.compare(b)
        self.assertEqual(doc["by_step"], [])
        self.assertEqual(doc["next_action"], "no_comparable_forward")
        a, b = deepcopy(self.a), deepcopy(self.b)
        for side in (a, b):
            names = side["rows"]["names"]
            x, y = fixtures.PROMPTS[20], fixtures.PROMPTS[0]
            names[x], names[y] = names[y], names[x]
        item = self.compare(b, a)["by_step"][0]["focus"]
        self.assertFalse(item["matches_22_23"])
        self.assertEqual((item["target_row"], item["draft_row"]), (0, 1))

    def test_damaged_receipts(self):
        bad = deepcopy(self.b)
        bad["batches"][3][1][0]["slots"].pop()
        with self.assertRaises(ValueError):
            f.compare(self.a, bad)
        bad = make(edit=lose_versions)
        bad["summary"]["all_versions_readable"] = True
        with self.assertRaisesRegex(ValueError, "tap receipt"):
            f.compare(self.a, bad)


if __name__ == "__main__":
    unittest.main()
