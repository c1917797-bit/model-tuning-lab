"""Synthetic S72 mapping tests. No server, deployment or device."""
from copy import deepcopy
import json
from types import SimpleNamespace
import unittest

import maps72 as m
import test_read69 as fx


def arm(label, edit=None):
    taps = fx.Reader().read(candidate=label == "B", edit=edit)
    rows = taps["rows"]
    rows["owner"] = label
    head = dict(owner=label, candidate=rows["candidate"], ranks=4, source=rows["source"])
    report = dict(owner=label, cache=head, row_checks=rows["summary"], tap69=taps["summary"])
    view = SimpleNamespace(arm=dict(layout=rows["layout"], summary=dict(owner=label)))
    return view, dict(ranks=rows["ranks"], summary=head), report, rows, taps


class Maps(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a, cls.b, cls.r = [arm(x) for x in "ABR"]

    def compare(self, b=None, r=None):
        out = m.compare(self.a, b or self.b, r or self.r)
        self.assertNotRegex(json.dumps(out), r"[a-f0-9]{64}")
        self.assertFalse(any(out[k] for k in ("formal", "numerical_gate_passed",
                                             "causal_attribution", "timing_authorized")))
        return out

    def test_equal_with_limited_coverage(self):
        doc = self.compare()
        for key in ("A_B", "A_R", "R_B"):
            pair = doc[key]
            self.assertEqual(pair["prefix_steps"], 4)
            self.assertEqual(pair["coverage"]["active_steps"], 3)
            self.assertEqual(pair["coverage"]["tap_steps"], [2, 4])
            self.assertEqual(pair["coverage"]["prefix_without_row_maps"], 1)
            self.assertFalse(pair["coverage"]["full_address_coverage"])
            self.assertIsNone(pair["first"])
            for name, count in (("kv_slots", 4800), ("gdn_ids", 14400), ("gdn_prior", 7488),
                                ("effective_table", 208), ("table_shape", 16), ("table_dtype", 16)):
                item = pair["fields"][name]
                self.assertEqual(item["checked"], count)
                self.assertEqual(item["different"], 0)
                self.assertTrue(item["equal_on_observed"])

    def test_group_lookup_and_independent_native_pair(self):
        r = deepcopy(self.r)
        rec = r[3]["records"][2][1]
        # Use a distinct metadata group for layer 12, retaining all other groups.
        rec.groups.append(deepcopy(rec.groups[0]))
        ids = list(rec.indices)
        ids[12] = len(rec.groups)-1
        rec.groups[-1][11][0][0] = 999998
        rec.groups[1][24] = 999999
        r[3]["records"][2][1] = rec._replace(indices=tuple(ids))
        out = self.compare(r=r)
        self.assertIsNone(out["A_B"]["first"])
        for name in ("R_B", "A_R"):
            fields = out[name]["fields"]
            self.assertEqual(fields["kv_slots"]["different"], 16)
            self.assertEqual(fields["gdn_ids"]["different"], 1)
            self.assertEqual(fields["gdn_prior"]["different"], 0)
            self.assertEqual(fields["gdn_ids"]["first"], dict(step=2, layer=12, rank=2, offset=22))
            self.assertEqual(fields["effective_table"]["different"], 0)
            self.assertNotIn("999998", json.dumps(out))
            self.assertNotIn("999999", json.dumps(out))

    def test_effective_tables_vs_physical_destinations(self):
        def changed(doc):
            doc["calls"][1]["slots"][11]["table"] = fx.sha("alternate physical pages")
            doc["calls"][1]["table_shape"][1] += 1
        out = self.compare(b=arm("B", changed))
        self.assertIsNone(out["A_R"]["first"])
        for name in ("A_B", "R_B"):
            fields = out[name]["fields"]
            self.assertEqual(fields["effective_table"]["first"],
                             dict(step=2, layer=11, rank=3, offset=11))
            self.assertEqual(fields["table_shape"]["different"], 1)
            self.assertEqual(fields["table_dtype"]["different"], 0)
            self.assertEqual(fields["kv_slots"]["different"], 0)

    def test_draft_excluded_emission_included(self):
        b = deepcopy(self.b)
        b[3]["records"][0][1].groups[1][0] = 654321
        b[3]["outputs"][1]["x"] = 1
        pair = self.compare(b=b)["A_B"]
        self.assertEqual(pair["prefix_steps"], 2)
        self.assertEqual(pair["fields"]["kv_slots"]["different"], 16)
        self.assertEqual(pair["coverage"]["tap_steps"], [2])
        b[3]["drafts"][1]["x"] = 1
        doc = self.compare(b=b)
        self.assertEqual(doc["A_R"]["prefix_steps"], 4)
        pair = doc["A_B"]
        self.assertEqual(pair["prefix_steps"], 1)
        self.assertEqual(pair["stop"], {"field": "drafts", "step": 2})
        self.assertEqual(pair["coverage"]["tap_steps"], [])
        self.assertEqual(pair["coverage"]["unpaired_active"], [3, 3])
        self.assertIsNone(pair["first"])
        for item in pair["fields"].values():
            self.assertEqual(item["checked"], 0)
            self.assertIsNone(item["equal_on_observed"])

    def test_prior_is_part_of_prefix(self):
        r = deepcopy(self.r)
        row = r[3]
        pt = row["ranks"][0][1]
        depth = (2,) + pt.depths[1:]
        row["ranks"][0][1] = pt._replace(depths=depth)
        row["geometry"][0][1] = ("NONE", depth, 128, m.tap.WIDTHS)
        row["records"][0][1].groups[0][0][1] = 2
        doc = self.compare(r=r)
        for key in ("A_R", "R_B"):
            self.assertEqual(doc[key]["stop"], dict(step=2, field="metadata"))
            self.assertIsNone(doc[key]["fields"]["gdn_prior"]["equal_on_observed"])

    def test_partial_or_mixed_roles_rejected(self):
        with self.assertRaises(ValueError):
            self.compare(r=self.b)
        with self.assertRaises(ValueError):
            self.compare(r=self.a)
        bad = deepcopy(self.b)
        bad[3]["records"][0][1].groups[0][0][1] = 2
        with self.assertRaisesRegex(ValueError, "SSM"):
            self.compare(b=bad)
        bad = deepcopy(self.b)
        bad[4]["batches"][0][1][0]["slots"].pop()
        with self.assertRaisesRegex(ValueError, "coverage"):
            self.compare(b=bad)
        bad = deepcopy(self.b)
        del bad[3]["records"][1][2]
        with self.assertRaisesRegex(ValueError, "coverage"):
            self.compare(b=bad)


if __name__ == "__main__":
    unittest.main()
