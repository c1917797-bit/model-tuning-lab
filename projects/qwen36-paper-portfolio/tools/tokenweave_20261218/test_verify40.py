import unittest

import local40
import verify40


class LayerReplay(unittest.TestCase):
    def row(self):
        return dict(rows=65536,postgate_and_local_anchor_pairs=12,matched=8,
                    final_conv_equal=True, final_fla_equal=True,
                    delta={k:dict(first=None,rows=0) for k in local40.FIELDS})

    def test_hashes_and_valid_sources(self):
        versions = verify40.render()
        self.assertEqual(len(versions), 3)
        for src,script in versions:
            compile(src,"local40.py","exec")
            self.assertIn('ASCEND_RT_VISIBLE_DEVICES',script)

    def test_agreement_is_not_native_equivalence(self):
        row=self.row()
        x=verify40.evaluate(row)
        self.assertTrue(x["local_invariant"])
        self.assertFalse(x["selected_anchors_passed"] or x["admission"])
        row.update(matched=12)
        row["delta"]["ba"].update(rows=1,first=110)
        y=verify40.evaluate(row)
        self.assertTrue(y["selected_anchors_passed"])
        self.assertFalse(y["local_invariant"] or y["admission"])

    def test_end_state_and_coverage(self):
        row=self.row()
        row.update(final_fla_equal=False)
        self.assertFalse(verify40.evaluate(row)["local_invariant"])
        row["delta"]["ba"].update(rows=1)
        with self.assertRaisesRegex(ValueError,"index"):
            verify40.evaluate(row)
        del row["delta"]["x"]
        with self.assertRaisesRegex(ValueError,"incomplete"):
            verify40.evaluate(row)


if __name__ == "__main__":
    unittest.main()
