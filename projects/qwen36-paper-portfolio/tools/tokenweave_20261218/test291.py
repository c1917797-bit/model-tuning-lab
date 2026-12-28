from unittest.mock import patch
import unittest

import state291 as st


class SameOrder(unittest.TestCase):
    def setUp(self):
        meta = dict(pool=924, matches_s252=True, geometry=True, widths=True)
        self.pair = [(meta, {}, {}), (meta.copy(), {}, {})]
        self.stream = dict(comparison={"matched":32}, all_ids_equal=True, same_frames=True,
                           same_packet_widths=True)

    def evaluate(self, exact=True):
        with patch.object(st.obs, "compare", return_value={"exact":exact}), \
             patch.object(st.n, "outcome", return_value=self.stream):
            result = st.compare(self.pair)
        self.assertFalse(any(result[x] for x in ("accepted", "formal", "lossless")))
        return result["observed_exact"]

    def test_exact_is_diagnostic(self):
        self.assertTrue(self.evaluate())
        self.assertFalse(self.evaluate(False))

    def test_role_specific_requirements(self):
        for i in [0,1]:
            for key, bad in dict(pool=892, matches_s252=False, geometry=False, widths=False).items():
                with self.subTest(role=i, change=key), patch.dict(self.pair[i][0], {key:bad}):
                    self.assertFalse(self.evaluate())

    def test_stream_and_state_must_both_pass(self):
        for k in ("all_ids_equal","same_frames","same_packet_widths"):
            with patch.dict(self.stream, {k:False}):
                self.assertFalse(self.evaluate())


if __name__ == "__main__":
    unittest.main()
