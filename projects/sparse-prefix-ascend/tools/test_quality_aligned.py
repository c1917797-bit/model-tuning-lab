"""Synthetic, CPU-only checks of native-boundary QuALITY replay."""
import unittest

from quality_aligned import simulate


def prompt(key, length=32768, suffix=99):
    return ((key,) * 16384 + (suffix,) * (length - 16384), 16384)


class NativeBoundaries(unittest.TestCase):
    def test_default_does_not_cut_a_native_prefill(self):
        run = simulate([prompt(1), prompt(1)], 0)
        self.assertEqual(run["width"], 40960)
        self.assertEqual(run["native_reasons"], {"width_above_max": 2})
        self.assertEqual(run["reused"], 0)

    def test_exact_width_and_shorter_by_one(self):
        run = simulate([prompt(1), prompt(1, 32767), prompt(1, suffix=11)], 16384)
        self.assertEqual(run["modes"], {"native": 1, "cold": 1, "hot": 1})
        self.assertEqual(run["native_reasons"], {"shorter_than_two_chunks": 1})
        self.assertEqual(run["reused"], 16384)

    def test_repeated_touch_preserves_the_most_recent_slot(self):
        cases = [prompt(key, 16384) for key in (1, 2, 1, 3, 1, 2)]
        run = simulate(cases, 8192)
        self.assertEqual(run["modes"], {"native": 0, "cold": 4, "hot": 2})
        self.assertEqual(run["reused"], 2 * 8192)

    def test_partial_final_chunk_and_restored_chunk(self):
        run = simulate([prompt(1, 16385), prompt(1, 16385)], 8192)
        self.assertEqual(run["baseline_chunks"], 2)
        self.assertEqual(run["native_chunks"], 6)
        self.assertEqual(run["remaining_chunks"], 5)
        self.assertEqual(run["extra_native_chunks"], 4)
        self.assertEqual(run["extra_remaining_chunks"], 3)


if __name__ == "__main__":
    unittest.main()
