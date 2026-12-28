import unittest

import numpy as np

from stripe327 import STRIPE, W, contrast, cuts, pack, restore, sizes


class TestStripe(unittest.TestCase):
    def test_exact_capacity(self):
        for n in range(96, 8065):
            p, zone = sizes(n)
            self.assertEqual(p % 3, 0)
            self.assertLess((p-3)*W, 12*n*STRIPE)
            self.assertLessEqual(12*n*STRIPE, p*W)
            self.assertEqual(cuts(p), tuple(i*zone for i in range(13)))

    def test_permutation_and_tail(self):
        rng = np.random.default_rng(42)
        for n in (96, 97, 128, 259):
            x = rng.integers(0, 65536, size=(n, W), dtype=np.uint16)
            y = pack(x[::-1])
            self.assertTrue(np.array_equal(restore(y, n)[::-1], x))
            self.assertEqual(np.count_nonzero(x), np.count_nonzero(y))
            # Independently label each physical zone, including tail padding.
            ids = np.repeat(np.arange(12, dtype=np.uint16), y.size//12)
            labels = restore(ids.reshape(-1,W), n)
            self.assertTrue((labels == np.arange(W)//STRIPE).all())

    def test_word_counters(self):
        x = np.array([[0, 0, 0], [1, 2, 3]], dtype=np.uint16)
        y = np.array([[0, 1, 1], [1, 2, 3]], dtype=np.uint16)
        z = np.array([[2, 1, 2], [1, 2, 3]], dtype=np.uint16)
        self.assertEqual(contrast([x, y, x, y], z),
                         dict(words=6, stable_words=4, changed_vs_identity=3,
                              changed_rows=1, stable_words_changed=1,
                              matches_no_native_layout=2))

    def test_reject_invalid(self):
        for f, args in [(sizes, (95,)), (pack, (np.zeros((96, W)),)),
                        (restore, (np.zeros((96, W), np.uint16), 96)),
                        (contrast, ([], np.zeros((1, W), np.uint16)))]:
            with self.assertRaises(ValueError):
                f(*args)


if __name__ == "__main__":
    unittest.main()
