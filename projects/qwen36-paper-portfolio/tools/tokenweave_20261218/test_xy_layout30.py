"""CPU contract checks for the native-only page-layout diagnostic."""
import unittest

import torch

import xy_layout30 as m


class LayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        self.ids = torch.arange(6, dtype=torch.int32).reshape(2, 3)
        self.storage = torch.empty((12, 128, 256), dtype=m.a.BF)
        self.chunks = [(None, torch.randn((n, 256)).to(m.a.BF),
                        torch.randn((n, 256)).to(m.a.BF)) for n in (257, 384)]

    def test_strides_and_tail(self):
        ptr = self.storage.data_ptr()
        for stride, tail, reverse, _ in m.sequence(True):
            ids = self.ids.flip(1) if reverse else self.ids
            m.fill(self.storage, self.chunks, ids, stride, tail)
            self.assertEqual(self.storage.data_ptr(), ptr)
            for i, kv in enumerate(m.views(self.storage, stride)):
                self.assertEqual(kv.stride(), (stride, 256, 1))
                for slot, (_, k, v) in enumerate(self.chunks):
                    got = kv.index_select(0, ids[slot].long()).reshape(-1, 256)
                    self.assertEqual(m.a.bitdiff(got[:len(k)], (k, v)[i]), 0)
                    self.assertTrue(bool((got[len(k):] == tail).all()))

    def test_malformed_layout(self):
        duplicate = self.ids.clone()
        duplicate[0, 0] = 1
        for ids, stride, tail in ((duplicate, 32768, 0), (self.ids, 1, 0),
                                  (self.ids, 32768, -1)):
            with self.assertRaises(ValueError):
                m.fill(self.storage, self.chunks, ids, stride, tail)

    def test_corruption(self):
        m.fill(self.storage, self.chunks, self.ids, 65536, 0)
        clean = self.storage.clone()
        self.storage[0, 1, 2] += 1
        with self.assertRaisesRegex(ValueError, "active"):
            m.verify_host(self.storage, self.chunks, self.ids, 65536, 0)
        with self.assertRaisesRegex(ValueError, "device"):
            m.verify_device(clean, self.storage)
        self.storage.copy_(clean)
        self.storage[4, 1, 0] = -1
        with self.assertRaisesRegex(ValueError, "tail"):
            m.verify_host(self.storage, self.chunks, self.ids, 65536, 0)

    def test_slot11_and_other_rows(self):
        x = torch.zeros((25, 6, 256), dtype=m.a.BF)
        y = x.clone()
        y[22, 3, 0] = -0.0
        y[23, 1, 7:9] = 100
        y[24, 0, 0] = 2
        diff = m.delta(x, y)
        self.assertEqual((diff["total"], diff["slot11"], diff["row22"], diff["row23"]),
                         (4, 3, 1, 2))
        self.assertEqual(diff["slot11_by_head"][0], [0, 0, 0, 1, 0, 0])
        self.assertEqual(diff["by_row"][24], 1)

    def test_sequence(self):
        rows = list(m.sequence(False))
        self.assertEqual(len(rows), 8)
        for stride in m.STRIDES:
            group = [r for r in rows if r[0] == stride]
            self.assertEqual([x[1] for x in group], [0, 512, -512, 0])
            self.assertEqual([x[3] for x in group], [False, False, False, True])
        self.assertEqual(list(m.sequence(True))[:8], rows)


if __name__ == "__main__":
    unittest.main()
