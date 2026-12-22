"""CPU contract checks for the one-GEMM O scatter and four-shard audit."""
import unittest

import torch

import o31
import opack31 as z
import test_o31_consensus as receipts


class Scatter:
    def __init__(self):
        self.calls = []

    def invoke(self, x, w, y, *, group, dest):
        self.calls.append((x.data_ptr(), len(x), group))
        y[dest.long()] = torch.nn.functional.linear(x, w)
        return y


def inputs(n):
    x = (torch.arange(n*4).reshape(n, 4) % 97).to(o31.BF)
    w = torch.eye(4, dtype=o31.BF)
    rows, _, targets = o31.layout(x, x)
    return x, w, rows, targets


def fixture():
    reports = receipts.data()
    for r in reports:
        r.update(z.identity())
        for f in r["frames"]:
            f.update(inverse_bytes=4*f["rows"], inverse_sha256=z.map_digest(f["rows"]))
            for g in f["groups"]:
                for row in g["timing"]["pairs"]:
                    for arm in "AB":
                        dynamic = row[arm]["peak"] + (40000 if arm == "A" else 0)
                        row[arm].update(dynamic_peak=dynamic,
                                        peak=dynamic+(f["inverse_bytes"] if arm == "B" else 0))
                g["timing"].update(o31.summarize(g["timing"]["pairs"][2:]))
    return reports


class PackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_inverse_matches_independent_zone_layout(self):
        for _, _, n in o31.selected(True):
            x, w, rows, targets = inputs(n)
            dest = z.inverse(rows)
            self.assertEqual(o31.digest(dest), z.map_digest(n))
            self.assertEqual(dest.dtype, torch.int32)
            self.assertTrue(dest.is_contiguous())
            for group in (1, 4, 8):
                impl = Scatter()
                result = z.preflight(x, w, rows, targets, impl, dest, group)
                self.assertEqual(impl.calls, [(x.data_ptr(), n, group)])
                self.assertTrue(result["exact"])
                parts = z.packed(x, w, impl, dest, tuple(map(len, rows)), group)
                self.assertEqual(len({t.untyped_storage().data_ptr() for t in parts}), 1)
                self.assertTrue(all(y.is_contiguous() for y in parts))
                self.assertTrue(all(torch.equal(t, y) for t, y in zip(parts, targets)))

    def test_wrong_direction_and_duplicates(self):
        x, w, rows, targets = inputs(7184)
        wrong = z.preflight(x, w, rows, targets, Scatter(), torch.cat(rows).int(), 1)
        self.assertFalse(wrong["exact"])
        with self.assertRaisesRegex(ValueError, "permutation"):
            z.inverse((rows[0], rows[0], rows[2]))

    def test_missing_and_spill(self):
        x, w, rows, targets = inputs(7722)
        class Miss:
            @staticmethod
            def invoke(x, w, y, **kw):
                return y
        class Spill:
            @staticmethod
            def invoke(x, w, y, **kw):
                y.as_strided((1, 4), (4, 1), storage_offset=0).zero_()
                return y
        dest = z.inverse(rows)
        self.assertFalse(z.preflight(x, w, rows, targets, Miss, dest, 4)["exact"])
        with self.assertRaisesRegex(ValueError, "guard"):
            z.preflight(x, w, rows, targets, Spill, dest, 4)

    def test_private_bindings(self):
        new = z.bind(o31.screen.__wrapped__, one=z.one)
        self.assertIs(new.__globals__["one"], z.one)
        self.assertIs(o31.screen.__wrapped__.__globals__["one"], o31.one)
        with self.assertRaisesRegex(ValueError, "unexpected"):
            z.bind(o31.one, typo=z.measure)

    def test_consensus_and_boundaries(self):
        reports = fixture()
        result = z.consensus(reports)
        self.assertEqual(result["eligible_steps"], [17, 48])
        self.assertFalse(result["overlap_measured"])
        self.assertTrue(result["trial"]["structural_change"])
        with self.assertRaisesRegex(ValueError, "protocol"):
            z.consensus(receipts.data())
        reports[1]["frames"][1]["inverse_sha256"] = "0"*64
        with self.assertRaisesRegex(ValueError, "inverse"):
            z.consensus(reports)

    def test_account_resident_map(self):
        reports = fixture()
        reports[0]["frames"][1]["groups"][1]["timing"]["pairs"][4]["B"]["dynamic_peak"] += 1
        with self.assertRaisesRegex(ValueError, "storage"):
            z.consensus(reports)


if __name__ == "__main__":
    unittest.main()
