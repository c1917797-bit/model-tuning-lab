"""S110 contracts only; synthetic row geometry is not device evidence."""
from hashlib import sha256
import unittest

import fia110 as f


def record():
    q = [2, 4, 1796, 7172]
    kv = [33426, 32910, 16832, 25984]
    shape = lambda s, d="bfloat16": dict(shape=s, stride=[1]*len(s), dtype="torch."+d)
    layouts = dict(query=shape([7172,6,256]), key=shape([1024,128,256]), value=shape([1024,128,256]),
                   atten_mask=shape([2048,2048],"bool"), block_table=shape([4,266],"int32"))
    def trial(value):
        return dict(wall_ms=value, device_ms=value, held_bytes=128, counts=[[0]*len(q) for _ in range(4)])
    return dict(status="measured", unchanged=True, active_blocks=600, shapes=layouts,
                args=dict(input_layout="TND", num_heads=6, num_key_value_heads=1, scale=0.0625,
                          sparse_mode=3, actual_seq_lengths=q, actual_seq_lengths_kv=kv, block_size=128),
                split=f._partition110(q,kv),
                hashes={k:sha256(k.encode()).hexdigest() for k in (*layouts,"score")},
                probe=[dict(arm=a, counts=[0]*4) for a in "ABBA"],
                pairs=[dict(order=("AB","BA")[i%2], A=trial(10.0), B=trial(9.0)) for i in range(14)])


class TestFia110(unittest.TestCase):
    def test_exact_causal_endpoint_per_row(self):
        for widths in ([2]*16+[3584], [2]*7+[7168], [2,2,1792,5376], [1,900,896,2,2047]):
            q = [sum(widths[:i+1]) for i in range(len(widths))]
            kv = [n+4096+512*i for i,n in enumerate(widths)]
            split = f._partition110(q, kv)
            expect = [(i,kv[i]-n+j+1) for i,n in enumerate(widths) for j in range(n)]
            self.assertEqual(f._trace(split["actual_seq_lengths"], split["actual_seq_lengths_kv"],
                                      split["source"]), expect)
            self.assertEqual(split["actual_seq_lengths"][-1], sum(widths))

    def test_one_call_metadata_preserves_inputs(self):
        try:
            import torch as t
        except ImportError:
            self.skipTest("local test requires PyTorch CPU")
        body = dict(query=object(), key=object(), value=object(), atten_mask=object(),
                    actual_seq_lengths=[2,4,3588], actual_seq_lengths_kv=[928,6400,9216],
                    block_table=t.arange(3*80,dtype=t.int32).reshape(3,80))
        other = f._shard110(t,body)
        self.assertEqual(other["actual_seq_lengths"], [2,4,900,1796,2692,3588])
        self.assertEqual(other["actual_seq_lengths_kv"], [928,6400,6528,7424,8320,9216])
        self.assertTrue(t.equal(other["block_table"], body["block_table"][[0,1,2,2,2,2]]))
        self.assertEqual(body["actual_seq_lengths"], [2,4,3588])
        for k in ("key","value","query","atten_mask"):
            self.assertIs(other[k], body[k])

    def test_fail_closed(self):
        for q, kv in (([],[]),([2,4],[32,99]),([3584],[3584]),([2,900],[2,897]),
                      ([2,900],[128]),([2,2,3586],[64,128,4096])):
            self.assertIsNone(f._partition110(q,kv))
        result = f._measure110(None,None,{},None)
        self.assertEqual(f.audit(result), dict(status="skip",reason="kwargs",exact=False,advance=False))

    def test_changed_metadata_rejected(self):
        for key in ("source","actual_seq_lengths","actual_seq_lengths_kv"):
            item = record()
            item["split"][key][2] += 1
            with self.assertRaises(ValueError):
                f.audit(item)
        item = record()
        item["unchanged"] = False
        with self.assertRaises(ValueError):
            f.audit(item)

    def test_numeric_failure_stops_timing(self):
        item = record()
        item["probe"][1]["counts"][0] = 1
        with self.assertRaises(ValueError):
            f.audit(item)
        item.update(probe=item["probe"][:2], pairs=[])
        result = f.audit(item)
        self.assertEqual(result["status"],"probe_drift")
        self.assertEqual(result["counts"], [1,0,0,0])
        self.assertFalse(result["exact"])
        self.assertFalse(result["advance"])

    def test_timing_drift_or_incomplete(self):
        item = record()
        item["pairs"] = item["pairs"][:4]
        with self.assertRaises(ValueError):
            f.audit(item)
        row = item["pairs"][-1]
        del row["A"]
        row["B"]["counts"][2][3] = 1
        self.assertEqual(f.audit(item)["status"], "timing_drift")

    def test_timing_thresholds(self):
        item = record()
        item["pairs"][0]["B"]["wall_ms"] = 20
        self.assertTrue(f.audit(item)["advance"])
        for row in item["pairs"][-3:]:
            row["B"]["device_ms"] = 11
        result = f.audit(item)
        self.assertTrue(result["exact"])
        self.assertFalse(result["advance"])
        self.assertEqual(result["device"]["wins"],9)
        for row in item["pairs"]:
            row["B"]["device_ms"] = 9.75
        self.assertFalse(f.audit(item)["advance"])
        item["pairs"][-1]["A"]["wall_ms"] = float("nan")
        with self.assertRaises(ValueError):
            f.audit(item)

    def test_embedded_contract(self):
        ns = {}
        exec(f.LIVE, ns)
        self.assertEqual(ns["_partition110"]([2,7170],[12,7312]),f._partition110([2,7170],[12,7312]))
        self.assertNotIn(b"reset_peak_memory_stats",f.LIVE)
        self.assertNotIn(b"import torch",f.LIVE)


if __name__ == "__main__":
    unittest.main()
