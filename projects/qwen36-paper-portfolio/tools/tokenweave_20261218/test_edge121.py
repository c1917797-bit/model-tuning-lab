"""Synthetic S121 clocks only. No device or service access."""
import json
import unittest

import edge121 as h
from test_cycle71_read import events


def fixture():
    ranks = []
    for r in range(4):
        e = events()
        if r==0:
            e["done"] += .1
        if r==1:
            e["fia.start"] = e["fia.end"]-.1
        ranks.append((e,h.s.j.c.cycle32.summarize(e)))
    return dict(n=7200,step=8,engine_step=1,ranks=ranks,slow=0)


def mixed(first=7198):
    rows = [("a",32768,2,1),("b",0,first,0)]
    if first<7198:
        rows.append(("c",0,7198-first,0))
    return rows


class Consumer(unittest.TestCase):
    def test_whole_request_barriers(self):
        for width,expected in ((7198,[1,1,1]),(6500,[2,2,2]),
                               (6800,[1,2,2]),(7000,[1,1,2])):
            shape = h.layout(mixed(width),32768,7200)
            self.assertEqual(shape["cumulative_prefill_requests"],expected)
            self.assertEqual(shape["last_required_prefill_1based"],[6790,6982,7198])
            self.assertEqual(shape["prefill_by_piece"],[2302,2304,2592])
            release = h.release(events(),2,shape,"whole_request_limit")
            self.assertEqual([x>0 for x in release],[q<expected[-1] for q in expected])

    def test_decodes_at_end(self):
        rows = [("p",0,7660,0)]+[(r,65536,2,1) for r in range(31)]
        shape = h.layout(rows,65536,7722)
        self.assertEqual(shape["prefill_by_piece"],[2688,2688,2284])
        self.assertEqual(shape["last_required_prefill_1based"][-1],7660)
        self.assertEqual(h.release(events(),3,shape,"decode_first"),[0.]*3)

    def test_last_piece_and_wait(self):
        e = events()
        self.assertEqual(h.propagate(e,3,[0.,0.,0.]),0.)
        self.assertAlmostEqual(h.propagate(e,3,[8.,0.,0.]),1.)
        self.assertAlmostEqual(h.propagate(e,3,[8.,8.,0.]),2.)
        e["3/ar1.1.start"] = e["3/ar1.0.start"]
        with self.assertRaisesRegex(ValueError,"collective"):
            h.propagate(e,3,[0.,0.,0.])
        with self.assertRaisesRegex(ValueError,"unmeasured"):
            h.propagate(events(),6,[1.,1.,0.])

    def test_reselect_and_separate_tail(self):
        sample = fixture()
        r = h.frame(sample,mixed(),32768)
        for mode in ("decode_first","whole_request_limit"):
            self.assertEqual(r["cases"][mode]["three_plus_O6_relaxation_ms"],0.)
        x = r["cases"]["instant_first_two"]
        self.assertEqual(r["slow_physical"],2)
        self.assertEqual(x["slow_physical"],3)
        self.assertAlmostEqual(x["three_edges_ms"],4.6)
        self.assertAlmostEqual(x["three_plus_O6_relaxation_ms"],6.6)
        self.assertLess(r["cases"]["uniform_prefill"]["three_edges_ms"],.25)
        group = dict(owner="fixture",trace=dict(layout=[mixed()]),samples=[sample])
        report = h.screen(group,32768,10.)
        json.dumps(report,allow_nan=False)
        self.assertEqual(report["first_piece_needs_all_prefills"],1)
        self.assertFalse(report["summary"]["instant_first_two"]["covers_target"])

    def test_reject(self):
        for rows in ([("a",0,7200,0)], [("a",32768,3,1),("b",0,7197,0)]):
            with self.assertRaises(ValueError):
                h.layout(rows,32768,7200)
        for damage in (lambda s: s.update(slow=3),
                       lambda s: s["ranks"].pop(),
                       lambda s: s["ranks"][0][0].update({"6/o.0.end":1.}),
                       lambda s: s["ranks"][0][0].update({"fia.start":float("nan")})):
            sample = fixture()
            damage(sample)
            with self.assertRaises(ValueError):
                h.frame(sample,mixed(),32768)


if __name__=="__main__":
    unittest.main()
