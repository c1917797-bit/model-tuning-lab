"""Host checks for Q64 sampling and original reader preservation."""
import unittest
from unittest.mock import patch

import cycle35 as c
import test_cycle32 as fixture


class TestClock(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture.Cycle.setUpClass()
        cls.e=fixture.Cycle.row["ms"]

    def test_existing_times_preserved(self):
        _,clock,_=c.readers()
        result=clock(self.e)
        self.assertEqual(result.pop("vtc_marked_layers"),3)
        self.assertEqual(c.cycle.summarize(self.e),result)

    def test_fallback_is_not_zero(self):
        _,clock,_=c.readers()
        e=dict(self.e)
        del e["4/vtc.start"]
        with self.assertRaises(RuntimeError):
            clock(e)
        del e["4/vtc.end"]
        x=clock(e)
        self.assertNotIn("vtc",x)
        self.assertNotIn("4/vtc",x)
        self.assertEqual(x["vtc_marked_layers"],2)
        self.assertEqual(x["whole"],self.e["done"])

    def test_mixed_boundary(self):
        eligible,_,_=c.readers()
        self.assertFalse(eligible([[65535,1],[9,7169]]))
        self.assertTrue(eligible([[65536,1],[9,7169]]))
        self.assertFalse(eligible([[65536,1],[9,7168]]))
        self.assertFalse(eligible([[65536,2],[9,7158]]))
        self.assertFalse(eligible([[65536,2],[65536,7168]]))

    def test_render_private(self):
        original=c.z.render
        obs=b"def register():\n    pass\n"
        with patch.object(c.z,"render",return_value=obs):
            source=c.render(b"unused","x"*64)
        self.assertIs(c.z.render,original)
        env={}
        exec(source,env)
        self.assertEqual(env["_STEPS29"],c.STEPS)
        self.assertEqual(c.base._STEPS29,(8,24,40,56))
        self.assertTrue(env["_eligible29"]([[0,7168],[65536,2]]))
        self.assertFalse(env["_eligible29"]([[0,7168],[32768,2]]))

    def test_eight_distinct_rank_samples(self):
        import json
        from hashlib import sha256
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        _,_,collect=c.readers()
        ctx=SimpleNamespace(length=65536,rendered={"tw_observe.py":"observer","tw_lean.py":c.CORE,
                                                  "vtc22.py":c.VTC})
        with TemporaryDirectory() as work:
            owner=Path(work)
            probe=owner/"Bobs"/"q38_overlap29"
            samples=owner/"Bobs"/"q38_observe"
            probe.mkdir(parents=True)
            samples.mkdir()
            pins={}
            for r in range(4):
                hdr=dict(rank=r,physical=r+2,pid=r+9,source="observer")
                raw=json.dumps(hdr).encode()
                key=f"sample-{r}.jsonl"
                (samples/key).write_bytes(raw)
                pins[key]=sha256(raw).hexdigest()
                frames=[dict(fixture.Cycle.row,index=i,layout=c.base._layout29([[0,7182],[65536,2]]))
                        for i in c.STEPS]
                rec=dict(hdr,core=c.CORE,vtc=c.VTC,frames=frames)
                (probe/f"rank-{r}.json").write_text(json.dumps(rec))
            layout=[[["x",0,7182,0],["y",65536,2,1]] for _ in range(240)]
            arm=dict(layout=layout,summary=dict(trace_sha256=pins,eligible_steps=240))
            rows=[dict(position=i+1) for i in range(c.LIMIT)]
            report=collect(ctx,owner,arm,rows)
            self.assertEqual(len(report["samples"]),8)
            self.assertTrue(all(f["n"]==7184 for f in report["samples"]))
            with self.assertRaises(RuntimeError):
                collect(ctx,owner,arm,rows[:-1])
            layout[7][1][1]=32768
            with self.assertRaises(RuntimeError):
                collect(ctx,owner,arm,rows)

    def test_source_guard(self):
        with patch.dict(c.PINS,{"overlap29.py":"0"*64}):
            with self.assertRaises((ValueError,RuntimeError,AssertionError)):
                c.readers()


if __name__=="__main__":
    unittest.main()
