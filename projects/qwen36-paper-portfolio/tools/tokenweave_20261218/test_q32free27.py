"""Synthetic controls for the freely scheduled Q32 observation."""
from pathlib import Path
from unittest.mock import patch
import unittest

import q32free27 as m
import test_trace26 as tp
import test_cross26_order as old


class Launch(unittest.TestCase):
    def setUp(self):
        self.bind=old.Replay.bind.__get__(self)
        old.Replay.setUp(self)

    def test_barrier_and_identity(self):
        for role in ("Aobs","Bobs"):
            ctx=old.old.Replay.context(self,m.s.Q32)
            ctx.prompts=[[i]*32768 for i in range(34)]
            with patch.object(m.base,"setup",return_value=ctx):
                ctx=m.setup(self.d/"pressure02",role)
            plan,_=m.expected(ctx,Path("/plan")/role,role,1)
            self.assertTrue(plan["simultaneous"])
            self.assertEqual(plan["target"],"request-20")
            self.assertNotIn("tw_wave.py",plan["plugin_hashes"])
            self.assertEqual("tw_live.py" in plan["plugin_hashes"],role=="Bobs")
            self.assertEqual("vtc22.py" in plan["plugin_hashes"],role=="Bobs")
            self.assertEqual(plan["launcher_sha"],m.digest(m.__file__))

    def test_unsupported(self):
        with self.assertRaises(ValueError):
            m.setup(self.d,"timed")


@unittest.skipIf(tp.torch is None,"CPU torch unavailable")
class Observer(unittest.TestCase):
    def test_top_and_rank(self):
        for rank in [0,1]:
            body=m.render(tp.digest([3]*32768))
            self.assertIn(b"_STEPS26=()",body)
            with patch.object(tp.t,"render",return_value=body):
                rows,ids,key=tp.Observe.exercise(self,rank)
            selected=[v for r in rows if r["trace26"] for v in r["trace26"]["scores"]]
            self.assertEqual(len(selected),5 if rank==0 else 0)
            for x in selected:
                self.assertEqual(len(x["top"]),2)
                self.assertGreater(x["top"][0][1],x["top"][1][1])
                self.assertNotEqual(x["top"][0][0],x["top"][1][0])

    def test_no_prescribed_steps(self):
        body=m.render("a"*64)
        self.assertNotIn(b"tw_wave",body)
        self.assertNotIn(b"request-20",body)
        self.assertNotIn(b"(826, 827, 828)",body)
        self.assertIn(b"np.argpartition",body)


if __name__=="__main__":
    unittest.main()
