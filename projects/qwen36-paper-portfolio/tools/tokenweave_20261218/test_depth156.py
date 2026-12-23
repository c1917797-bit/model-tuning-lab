from types import SimpleNamespace
import unittest
import depth156 as d


def arm(count=2):
    rows=[("example",32768,2,1)]
    def point():
        return SimpleNamespace(layout=rows,mode="full",depths=[2],
            states=bytearray(32*len(d.s.cache.LAYERS)))
    return dict(sample={"arm":{"layout":[rows]*count}},
                cache={"ranks":[[point() for _ in range(count)] for _ in range(4)]})


class Earliest(unittest.TestCase):
    def test_layer_before_rank(self):
        a,b=arm(),arm()
        self.assertIsNone(d.first_change(a,b))
        b["cache"]["ranks"][0][1].states[65]=1
        for rank in [1,3]:
            b["cache"]["ranks"][rank][1].states[63]=2
        report=d.first_change(a,b)
        self.assertEqual(report["step"],2)
        self.assertEqual(report["ranks"],[1,3])
        self.assertEqual((report["layer"],report["field"]),d.s.cache.LAYERS[1])
        self.assertTrue(report["batch_digest"])
        self.assertNotIn("request",report)

    def test_metadata_before_state(self):
        a,b=arm(),arm()
        b["cache"]["ranks"][2][0].depths=[1]
        b["cache"]["ranks"][0][0].states[0]=1
        self.assertEqual(d.first_change(a,b),dict(step=1,field="metadata"))
        b["sample"]["arm"]["layout"][0]=[]
        self.assertEqual(d.first_change(a,b),dict(step=1,field="layout"))
        self.assertEqual(d.first_change(arm(1),arm(2)),dict(step=2,field="length"))
