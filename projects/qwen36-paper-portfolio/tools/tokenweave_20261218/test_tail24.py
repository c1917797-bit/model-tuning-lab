"""Cross attribution requires the actual two endpoints and the exact slot seed."""
import unittest
from unittest.mock import patch
import tail24 as t


class Factorial(unittest.TestCase):
    def example(self):
        sides=["A","R"]
        # Only QKV differs here. The whole state uses the original seed.
        cube={a+b+c:dict(fla_out=a,final=a,initial="zero")
              for a in sides for b in sides for c in sides}
        proj={k:dict(qkv=v,z="z") for k,v in zip(
            ("A","R","posA","posR","widthA","widthR"),"ARAAAR")}
        traces=[{t.TARGET:dict(data={
            **{k:dict(sha=v) for k,v in cube[s*3].items()},"conv_in_state":dict(sha="x")})}
            for s in sides]
        return dict(project=proj,tail=dict(projection=proj,cube=cube,prior_conv="x")),traces

    def classify(self,record,traces):
        with patch.object(t.sw,"explain",return_value=dict(
            key=t.TARGET[0],start=t.TARGET[1],matched=True)):
            return t.evaluate(record,traces)["tail"]

    def test_isolate_and_validate(self):
        a,b=self.example()
        x=self.classify(a,b)
        self.assertTrue(x["qualified"])
        self.assertEqual(x["qkvz"]["offset_only"],[])
        self.assertEqual(x["qkvz"]["width_only"],["qkv"])
        self.assertEqual(set(x["reproduce_R_output"]),{"RAA","RAR","RRA","RRR"})
        b[1][t.TARGET]["data"]["final"]["sha"]="mismatch"
        self.assertFalse(self.classify(a,b)["qualified"])

    def test_reject_incomplete_or_wrong_seed(self):
        for defect in ("seed","incomplete"):
            a,b=self.example()
            if defect=="seed":
                a["tail"]["prior_conv"]="different"
            else:
                del a["tail"]["cube"]["AAR"]
            with self.assertRaises(ValueError):
                self.classify(a,b)


if __name__=="__main__":
    unittest.main()
