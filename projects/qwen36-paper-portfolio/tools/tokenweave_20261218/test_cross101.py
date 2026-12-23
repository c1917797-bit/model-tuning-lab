from types import SimpleNamespace as NS
import unittest

import cross101 as x


def arms():
    seed=b"\0"*(128*32)
    rank=[NS(states=seed)]*849
    sample=[dict(hidden=0,logits=0,top=0,choice=0) for _ in range(512)]
    result=[NS(ranks=[list(rank) for _ in range(4)],focus=list(sample)) for _ in range(7)]
    r=result[-1]
    # One anomaly before the focus and one in the known window.
    for step,layer,rank in [(570,34,2),(822,12,0)]:
        index=layer*64
        r.ranks[rank][step-1]=NS(states=seed[:index]+b"\1"+seed[index+1:])
    for row in result:
        row.focus[494]=dict(sample[494],hidden=id(row))
    return result


class Compare(unittest.TestCase):
    def test_partitions(self):
        self.assertEqual(x.code([3,5,4,3,5,4,3]),"ABCABCA")
        self.assertEqual(x.code([1]*7),"AAAAAAA")

    def test_first_and_group(self):
        t=NS(common=lambda a,b:(849,None),spot=lambda s,p:p)
        data=x.compare(t,arms())
        self.assertEqual(data["order"][-1],"H100")
        self.assertEqual(data["first"]["B97"],[570,34,"ssm",2,"AAAAAAB"])
        self.assertEqual(data["first822"]["A60"],[822,12,"ssm",0,"AAAAAAB"])
        self.assertEqual(data["request20"],dict(hidden={"ABCDEFG":[495]}))
        self.assertEqual(set(data["different"].values()),{2})
        self.assertFalse(data["numerical_gate_passed"])

    def test_noncomparable(self):
        with self.assertRaises(ValueError):
            x.compare(NS(common=lambda a,b:(568,"layout")),arms())


if __name__=="__main__":
    unittest.main()
