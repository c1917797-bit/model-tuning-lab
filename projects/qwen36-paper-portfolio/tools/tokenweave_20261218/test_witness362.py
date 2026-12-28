"""Only an unbroken path through one observed stream can witness a prefix."""
import unittest
from witness362 import matched_prefix, missing, normalized, support


class Prefix(unittest.TestCase):
    def test_no_splicing(self):
        a = [[0,0,1],[0,2,2],[3,0,3]]
        self.assertIsNone(missing(a,a[2]))
        b = [0,0,2]
        self.assertEqual(missing(a,b),3)
        self.assertEqual(support(a,b,a)["source"],"absent")
        self.assertEqual(support(a,b,[b])["source"],"full")
        self.assertIsNone(support(a,a[2],a))
        self.assertEqual([matched_prefix(b,x) for x in a+[b]],[2,1,0,3])
        with self.assertRaises(ValueError):
            matched_prefix(b,[0,0])

    def test_equal_until_fork(self):
        a = [[0,1,1],[0,1,2],[0,1,3]]
        case = support(a,[0,3,2],[[0,3,4]])
        self.assertTrue(case["stable_through"])
        self.assertFalse(case["stable"])
        self.assertEqual((case["pos"],case["source"]),(2,"prefix_only"))
        self.assertTrue(support([a[0]]*3,[2,1,1],a)["stable"])
        with self.assertRaises(ValueError):
            missing(a[:2],[1,1,1])
        with self.assertRaises(ValueError):
            support(a,[2,1,3],[[2,1]])

    def test_pool_and_port(self):
        def config(port, args):
            return dict(port=port,argv=["serve","--port","8077"]+args)
        self.assertEqual(normalized(config(8077,[]))[-1],"PORT")
        for spec in (config(8078,[]),config(8077,["--num_gpu_blocks_override=924"]),
                     config(8077,["--num-gpu-blocks-override","892"])):
            with self.assertRaises(ValueError):
                normalized(spec)


if __name__=="__main__":
    unittest.main()
