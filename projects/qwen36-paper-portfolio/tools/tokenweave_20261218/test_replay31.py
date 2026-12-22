import unittest
from copy import deepcopy
import replay31 as r


def desc(shape, stride, dtype="bfloat16", storage=1, offset=0):
    return dict(shape=shape, stride=stride, dtype="torch."+dtype, storage=storage, offset=offset)


def example():
    return dict(files=dict.fromkeys(r.NAMES),args=deepcopy(r.KW),shapes=dict(
        key=desc([6400,128,1,256],[65536,256,256,1]),
        value=desc([6400,128,1,256],[65536,256,256,1],offset=32768),
        query=desc([25,6,256],[1536,256,1]),
        score=desc([25,6,256],[1536,256,1]),
        atten_mask=desc([2048,2048],[2048,1],"bool"),
        block_table=desc([13,516],[516,1],"int32")))


class Plan(unittest.TestCase):
    def test_geometry(self):
        r.layout(example())
        self.assertEqual(len(r.NAMES),30)
        self.assertEqual(r.BYTES,17039360)
        self.assertEqual(r.LENGTHS[11],33274)
        self.assertEqual(r.schedule(range(13)),(list(range(25)),r.KW["actual_seq_lengths"]))

    def test_unchanged_coverage(self):
        for mode in ("original","swap","split","isolate"):
            self.assertEqual(sorted(row for ids in r.groups(mode) for row in r.schedule(ids)[0]),list(range(25)))
            for ids in r.groups(mode):
                rows,widths=r.schedule(ids)
                self.assertEqual(widths[-1],len(rows))
                self.assertEqual(cols(11,rows),[22,23] if 11 in ids else [])

    def test_invalid(self):
        for name,f in [("query","dtype"),("value","offset"),("key","shape"),("block_table","stride")]:
            m=example()
            m["shapes"][name][f]=dict(dtype="torch.float32",offset=1,shape=[6500,1],stride=[1,1])[f]
            with self.assertRaises(ValueError):
                r.layout(m)
        m=example()
        m["args"]["actual_seq_lengths_kv"][-1]+=1
        with self.assertRaises(ValueError):
            r.layout(m)


def cols(slot,rows):
    return [i for i in rows if i//2==slot]


if __name__=="__main__":
    unittest.main()
