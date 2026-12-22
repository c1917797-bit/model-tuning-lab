import unittest
from hashlib import sha256
from pathlib import Path
import stability31 as s


class Layout(unittest.TestCase):
    def test_roundtrip(self):
        for size in (260,6468):
            mapped=[]
            for mode in s.LAYOUTS:
                to=s.plan(size,mode)
                self.assertEqual(sorted(to),list(range(size)))
                inv=[0]*size
                for i,j in enumerate(to):
                    inv[j]=i
                self.assertEqual([inv[n] for n in to],list(range(size)))
                mapped.append(to)
            self.assertEqual(mapped[0],mapped[-1])
            self.assertEqual(len(set(map(tuple,mapped))),3)

    def test_restore(self):
        for a,b in ((7,9),(10,11)):
            ids=list(range(13))
            ids[a],ids[b]=b,a
            rows,widths=s.base.schedule(ids)
            self.assertEqual([rows[i] for i in rows],list(range(25)))
            self.assertEqual(widths,s.base.KW["actual_seq_lengths"])
            self.assertEqual(s.base.LENGTHS[a]==s.base.LENGTHS[b],a==7)

    def test_source(self):
        data=Path(s.base.__file__).read_bytes().replace(b"\r\n",b"\n")
        self.assertEqual(sha256(data).hexdigest(),s.SOURCE)
        with self.assertRaises(ValueError):
            s.plan(259,"reverse")
        with self.assertRaises(ValueError):
            s.plan(260,"drop")


if __name__=="__main__":
    unittest.main()
