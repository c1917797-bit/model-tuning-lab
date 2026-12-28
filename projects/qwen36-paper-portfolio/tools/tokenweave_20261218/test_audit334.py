from pathlib import Path
import tempfile
import unittest

from audit334 import ROW
from audit334 import WIDTHS, rows, summarize


def fixture():
    api,recv,pop,step=[],[],[],[]
    serial=0
    prefill=[]
    for i,w in enumerate(WIDTHS):
        t=i*50000+200
        keys=[(i*100+j+1).to_bytes(16,"little") for j in range(w)]
        for j,key in enumerate(keys):
            a=t+j*10
            api.append((key,10,10,a,a+1,a+2,int(j%3!=0),a+3,0))
            recv.append((key,20,21,a-1,a+3,a+4,a+5,a+6,int(j>1)))
            pop.append((key,20,20,a+7 if j==0 else t+2000+j,serial+1+(j>0),0,0,0,0))
        serial+=1
        step.append((keys[0],20,20,serial,t-5,t+7,t+9,t+1900,1))
        if w>1:
            serial+=1
            step.append((keys[1],20,20,serial,t+1950,t+2100,t+2111,t+3000,w-1))
            prefill.append([1,w-3,2])
    return api,recv,pop,step,prefill


class TestClock(unittest.TestCase):
    def test_api_completion_can_reorder(self):
        api,*rest=fixture()
        r=summarize(list(reversed(api)),*rest)
        self.assertEqual(r["observed_instances"],91)
        self.assertEqual(r["packets"][1]["drained"],[1,31])
        self.assertEqual(r["packets"][1]["scheduled"],[1,29,2])
        self.assertEqual(r["packets"][1]["before_second"],31)
        self.assertEqual(r["packets"][3]["scheduled"],[1])

    def test_disagree(self):
        for i in range(4):
            args=fixture()
            a=args[i]
            a[1],a[2]=a[2],a[1]
            if i==0:
                a[1]=a[0]
            with self.assertRaises(ValueError):
                summarize(*args)

    def test_partial(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/"q333"
            row=ROW.pack(*fixture()[0][0])
            f.write_bytes(row+bytes(1023*ROW.size))
            self.assertEqual(rows(f),fixture()[0][:1])
            f.write_bytes(bytes(1023*ROW.size)+row)
            with self.assertRaises(ValueError):
                rows(f)


if __name__=="__main__":
    unittest.main()
