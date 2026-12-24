"""Check time bounds, duplicate protection and release order without devices."""
import json
from unittest.mock import patch
from unittest import TestCase
from datetime import datetime
import renew164 as m

class Tests(TestCase):
    def test_clocks(self):
        w=dict(utc_start=m.START,utc_stop=m.STOP,boottime_start_seconds=100,
               boottime_stop_seconds=172900)
        t=datetime.fromisoformat(m.START).timestamp()
        self.assertEqual(m.times(w,t,100),(0,172620))
        self.assertEqual(m.times(w,t+1,99)[0],1)
        self.assertEqual(m.times(w,t-1,102)[0],1)
        self.assertEqual(m.times(w,t+172620,120)[1],0)
        self.assertEqual(m.times(w,t+10,172721)[1],-1)
        with self.assertRaises(ValueError):
            m.times(dict(w,boottime_stop_seconds=172901),t,100)

    def test_closed_window(self):
        for state in [(1,10000),(-1,0)]:
            with patch.object(m,"clock",return_value=state),self.assertRaises(ValueError):
                m.active()

    def test_disallow_old_queues(self):
        with patch.object(m.q,"alive",return_value=True),self.assertRaises(ValueError):
            m.first()

    def test_preserve_earlier_tasks(self):
        self.assertEqual(m.tag(32,14,"A"),"tw151-c014a")
        self.assertEqual(m.tag(64,15,"B"),"tw142-s015b")
        for bad in ((32,13,"A"),(64,123,"B"),(32,15,"C")):
            with self.assertRaises(ValueError):
                m.tag(*bad)

    def simulate(self,left,good=True):
        calls=[]
        data=json.dumps(dict(records=[dict(seconds=9866)]*123))
        def submit(code,k,i,side,rec,ready):
            calls.append((k,i,side,ready))
            return ready+310
        with patch.object(m,"clock",return_value=(0,left)),patch.object(m,"first",return_value={32:121,64:122}),\
             patch.object(m,"pin",return_value=data),patch.object(m,"arm",side_effect=submit),\
             patch.object(m,"seal",return_value=good):
            outcome=m.schedule("test")
        return outcome,calls

    def test_rotation(self):
        self.assertEqual(self.simulate(100000),("catalog-complete",[
            (32,121,"A",0),(64,122,"A",0),(32,121,"B",310),(64,122,"B",310),
            (32,122,"A",620),(32,122,"B",930)]))

    def test_budget_and_failure(self):
        self.assertEqual(self.simulate(21752),("budget",[]))
        label,arms=self.simulate(30000)
        self.assertEqual(label,"budget")
        self.assertEqual([x[0] for x in arms],[32]*4)
        label,arms=self.simulate(100000,False)
        self.assertEqual(label,"regression-32-121")
        self.assertEqual(len(arms),3)
