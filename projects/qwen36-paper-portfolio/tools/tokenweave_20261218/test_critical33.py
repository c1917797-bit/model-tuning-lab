from unittest import TestCase
import critical33 as c


def mock_events(extra=0):
    e={}
    for i in range(2,6):
        pref=str(i)+"/"
        now=0.
        e[pref+"begin"]=now
        for j in range(9):
            if j>=3:
                e[pref+f"wait.{j-3}.start"]=now
                now=max(now,e[pref+f"ar{(j-3)//3+1}.{j%3}.end"])
            name=("o","mlp","q")[j//3]+"."+str(j%3)
            e[pref+name+".start"]=now
            now+=2. if name=="mlp.0" else 1.
            e[pref+name+".end"]=now
            if j<6:
                e[pref+f"ar{j//3+1}.{j%3}.start"]=now
                e[pref+f"ar{j//3+1}.{j%3}.end"]=now+(extra if j==5 else 0.)
    return e


class Restore(TestCase):
    def test_idle_communication(self):
        timing=c.sensitivity(mock_events())
        self.assertAlmostEqual(timing["all_0"],0)
        self.assertAlmostEqual(timing["first_like_second"],4)
        self.assertAlmostEqual(timing["all_20"],8)
        self.assertAlmostEqual(timing["mlp_20"],3.2)

    def test_last_comm_exposes_wait(self):
        timing=c.sensitivity(mock_events(5.))
        self.assertAlmostEqual(timing["all_20"],6.4)
        self.assertAlmostEqual(timing["joint_20"],10.4)
        self.assertAlmostEqual(timing["mlp_20"],3.2)
        self.assertAlmostEqual(timing["first_like_second"],4)

    def test_missing_dependency(self):
        data=mock_events()
        del data["3/wait.1.start"]
        with self.assertRaises(KeyError):
            c.sensitivity(data)
