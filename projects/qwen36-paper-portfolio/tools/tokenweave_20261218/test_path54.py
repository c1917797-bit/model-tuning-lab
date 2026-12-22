from types import SimpleNamespace
import unittest

from path54 import trace


def fixture(peer="p", length=2, choice="accepted"):
    frames = [[["a",32766,2,0]], [[peer,32768,length,length-1],["a",32768,2,1]]]
    def event(step, slot, start, off, total, role):
        return SimpleNamespace(step=step, slot=slot, start=start, length=2,
                               offset=off, width=slot+1, rows=total, mixed=False,
                               draft=None if step==1 else 8, role=role, accepted=role=="accepted")
    return [event(1,0,32766,0,2,"prefill"),event(2,1,32768,length,length+2,choice)], frames


def compare(x, y, stop=2):
    return trace([x[0], y[0]], [x[1], y[1]], "a", stop)


class PathTest(unittest.TestCase):
    def test_decision_is_not_a_geometry_change(self):
        r = compare(fixture(),fixture(choice="rejected"))
        self.assertEqual(r["at_end"], ["decision"])
        self.assertEqual(r["first"]["decision"]["position"],2)

    def test_peer_only(self):
        self.assertEqual(compare(fixture(),fixture(peer="q"))["at_end"],["peers"])

    def test_rows(self):
        r = compare(fixture(),fixture(length=1))
        self.assertEqual(r["first"]["local"]["fields"],["offset","query","score","rows"])
        self.assertEqual(r["differing_positions"], {"local":1,"shape":1})
        self.assertFalse(compare(fixture(),fixture(length=1),1)["first"])

    def test_bonus(self):
        x = fixture()
        x[0].append(SimpleNamespace(**{**vars(x[0][1]), "role":"bonus", "draft":None}))
        self.assertFalse(compare(x,x,3)["first"])
        x[1][1][1][3] = 0
        with self.assertRaises(ValueError):
            compare(x,x,3)

    def test_bad_rows(self):
        x = fixture()
        x[1][1][1][0] = "z"
        with self.assertRaises(ValueError):
            compare(x,x)
        x = fixture()
        x[0][1].rows = 3
        with self.assertRaises(ValueError):
            compare(x,x)


if __name__ == "__main__":
    unittest.main()
