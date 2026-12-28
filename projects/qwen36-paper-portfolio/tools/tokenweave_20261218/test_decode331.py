import unittest

from decode331 import Track, room, zone0


class TestFollow(unittest.TestCase):
    def test_decodes_all_fit(self):
        self.assertTrue(zone0((1,96,1,2)))
        self.assertFalse(zone0((1,80,8,16)))
        self.assertFalse(zone0((0,0,1,2)))
        self.assertFalse(zone0((1,8000,0,0)))

    def test_actual_width(self):
        self.assertEqual(room([(0,0,100,100),(1,2,8010,8010),(2,0,55,55)],1),"budget")
        self.assertEqual(room([(0,0,100,100),(1,2,8010,8010),(2,8,62,62)],1),"fits_one_more")
        self.assertEqual(room([(0,0,100,100),(1,2,8010,8010)],1),"all")

    def test_separate_delayed_divergence(self):
        tr = Track()
        layout = [(0,0,120,120),(1,2,222,222)]
        x,y = [(1,120,0,0),(1,220,1,2)],[(1,120,0,0),(2,472,1,2)]
        tr("64",0,0,"same_span_height",x,y,[layout,layout],[8,1,2],[8,1,2,4],False)
        self.assertEqual(tr.by_arm["64"]["follow"]["both_zone_zero_solo"],1)
        self.assertEqual(tr.by_arm["64"]["suffix"]["after_3"],1)
        tr("64",0,0,"same_span_height",x,y,[layout,layout],[8,1],[8,1],False)
        self.assertEqual(tr.by_arm["64"]["follow"]["aligned"],1)


if __name__ == "__main__":
    unittest.main()
