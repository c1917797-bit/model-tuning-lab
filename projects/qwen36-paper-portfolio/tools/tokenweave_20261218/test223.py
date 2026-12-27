"""Complete-prompt FIFO bound on the second mixed step."""
import unittest
from capacity223 import bound


class BudgetTest(unittest.TestCase):
    def test_limit_includes_decode(self):
        sizes = [301]+[800]*10+[62,1]
        steps = [(1,301,0,0),(11,8062,1,2)]
        self.assertEqual(bound(sizes,steps,0),dict(observed=11,capacity=11,used=8064,next_total=8065))
        self.assertEqual(bound(sizes,[steps[0],(3,2400,1,2)],0)["capacity"],11)

    def test_incomplete_block_or_partial(self):
        steps = [(1,345,0,0),(1,240,1,2)]
        self.assertIsNone(bound([345,240,896],steps,0))
        self.assertIsNone(bound([345,241,133],steps,0))
        self.assertIsNone(bound([345,240,133],steps,896))
        self.assertIsNone(bound([345,240,133],[steps[0],(1,240,1,1)],0))
        self.assertIsNone(bound([345,240,133],[(2,585,0,0),steps[1]],0))
        self.assertIsNone(bound([345,240],steps,0)["next_total"])
