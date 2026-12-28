import unittest

from gap335 import observe, peak


class GapTest(unittest.TestCase):
    def test_only_accepted_queue(self):
        # The longest poll is invisible to the scheduler at the second drain.
        row=observe([0,5,11,7,30],[10,19,30,50,100],3,1)
        self.assertEqual((row["poll"],row["interval"],row["agree"]),(1,2,False))
        self.assertEqual((row["interval_max_ns"],row["poll_max_ns"]),(20,11))

    def test_single_or_no_data(self):
        self.assertIsNone(observe([10,14],[1,20],1,1))
        self.assertIsNone(observe([10,14,10],[1,20,45],2,2))
        self.assertIsNone(peak([5,5]))
        self.assertIsNone(peak([0]))

    def test_shift(self):
        obs=observe([100,51,2,33],[800,900,930,980],3,1)
        self.assertEqual((obs["poll"],obs["interval"],obs["agree"]),(2,2,True))
        with self.assertRaises(ValueError):
            observe([1,1,1],[10,12,11],2,1)


if __name__=="__main__":
    unittest.main()
