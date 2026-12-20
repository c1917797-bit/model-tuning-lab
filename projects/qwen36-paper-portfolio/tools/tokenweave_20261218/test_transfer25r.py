import unittest
from unittest.mock import patch
import numpy as np
import transfer25r as transfer


class Transfer(unittest.TestCase):
    def test_signature_needs_both_widths(self):
        rows={7186:[b"a"]*7186,7188:[b"a"]*7188}
        rows[7188][2689]=b"b"
        with patch.object(transfer.kp,"expand",side_effect=lambda xs:xs):
            labels=transfer.joint([rows]*4)
        self.assertNotEqual(labels[7186][2687],labels[7188][2689])
        self.assertEqual(labels[7186][2687],labels[7188][2687])

    def test_logical_row_wrap_and_counterexample(self):
        a=np.zeros((2700,24),dtype=np.int16)
        b=a.copy()
        b[0,0]=1
        b[2669,14]=-32768
        b[-1,0]=2
        labels=[0]*2672+[1]*30
        result=transfer.analyze(labels,a,b,2,1)
        self.assertEqual(result["changed_total"],3)
        self.assertEqual(result["changed_same"],1)
        self.assertTrue(result["probe_changed"])
