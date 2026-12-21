"""Offline rejection checks for ordered packing and three native generations."""
from pathlib import Path
import unittest
from unittest.mock import patch

import native_spread28 as spread
import stack28 as stack


class ThreeOrders(unittest.TestCase):
    def test_partition(self):
        rows=[[None,None,None]]*16+[[None,1,1]]*6+[[1,None,1]]*2+[[1,1,None]]*3+[[2,2,1]]*5
        result=spread.summary(rows)
        self.assertEqual([result[k] for k in ("capture_vs_large_order","capture_vs_small_order",
                         "large_vs_small_order","all_equal","neither","three_distinct")],[22,18,19,16,8,5])
        with self.assertRaises(ValueError):
            spread.summary(rows[:-1])
        with self.assertRaises(ValueError):
            spread.summary(rows[:-1]+[[1,None,None]])

    def test_long_observer(self):
        import long28
        namespace={"__file__":"tw_observe.py"}
        source=long28.p.blob(long28.HERE/"tw_observe.py")
        body=long28.render(source)
        self.assertTrue(body.startswith(long28.p.render(source)))
        exec(body,namespace)
        self.assertEqual(stack.sha(namespace["_PACK28_SRC"]),stack.PINS["pack28.py"])
        self.assertNotEqual(namespace["register"],namespace["_before_pack28"])
        self.assertNotIn("pack",namespace)
        self.assertIs(long28.run.__globals__["_run"].__globals__["_run"].__globals__["expected"],long28.expected)

    def test_ordered_observer(self):
        namespace={"__file__":"tw_observe.py"}
        exec(stack.render(),namespace)
        self.assertEqual(stack.sha(namespace["_PACK28_SRC"]),stack.PINS["pack28.py"])
        self.assertNotEqual(namespace["register"],namespace["_before_pack28"])
        self.assertNotIn("pack",namespace)
        with patch.dict(stack.PINS,{"pack28.py":"1"*64}):
            with self.assertRaises(ValueError):
                stack.render()
