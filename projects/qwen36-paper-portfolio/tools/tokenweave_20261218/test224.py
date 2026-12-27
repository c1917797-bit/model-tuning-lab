import unittest
from unittest.mock import patch
import pool224 as p


class Natural(unittest.TestCase):
    def test_only_capacity(self):
        opt=p.n.OPTION
        base=["vllm","serve","--port","123"]
        full=base+[opt,"924"]
        self.assertEqual(p.natural(full),base)
        self.assertEqual(full,base+[opt,"924"])
        for bad in [base,base+[opt,"892"],[opt+"=892"]+full,[opt,"892"]+full]:
            with self.assertRaises((ValueError,RuntimeError,AssertionError)):
                p.natural(bad)

    def test_natural(self):
        for v in (892,924,925):
            with patch.object(p,"CAPACITY",return_value=v) as f:
                if v==924:
                    self.assertEqual(p.capacity("d",64,924),924)
                else:
                    with self.assertRaises((ValueError,RuntimeError,AssertionError)):
                        p.capacity("d",64,924)
                f.assert_called_once_with("d",64)
