from unittest.mock import patch
import unittest

import audit349 as a


class AuditProtocol(unittest.TestCase):
    def entry(self,pool):
        return dict(source=a.c.S342,arm="native",formal=False,pool=pool,
                    automatic_pool=pool!=892,launch=a.PIN,argv=["serve"],order_hash="order",
                    common="common",base_env="base",plugins={"entry":"hash"})

    def test_only_override_is_removed_before_comparison(self):
        with patch.object(a.c,"profile",side_effect=lambda args,k:[args,k]):
            pure = self.entry(924)
            capped = self.entry(892)
            capped["argv"] += [a.c.n.OPTION,"892"]
            self.assertEqual(a.protocol(pure,"ctrl345-q64"),a.protocol(capped,"ctrl345-kv64"))
            with self.assertRaises(ValueError):
                a.protocol(capped,"ctrl345-q64")
            self.assertNotEqual(a.protocol(pure,"ctrl345-q64"),
                                a.protocol(dict(capped,order_hash="other"),"ctrl345-kv64"))

    def test_do_not_silently_allow_overrides(self):
        for row in [dict(self.entry(924),argv=[a.c.n.OPTION,"924"]),
                    dict(self.entry(924),automatic_pool=False), dict(self.entry(924),formal=True)]:
            with self.assertRaises(ValueError):
                a.protocol(row,"ctrl345-q64")


if __name__=="__main__":
    unittest.main()
