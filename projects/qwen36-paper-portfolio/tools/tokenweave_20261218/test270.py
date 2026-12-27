import unittest
from control268 import eligible


class WireProfile(unittest.TestCase):
    def test_native_apc(self):
        for k,apc,ok in ((32,516096,True),(32,0,False),(32,516095,False),
                         (64,0,True),(64,516096,False),(16,0,False)):
            with self.subTest(k=k,apc=apc):
                self.assertEqual(eligible(dict(profile=k,arm="a1",apc=apc,pool=924)),ok)
        self.assertFalse(eligible(dict(profile=64,arm="a1",apc=0,pool=923)))

    def test_owner_for_resumed_jobs(self):
        from unittest.mock import patch
        import resume270 as r
        for arm in ("a2","b1"):
            def inspect(k,a,key):
                self.assertEqual(r.base.name(k,a),r.name(k,arm))
                raise LookupError("verified")
            with patch.object(r.base,"inspect",inspect),self.assertRaisesRegex(LookupError,"verified"):
                r.audit(arm,"test")
            self.assertIsNot(r.base.name,r.name)

    def test_no_relaxation(self):
        c=dict(matched=32,same_http_rank=32,first_geometry_delta=None)
        for k,apc in ((32,516096),(64,0)):
            for arm in ("a2","b1"):
                r=dict(profile=k,apc=apc,pool=924,arm=arm,comparison=c,all_packets=True)
                self.assertTrue(eligible(r))
                self.assertFalse(eligible(dict(r,all_packets=False)))
                for change in (dict(matched=31),dict(same_http_rank=31),dict(first_geometry_delta=1)):
                    self.assertFalse(eligible(dict(r,comparison=dict(c,**change))))
