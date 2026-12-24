from pathlib import Path
import unittest
import equivalence178 as eq


class ProfileAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root=Path(__file__).resolve().parents[2]/"plugin/q38_weave/wheels"
        cls.old={k:eq.wheel(root,f"0.1-{k}") for k in (32,64)}
        cls.new=eq.wheel(root,"0.2.0")

    def test_scoped(self):
        for k in (32,64):
            r=eq.compare(self.old[k],self.new,k)
            self.assertEqual((r["pipeline"],r["vtc"]),(7 if k==32 else 8,14))
            self.assertFalse(r["timing_credit"] or r["accuracy_credit"] or r["runtime_proof"])

    def test_change_in_pipeline(self):
        m="tw_live.py"
        changed=self.new[m].replace(b"if n<7168",b"if n<7180")
        for k in (32,64):
            with self.assertRaisesRegex(ValueError,"pipeline definitions"):
                eq.compare(self.old[k],{**self.new,m:changed},k)

    def test_weight_payload(self):
        with self.assertRaisesRegex(ValueError,"weight packer"):
            eq.compare(self.old[64],{**self.new,"pack38.py":b"modified"},64)

    def test_shape_guard(self):
        v="vtc22.py"
        src=self.new[v].replace(b"guarded and tuple(shape)",b"not guarded and tuple(shape)")
        live=self.new["tw_live.py"].replace(eq.sha256(self.new[v]).hexdigest().encode(),
                                           eq.sha256(src).hexdigest().encode())
        for k in (32,64):
            with self.assertRaisesRegex(ValueError,"missing or ambiguous site"):
                eq.compare(self.old[k],{**self.new,v:src,"tw_live.py":live},k)


if __name__=="__main__":
    unittest.main()
