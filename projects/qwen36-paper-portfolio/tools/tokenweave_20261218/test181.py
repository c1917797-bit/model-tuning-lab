"""An identical free result must never request a second service."""
import unittest
import after181 as a


class Continuation(unittest.TestCase):
    def sample(self,n):
        changes=[dict(key=str(j)) for j in range(32-n)]
        proof=dict(pids=[10,11,12,13],resident=692,projection_rows=[7980,7982],
                   input_checks=1512,output_checks=1512)
        return (dict(profile=64,owner=a.PARENT,wheel=a.diag.WHEEL,diagnostic_only=True,
                     formal=False,peak=32,proof=proof,
                     vs_native=dict(measured_exact=n,first_differences=changes)),
                dict(matched=n,changes=changes),dict(vs_native=dict(matched=n)))

    def test_exact(self):
        self.assertEqual(a.decision(*self.sample(32)),"free-identical-no-new-job")

    def test_partial(self):
        self.assertEqual(a.decision(*self.sample(30)),"native-order-control")

    def test_coverage(self):
        for field,value in (("resident",691),("pids",[1,2,3,3]),("input_checks",1511)):
            data=self.sample(30)
            data[0]["proof"][field]=value
            with self.assertRaises(ValueError):
                a.decision(*data)

    def test_repeat_key(self):
        data=self.sample(30)
        data[1]["changes"][1]["key"]="0"
        with self.assertRaises(ValueError):
            a.decision(*data)

    def test_mismatch(self):
        data=self.sample(30)
        data[2]["vs_native"]["matched"]=31
        with self.assertRaises(ValueError):
            a.decision(*data)

    def test_unrelated_source(self):
        data=self.sample(30)
        data[0]["owner"]="old"
        with self.assertRaises(ValueError):
            a.decision(*data)
