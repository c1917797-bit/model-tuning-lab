import tempfile
from pathlib import Path
import unittest
from fair228 import attach, LIMIT, ROW, TARGET, verify


class Runtime:
    def __init__(self):
        self.value=0.005

    def getswitchinterval(self):
        return self.value

    def setswitchinterval(self,value):
        self.value=value


class Fairness(unittest.TestCase):
    def test_only_first_and_restore_on_exception(self):
        rows=[]
        clock=Runtime()
        class Engine:
            def get_request_counts(self):
                return self.state
            def _process_engine_step(self):
                if self.fail:
                    raise ArithmeticError
                return clock.value
        e=Engine()
        e.scheduler=e
        e.fail=False
        for _ in range(2):
            attach(Engine,lambda *x:rows.append(x),clock)
        for state,value in [((0,0),0.005),((2,0),0.005),((1,2),0.005),((0,3),TARGET)]:
            e.state=state
            self.assertEqual(value,e._process_engine_step())
            self.assertEqual(0.005,clock.value)
        self.assertEqual(len(rows),1)
        e.fail=True
        with self.assertRaises(ArithmeticError):
            e._process_engine_step()
        self.assertEqual(clock.value,0.005)

    def test_audit(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            p=root/"switch.bin"
            for t in (0.005,TARGET):
                p.write_bytes(ROW.pack(7,1,1,5,0.005,TARGET,t)+bytes(ROW.size*(LIMIT-1)))
                if t==0.005:
                    self.assertEqual(verify(root,1)["pid"],7)
                else:
                    with self.assertRaises(ValueError):
                        verify(root,1)
                with self.assertRaises(ValueError):
                    verify(root,2)
