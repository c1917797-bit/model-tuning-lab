"""CPU tests for the exception path only. No driver is loaded on import."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock
import recent96 as r


class Reading(unittest.TestCase):
    def test_same_exception(self):
        with TemporaryDirectory() as path:
            out = Path(path)/"error"
            exc = RuntimeError(r.ERROR)
            call, read = Mock(side_effect=exc), Mock(return_value=b"detail")
            with self.assertRaises(RuntimeError) as found:
                r.inspect_call(call,read,out)(7)
            self.assertIs(found.exception,exc)
            call.assert_called_once_with(7)
            read.assert_called_once_with()
            self.assertEqual(out.read_bytes(),b"detail")

    def test_none(self):
        with TemporaryDirectory() as path:
            out = Path(path)/"error"
            call, read = Mock(side_effect=RuntimeError(r.ERROR)), Mock(return_value=None)
            with self.assertRaises(RuntimeError):
                r.inspect_call(call,read,out)()
            self.assertEqual(out.read_bytes(), b"No recent ACL error text")

    def test_unrelated(self):
        read = Mock()
        self.assertEqual(r.inspect_call(lambda x:x,read,None)(4),4)
        with self.assertRaisesRegex(RuntimeError, "unrelated"):
            r.inspect_call(Mock(side_effect=RuntimeError("unrelated")),read,None)()
        read.assert_not_called()


if __name__=="__main__":
    unittest.main()
