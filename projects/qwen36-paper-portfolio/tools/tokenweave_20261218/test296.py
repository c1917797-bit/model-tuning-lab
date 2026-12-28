import unittest

import finish296 as f


class Watch(unittest.TestCase):
    def test_terminal_first(self):
        for live in [True, False]:
            self.assertTrue(f.status(False,True,live))
            with self.assertRaises(ValueError):
                f.status(True,True,live)
        with self.assertRaises(ValueError):
            f.status(False,False,False)
        self.assertFalse(f.status(False,False,True))

    def test_failure_is_terminal(self):
        with self.assertRaises(ValueError):
            f.status(True,False,True)


if __name__ == "__main__":
    unittest.main()
