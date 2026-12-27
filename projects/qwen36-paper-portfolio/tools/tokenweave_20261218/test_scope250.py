"""Static S250 regression checks, including drift inside non-selected branches."""
import unittest

import scope250 as s


class Scope(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old, cls.new = (s.snapshot(v) for v in s.PINS)

    def test_selected_streams(self):
        obj = s.compare(self.old, self.new)
        self.assertEqual(len(obj["identical_modules"]), 5)
        for key in ("formal", "accepted", "timing_inherited", "quality_inherited", "state_proven"):
            self.assertFalse(obj[key])
        self.assertTrue(obj["static_only"])
        profile = dict(route="profile_stream", buffers=6)
        oracle = dict(route="with_oracle_workspace", buffers=6)
        post = dict(route="_install_long_workspace", buffers=12)
        self.assertEqual(obj["paths"], {
            "33280/measure": dict(stream_changed=False, before=profile, after=profile),
            "33280/verify": dict(stream_changed=False, before=oracle, after=oracle),
            "66048/verify": dict(stream_changed=False, before=oracle, after=oracle),
            "66048/measure": dict(stream_changed=True, before=profile, after=post),
        })

    def test_wheel_and_module_identity(self):
        with self.assertRaisesRegex(ValueError, "wheel digest"):
            s.wheel(b"wrong", "0.2.1")
        with self.assertRaisesRegex(ValueError, "module list"):
            s.compare(self.old, {**self.new, "extra.py": b""})
        for name in s.MODULES:
            with self.subTest(name=name), self.assertRaises(ValueError):
                s.compare(self.old, {**self.new, name: self.new[name] + b"\n"})

    def test_reject_undeclared_changes(self):
        for name, old, new in [
            ("__init__.py", b"limit == 66048", b"limit == 33280"),
            ("__init__.py", b"0.2.1 max_model_len", b"0.2.9 max_model_len"),
            ("tw_live.py", b"before < size", b"before <= size"),
            ("tw_live.py", b"    elif extended:", b"    elif not extended:"),
            ("tw_live.py", b"12 if extended and not verify", b"12 if extended or not verify"),
            ("tw_live.py", b"with_oracle_workspace(NPUModelRunner", b"skip(NPUModelRunner"),
            ("tw_live.py", b"size=min(8064", b"size=min(4096"),
        ]:
            with self.subTest(fragment=old):
                data = self.new[name]
                self.assertEqual(data.count(old), 1)
                with self.assertRaises(ValueError):
                    s.compare(self.old, {**self.new, name: data.replace(old, new)})
