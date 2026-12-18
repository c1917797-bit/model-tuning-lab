"""Exercise the opt-in serving hooks locally without importing vLLM or torch."""
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import gdn_candidate as candidate
from test_probe import T, arguments, norm


def step(*counts):
    return SimpleNamespace(num_scheduled_tokens=dict(enumerate(counts)),
                           scheduled_spec_decode_tokens={i:[1] for i,n in enumerate(counts) if n==2})


class CandidateTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(tmp.cleanup)
        self.dest = Path(tmp.name)/"receipt.json"
        self.q,self.k,self.v,self.g,self.b,self.state,self.meta = arguments(11)
        self.layout = candidate.implementation("gdn_prefill_probe")
        self.calls = []
        self.after = None
        self.fail = False

        def native(*args):
            self.calls.append("native")
            return self.v, self.state

        self.owner = type("Adaptor", (), {"fla_gdn_prefill": staticmethod(native)})
        self.runner = SimpleNamespace(execute_model=self.run_model)

    def kernel(self, *args, **kwargs):
        self.calls.append("candidate")
        if self.fail:
            raise RuntimeError("injected failure")
        return self.v, kwargs["initial_state"]

    def forward(self):
        return self.owner.fla_gdn_prefill(self.q, self.k, self.v, self.g, self.b, self.state,
                                           0.125, self.meta, self.kernel)

    def run_model(self, schedule):
        result = self.forward()
        if self.after:
            self.after(schedule)
        return result

    def install(self, split=None):
        candidate.install(self.runner, self.owner, T, norm, self.layout, self.dest,
                          dict(rank=0, plugin="test"), split)

    def test_once_and_guard(self):
        self.install()
        self.forward()
        self.runner.execute_model(step(2,2))
        self.meta.keep_meta = []
        self.runner.execute_model(step(11))
        self.meta.keep_meta = None
        original = self.q
        self.q = self.q.contiguous()
        self.runner.execute_model(step(11))
        self.q = original
        self.assertFalse(self.dest.exists())
        with patch.object(self.layout, "paired", side_effect=AssertionError), \
                patch.object(self.layout, "exact", side_effect=AssertionError):
            for _ in range(3):
                self.runner.execute_model(step(11,2))
        self.assertEqual(self.calls, ["native"]*4 + ["candidate"]*3)
        info = json.loads(self.dest.read_bytes())
        self.assertTrue(info["head_first"])
        self.assertFalse(info["split"])
        self.assertEqual(info["scheduled"], 13)
        self.assertEqual(info["q"], list(self.q.shape))
        self.assertEqual(list(self.dest.parent.iterdir()), [self.dest])

    def test_no_retry_after_failure(self):
        self.install()
        self.fail = True
        with self.assertRaisesRegex(RuntimeError, "injected failure"):
            self.runner.execute_model(step(11))
        self.assertFalse(self.dest.exists())
        self.assertEqual(self.calls, ["candidate"])
        self.fail = False
        self.after = lambda _: self.assertTrue(False, "downstream failure")
        with self.assertRaisesRegex(AssertionError, "downstream failure"):
            self.runner.execute_model(step(11))
        self.assertFalse(self.dest.exists())
        self.assertEqual(self.calls, ["candidate"]*2)

    def test_split_needs_verified_trace_and_real_combined_hit(self):
        with self.assertRaises(ValueError):
            candidate.optional_split(str(self.dest.parent))
        self.assertEqual(candidate.optional_split(None), (None,None))

        def arm(active):
            def mark(s):
                if s.scheduled_spec_decode_tokens:
                    active()["split"] = True
            self.after = mark

        self.install(arm)
        self.runner.execute_model(step(11))
        self.assertFalse(self.dest.exists())
        self.runner.execute_model(step(11,2))
        self.assertTrue(json.loads(self.dest.read_bytes())["split"])

    def test_disabled_and_conflicts(self):
        key = candidate.PREFIX
        with patch.dict(os.environ, {}, clear=True):
            candidate.register()
            os.environ[key] = "0"
            candidate.register()
            os.environ[key] = "1"
            with self.assertRaisesRegex(RuntimeError, "absolute"):
                candidate.register()
            os.environ[key+"_OUT"] = str(self.dest.parent)
            os.environ["GDN_PREFILL_MODE"] = "verify"
            with self.assertRaisesRegex(RuntimeError, "diagnostic"):
                candidate.register()
        self.dest.write_bytes(b"old")
        with self.assertRaisesRegex(RuntimeError, "fresh"):
            self.install()
        self.assertEqual(self.dest.read_bytes(), b"old")


if __name__ == "__main__":
    unittest.main()
