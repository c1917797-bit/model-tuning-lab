import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
from stage_online import online_sources
from audit_free import accept


class StandIn:
    def _reserve_prefill_lookahead(self, request, start, n):
        return min(12, n)

    def schedule(self, throttle_prefills=False):
        if self.fail:
            raise RuntimeError("engine error")
        calls = [self._reserve_prefill_lookahead(r, r.num_computed_tokens, 16)
                 for r in self.running + self.waiting]
        return NS(total_num_scheduled_tokens=0 if self.empty else sum(calls), calls=calls)


with patch.dict(sys.modules, {"vllm.v1.core.sched.async_scheduler": NS(AsyncScheduler=StandIn)}):
    from online_prefill import PrefillFirst


class Online(unittest.TestCase):
    def setUp(self):
        s = self.s = PrefillFirst()
        s.max_num_running_reqs = 2
        s.running = [NS(num_computed_tokens=64, num_prompt_tokens=64)]
        s.waiting = [NS(num_computed_tokens=32, num_prompt_tokens=64)]
        s.fail = s.empty = False

    def test_deferral_is_bounded(self):
        s = self.s
        for _ in range(16):
            self.assertEqual(s.schedule().calls, [0,12])
        self.assertEqual(s.schedule().calls, [12,12])
        self.assertEqual(s.schedule().calls, [0,12])

    def test_no_slot_or_throttle(self):
        s = self.s
        self.assertEqual(s.schedule(True).calls[0],12)
        s.max_num_running_reqs = 1
        self.assertEqual(s.schedule().calls[0],12)
        s.waiting.clear()
        self.assertEqual(s.schedule().calls,[12])

    def test_no_progress(self):
        self.s.empty = True
        self.assertEqual(self.s.schedule().calls[0],0)
        self.assertEqual(self.s.schedule().calls[0],12)

    def test_partial_and_exception(self):
        s = self.s
        s.running.append(s.waiting.pop())
        self.assertEqual(s.schedule().calls,[0,12])
        s.fail = True
        with self.assertRaises(RuntimeError):
            s.schedule()
        self.assertFalse(s._isolate)

    def test_compilation(self):
        src = online_sources(Path(__file__).parent)
        for f, data in src.items():
            compile(data, f, "exec")
        launch = src["hypic_auto_service.py"]
        self.assertNotIn("--no-enable-chunked-prefill",launch)
        self.assertIn('online_prefill.PrefillFirst',launch)
        self.assertNotIn("cache_salt",src["compare_long.py"])
        self.assertNotIn("release.jsonl",src["compare_trace.py"])

    def test_cold_boundary(self):
        entry = dict(states={16384:dict(changed=0),32768:dict(changed=0)},exact=True,logits=None)
        wave = dict(exact=8,same_first_five=8,cases={"30":entry})
        result = dict(protocol="online",arm="A",single=entry,cold=entry,
                      repeat=wave,candidate_repeat=wave,pair1=wave,pair2=wave)
        accept(result)
        entry["states"][16384]["changed"] = 1
        with self.assertRaises((ValueError,RuntimeError,AssertionError,SystemExit)):
            accept(result)


if __name__ == "__main__":
    unittest.main()
