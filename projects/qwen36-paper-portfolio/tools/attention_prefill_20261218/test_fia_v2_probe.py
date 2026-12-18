"""CPU fixtures for the diagnostic protocol. These cannot establish Ascend support."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest

import torch

import audit_fia_v2 as audit
import fia_v2_probe as plugin


class Event:
    counter = 0

    def __init__(self, enable_timing):
        assert enable_timing

    def record(self):
        self.pos = Event.counter
        Event.counter += 1

    def synchronize(self):
        pass

    def elapsed_time(self, other):
        return float(other.pos - self.pos)


class Tests(unittest.TestCase):
    def setUp(self):
        self.torch = NS(npu=NS(Event=Event), bfloat16=torch.bfloat16,
                        int16=torch.int16, equal=torch.equal)
        self.q = torch.zeros((5, 6, 256), dtype=torch.bfloat16)
        k = torch.ones((2, 128, 256), dtype=torch.bfloat16)
        self.args = dict(query=self.q, key=k, value=k.clone(), block_size=128, head_size=256,
                         block_table=torch.tensor([[0], [1]], dtype=torch.int32),
                         atten_mask=torch.ones((8, 8), dtype=torch.bool),
                         actual_seq_lengths=[2, 5], actual_seq_lengths_kv=[124, 120],
                         num_heads=6, num_key_value_heads=1, scale=0.0625, sparse_mode=3,
                         input_layout="TND", current_key=k, current_value=k, key_cache=k,
                         value_cache=k, is_prefill_no_cache=False,
                         attn_metadata=NS(num_actual_tokens=5, num_prefills=1, num_decodes=1, causal=True))
        self.logs = []
        self.native = []
        self.order = []

    def v1(self, **kw):
        self.order.append("A")
        out = self.q.clone(), None
        self.native.append(out)
        return out

    def v2(self, **kw):
        self.order.append("B")
        for key in ("query", "key", "value", "block_table", "atten_mask"):
            self.assertIs(kw[key], self.args[key])
        self.assertIs(kw["actual_seq_qlen"], self.args["actual_seq_lengths"])
        self.assertIs(kw["actual_seq_kvlen"], self.args["actual_seq_lengths_kv"])
        self.assertEqual((kw["softmax_scale"], kw["sparse_mode"], kw["block_size"]),
                         (0.0625, 3, 128))
        return self.q.clone(), None

    def run_mixed(self, mode, frames):
        probe = plugin.Probe(mode, self.v1, self.v2, self.torch, self.logs.append)
        for i in range(16*frames):
            start = len(self.native)
            self.assertIs(probe.invoke(self.args), self.native[start])
        head = dict(event="init", mode=mode, plugin=plugin.digest(plugin.__file__),
                    backend=plugin.BACKEND, adaptor=plugin.ADAPTOR)
        return [dict(rank=0, **row) for row in [head] + self.logs]

    def test_orders_and_audit(self):
        rows = self.run_mixed("sample", 2)
        self.assertEqual("".join(self.order), "ABBA"+"A"*16+"BAAB"+"A"*14)
        frames, samples = audit.rank_data(rows, 0, "sample", rows[0]["plugin"])
        self.assertEqual(len(frames), 2)
        self.assertEqual(samples, [{"AB": (1., 1.), "BA": (1., 1.)}])
        for bad in (rows[:-1], [rows[0]] + rows[2:] + [rows[1]], rows[:1]):
            with self.assertRaises(RuntimeError):
                audit.rank_data(bad, 0, "sample", rows[0]["plugin"])
        for bad in ({"ms": [0., 1., 1., 1.]}, {"exact": False}, {"order": "BAAB"}):
            edited = deepcopy(rows)
            edited[1].update(bad)
            with self.assertRaises(RuntimeError):
                audit.rank_data(edited, 0, "sample", rows[0]["plugin"])

    def test_fail_closed(self):
        def wrong(**kw):
            bad, _ = self.v2(**kw)
            bad[0, 0, 1] = -0.
            return bad, None
        p = plugin.Probe("full", self.v1, wrong, self.torch, self.logs.append)
        with self.assertRaisesRegex(RuntimeError, "word=1"):
            p.invoke(self.args)
        self.assertEqual(self.logs[-1]["event"], "failure")
        with self.assertRaisesRegex(RuntimeError, "option"):
            p.invoke(dict(self.args, pre_tokens=16))
        with self.assertRaisesRegex(RuntimeError, "geometry"):
            p.invoke(dict(self.args, block_size=896))

    def test_end_to_end_and_stale_rank(self):
        mode = "full"
        rows = self.run_mixed(mode, 5)
        self.assertEqual(sum(r.get("exact") is True for r in rows), 80)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "candidate"
            trace = root / "q38_fia_v2"
            trace.mkdir(parents=True)
            (root / "site").mkdir()
            (root / "site" / "fia_v2_probe.py").write_bytes(Path(plugin.__file__).read_bytes())
            spec = json.loads(Path(__file__).with_name("fia_v2_full.json").read_bytes())
            plan = dict(arm="B", formal_comparison=False, spec=spec,
                        plugin_env=dict(Q38_FIA_V2_MODE=mode, Q38_FIA_V2_TRACE=str(trace)),
                        plugin_hashes={"fia_v2_probe.py": rows[0]["plugin"]})
            (root / "ENTRY_PLAN.json").write_text(json.dumps(plan))
            (root.parent / "exit_code").write_text("0")
            (root / "server.stderr").write_text("")
            line = ("Iteration({}): 1 context requests, 3 context tokens, 1 generation requests, "
                    "2 generation tokens, iteration elapsed time: 100 ms\n")
            (root / "server.stdout").write_text("".join(line.format(i) for i in range(5)))
            for rank in range(4):
                path = trace / f"rank-{rank}.jsonl"
                rows[0]["pid"] = 1234 + rank
                path.write_text("".join(json.dumps(dict(r, rank=rank))+"\n" for r in rows))
            result = audit.audit(root)
            self.assertEqual(result["checked_calls_per_rank"], 80)
            self.assertEqual(result["rank_order_timing"][0]["BA"]["median_v2_over_v1"], 1.)
            path.write_text("\n".join(path.read_text().splitlines()[:-16]))
            with self.assertRaisesRegex(RuntimeError, "server"):
                audit.audit(root)


if __name__ == "__main__":
    unittest.main()
