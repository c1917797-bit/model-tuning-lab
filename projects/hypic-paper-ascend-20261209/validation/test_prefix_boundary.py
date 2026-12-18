"""CPU-only tests for the HYPIC prefix worker. No vLLM or accelerator required.

Use Python 3.10+ and torch. Only this test's local module gets an equivalent
two-sequence strict zip on Python 3.9. The KV fixture uses byte data to keep
memory bounded at the full 16K prefix and 256-wide heads.
"""
import ctypes
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import torch


SOURCE = (Path(__file__).resolve().parents[1]
          / "monkeypatch/hypic-prefix/hypic_prefix/boundary.py")
SPEC = importlib.util.spec_from_file_location("prefix_boundary_test_target", SOURCE)
target = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(target)
if sys.version_info < (3, 10):
    def strict_zip(a, b, *, strict):
        if strict and len(a) != len(b):
            raise ValueError("zip arguments have different lengths")
        return zip(a, b)

    target.zip = strict_zip

N = 16384
IDS = list(range(N * 2))
SHA = hashlib.sha256(struct.pack("<16384I", *IDS[:N])).hexdigest()


def request(rid, computed=0, tokens=IDS, **extra):
    return NS(req_id=rid, prompt_token_ids=tokens, num_computed_tokens=computed, **extra)


def schedule(*rows, count=N):
    return NS(scheduled_new_reqs=list(rows), num_scheduled_tokens={r.req_id: count for r in rows})


class Cache:
    """Distinct, hashable layer identities, with per-layer state tensors."""


def layer(i):
    module = Cache()
    if i % 4 == 3:
        module.layer_name = f"fa.{i}"
        # Views suffice for metadata tests. Materialize distinct pages only for the copy test.
        module.shape = (258, 1, 128, 256) if i % 8 == 3 else (258, 128, 1, 256)
        module.kv_cache = tuple(torch.zeros(1, device="cpu", dtype=torch.uint8).expand(module.shape)
                                for _ in range(2))
        return NS(layer_type="full_attention", self_attn=NS(attn=module))
    module.prefix = f"gdn.{i}"
    module.kv_cache = (torch.zeros(9, 3, 7, device="cpu", dtype=torch.bfloat16),
                       torch.zeros(9, 2, 3, 5, device="cpu", dtype=torch.float32))
    return NS(layer_type="linear_attention", linear_attn=module)


class Runner:
    def __init__(self):
        self.speculative_config = None
        self.cache_config = NS(enable_prefix_caching=False, mamba_cache_mode="none")
        self.vllm_config = NS(parallel_config=NS(pipeline_parallel_size=1, data_parallel_size=1))
        self.model = NS(language_model=NS(model=NS(layers=[layer(i) for i in range(64)])))
        self.compilation_config = NS(cudagraph_mode="mock")
        self.native = Mock(return_value="native result")

    def execute_model(self, step, *args, **kwargs):
        return self._model_forward(step, *args, **kwargs)

    def _model_forward(self, *args, **kwargs):
        return self.native(*args, **kwargs)


class BoundaryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, previous)

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "tickets" / "1").mkdir(parents=True)
        self.context = NS(attn_metadata={})
        self.runner = Runner()
        self.npu = NS(current_device=Mock(return_value=1), synchronize=Mock())

        def device(logical, ptr):
            self.assertEqual(logical, 1)
            ctypes.cast(ptr, ctypes.POINTER(ctypes.c_int32)).contents.value = 17
            return 0

        modules = {
            "vllm.distributed": NS(get_tp_group=lambda: NS(rank_in_group=1, world_size=4)),
            "vllm.forward_context": NS(get_forward_context=lambda: self.context),
        }
        acl = NS(aclrtGetPhyDevIdByLogicDevId=device)
        for mock in (patch.dict(sys.modules, modules),
                     patch.dict(os.environ, X_PREFIX_DIR=str(self.root), HYPIC_TRACE="1"),
                     patch.object(torch, "npu", self.npu, create=True),
                     patch.object(target, "ctypes", NS(c_int32=ctypes.c_int32, byref=ctypes.byref,
                                                      CDLL=Mock(return_value=acl)))):
            mock.start()
            self.addCleanup(mock.stop)
        target.attach(self.runner)
        self.bridge = self.runner._hypic_prefix
        self.addCleanup(self.bridge.log.close)
        self.ready = self.root / "slot-0-rank-1.ready"

    def ticket(self, rid, value=SHA, *, slot=0, epoch=1, mode="hot", n=N):
        name = hashlib.sha256(rid.encode()).hexdigest()
        path = self.root / "tickets" / "1" / name
        path.write_text(json.dumps(dict(prefix=value, slot=slot, epoch=epoch, mode=mode, tokens=n)),
                        encoding="ascii")
        return path

    def fake_cache(self):
        self.bridge.entries[0] = target.Snapshot(target.Prefix(0, 1, SHA, N), {})

    def events(self):
        return [json.loads(line) for line in (self.root / "worker-1.jsonl").read_bytes().splitlines()]

    def arrange(self, hot):
        # Logical row 0 is decoding, 2 is an unrelated prefill. The selected
        # requests are deliberately in the opposite order to the packed rows.
        self.runner.input_batch = NS(
            req_id_to_index={"decode": 0, "b": 1, "other": 2, "a": 3, "seed": 3},
            num_computed_tokens_cpu=[N + 7, N if hot else 0, 0, N if hot else 0],
        )
        self.tables, self.states = [], []
        for i in range(2):
            table = torch.zeros((4, 129), dtype=torch.int32, device="cpu")
            table[3, :128] = torch.arange(1, 257, 2, device="cpu")
            table[1, :128] = torch.arange(2, 257, 2, device="cpu")
            if hot:
                table[:, :128] = table[:, :128].roll(17, dims=1)
            if i:
                table[:, :128] = table[:, :128].flip(1)
            table[:, 128] = 257
            self.tables.append(table)
            self.states.append(NS(
                num_decodes=1, num_prefills=3, num_spec_decodes=0,
                prefill_state_indices=torch.tensor([5, 4, 2] if not i else [7, 3, 6], device="cpu"),
                prefill_has_initial_state=torch.tensor([hot, False, hot], device="cpu"),
            ))
        meta = self.context.attn_metadata
        for i, module in enumerate(self.bridge.fa):
            meta[module.layer_name] = NS(block_tables=self.tables[i % 2])
        for i, module in enumerate(self.bridge.gdn):
            meta[module.prefix] = self.states[i % 2]

    def hot_step(self):
        self.arrange(True)
        self.ticket("a")
        self.ticket("b")
        return schedule(request("a", N, IDS[:-1] + [4]), request("b", N), count=300)

    def test_logical_rows_decode_offset_and_per_layer_tables(self):
        self.arrange(True)
        dest = self.bridge.destinations([target.Action(target.Prefix(0, 1, SHA, N), True, ["a", "b"])])
        for i, module in enumerate(self.bridge.fa):
            for actual, r in zip(dest[module], (3, 1)):
                self.assertTrue(torch.equal(actual, self.tables[i % 2][r, :128]))
        for i, module in enumerate(self.bridge.gdn):
            self.assertEqual(dest[module], [2, 5] if i % 2 == 0 else [6, 7])

    def test_publish_then_restore_all_128_tensors_before_suffix(self):
        self.arrange(False)
        layers = self.bridge.fa + self.bridge.gdn
        for module in self.bridge.fa:
            module.kv_cache = tuple(torch.zeros(module.shape, dtype=torch.uint8, device="cpu") for _ in range(2))

        def expected(i, j, tensor):
            if i < 16:
                values = torch.arange(1, 129, dtype=tensor.dtype, device="cpu") + (2 * i + j)
                channels = torch.arange(256, device="cpu").byte()
                return (values.view(128, 1, 1, 1) + channels).expand(128, *tensor.shape[1:])
            values = torch.arange(tensor[0].numel(), dtype=tensor.dtype, device="cpu")
            return values.view_as(tensor[0]) + (2 * i + j + 1)

        def prefill(*args):
            self.assertEqual(self.bridge.entries, {})
            self.assertFalse(self.ready.exists())
            for i, layer in enumerate(layers):
                for j, t in enumerate(layer.kv_cache):
                    if i < 16:
                        t.index_copy_(0, self.tables[i % 2][3, :128].long(), expected(i, j, t))
                    else:
                        t[2 if i % 2 == 0 else 6].copy_(expected(i, j, t))
            return "prefilled"

        self.runner.native.side_effect = prefill
        self.ticket("seed", mode="cold")
        self.assertEqual(self.runner.execute_model(schedule(request("seed"), request("b"))), "prefilled")
        self.npu.synchronize.assert_called_once_with()
        self.assertEqual(self.ready.read_text(), "1")
        self.assertFalse((self.root / "slot-0-rank-1.building").exists())
        self.assertEqual(len(self.bridge.entries[0].tensors), 64)

        def suffix(*args):
            for i, layer in enumerate(layers):
                for j, t in enumerate(layer.kv_cache):
                    original = expected(i, j, t)
                    self.assertTrue(torch.equal(self.bridge.entries[0].tensors[layer][j], original))
                    if i < 16:
                        for r in (3, 1):
                            pages = self.tables[i % 2][r, :128].long()
                            self.assertTrue(torch.equal(t.index_select(0, pages), original))
                        self.assertFalse(t[0].any().item() or t[257].any().item())
                    else:
                        selected = (2, 5) if i % 2 == 0 else (6, 7)
                        for slot in range(len(t)):
                            if slot in selected:
                                self.assertTrue(torch.equal(t[slot], original))
                            else:
                                self.assertFalse(t[slot].any().item())
                    t.zero_()  # native suffix mutation must leave the published copy unchanged
            return "suffix"

        self.runner.native.side_effect = suffix
        for layer in layers:
            for t in layer.kv_cache:
                t.zero_()
        # A nonfinite recurrent value fails the worker's first copy readback.
        # No suffix should run or consume the one-time check on this failure.
        state = self.bridge.entries[0].tensors[self.bridge.gdn[0]][1].view(-1)
        original = state[0].item()
        state[0] = float("nan")
        with self.assertRaisesRegex(RuntimeError, "readback"):
            self.runner.execute_model(self.hot_step())
        self.assertFalse(self.bridge.entries[0].checked)
        self.assertEqual(self.runner.native.call_count, 1)
        self.assertIsNone(self.bridge.active)
        state[0] = original
        for _ in range(2):
            self.assertEqual(self.runner.execute_model(self.hot_step()), "suffix")
        records = self.events()
        self.assertEqual([r["event"] for r in records], ["init", "publish", "readback", "restore", "restore"])
        self.assertEqual(records[2]["checked"], 128)
        self.assertEqual(records[1]["request"], hashlib.sha256(b"seed").hexdigest())
        self.assertEqual(records[-1]["requests"], [hashlib.sha256(r).hexdigest() for r in (b"a", b"b")])
        self.assertIsNone(self.bridge.active)

    def test_invalid_rows_and_slots_rejected_before_restore(self):
        self.fake_cache()
        for case in ("same_row", "wrong_position", "decode", "initial", "negative", "high", "alias",
                     "speculative", "kv_alias", "kv_high", "kv_negative", "short_table"):
            with self.subTest(case=case), patch.object(self.bridge, "restore") as restore:
                step = self.hot_step()
                batch, g, table = self.runner.input_batch, self.states[1], self.tables[1]
                if case == "same_row":
                    batch.req_id_to_index["b"] = 3
                elif case == "wrong_position":
                    batch.num_computed_tokens_cpu[3] = 0
                elif case == "decode":
                    batch.req_id_to_index["b"] = 0
                    batch.num_computed_tokens_cpu[0] = N
                elif case == "initial":
                    g.prefill_has_initial_state[0] = False
                elif case == "negative":
                    g.prefill_state_indices[0] = -1
                elif case == "high":
                    g.prefill_state_indices[0] = 9
                elif case == "alias":
                    g.prefill_state_indices[0] = g.prefill_state_indices[2]
                elif case == "speculative":
                    g.num_spec_decodes = 1
                elif case == "kv_alias":
                    table[1, 0] = table[3, 0]
                elif case == "kv_high":
                    table[3, 0] = 258
                elif case == "kv_negative":
                    table[3, 0] = -1
                elif case == "short_table":
                    self.context.attn_metadata[self.bridge.fa[1].layer_name].block_tables = table[:, :127].clone()
                with self.assertRaises(RuntimeError):
                    self.runner.execute_model(step)
                restore.assert_not_called()
                self.runner.native.assert_not_called()
                self.assertIsNone(self.bridge.active)

    def test_shared_metadata_checks_both_state_tensors_in_each_layer(self):
        self.fake_cache()
        last = self.bridge.gdn[-1]
        for part in (0, 1):
            step = self.hot_step()
            tensors = list(last.kv_cache)
            tensors[part] = tensors[part][:7]  # mapped slot 7 exists only in earlier layers
            with self.subTest(part=part), patch.object(last, "kv_cache", tuple(tensors)), \
                    patch.object(self.bridge, "restore") as restore:
                with self.assertRaisesRegex(RuntimeError, "GDN slot"):
                    self.runner.execute_model(step)
                restore.assert_not_called()
                self.runner.native.assert_not_called()

    def test_shared_block_table_checks_each_layer_page_capacity(self):
        self.fake_cache()
        step = self.hot_step()
        last = self.bridge.fa[-1]
        # A previous layer used this exact table successfully, including page 256.
        with patch.object(last, "kv_cache", tuple(t[:256] for t in last.kv_cache)), \
                patch.object(self.bridge, "restore") as restore:
            with self.assertRaisesRegex(RuntimeError, "invalid FA page table"):
                self.runner.execute_model(step)
            restore.assert_not_called()
            self.runner.native.assert_not_called()

    def test_ticket_and_prompt_failures(self):
        path = self.ticket("a")
        with self.assertRaisesRegex(RuntimeError, "no cache"):
            self.runner.execute_model(schedule(request("a", N)))
        self.assertFalse(path.exists())
        self.fake_cache()
        self.ticket("bad", "0" * 64)
        with self.assertRaisesRegex(RuntimeError, "unapproved input"):
            self.runner.execute_model(schedule(request("bad", N)))
        for step in (schedule(request("a", N - 1)), schedule(request("a")),
                     schedule(request("a", N, [999] + IDS[1:])), schedule(request("a", N), count=1)):
            self.ticket("a")
            with self.assertRaises(RuntimeError):
                self.runner.execute_model(step)
        with self.assertRaisesRegex(RuntimeError, "missing prefix ticket"):
            self.runner.execute_model(schedule(request("missing", N)))
        self.runner.native.assert_not_called()
        self.assertIsNone(self.bridge.active)

    def test_decode_untouched_and_attach_idempotent(self):
        hook = self.runner.execute_model
        target.attach(self.runner)
        self.assertIs(self.runner.execute_model, hook)
        decode = schedule()
        decode.num_scheduled_tokens["decode"] = 1
        self.fake_cache()
        with patch.object(Path, "open", side_effect=AssertionError), \
                patch.object(self.bridge, "destinations", side_effect=AssertionError):
            self.assertEqual(hook(decode, 17, tag="decode"), "native result")
            self.runner.native.assert_called_once_with(decode, 17, tag="decode")
        self.bridge.entries.clear()
        for native in (request("short", tokens=IDS[:120]), request("lora", lora_request=object()),
                       request("misc", tokens=[999] + IDS[1:])):
            self.assertEqual(hook(schedule(native)), "native result")
        self.assertEqual(self.bridge.entries, {})
        self.assertFalse(self.ready.exists())
        self.assertEqual([r["event"] for r in self.events()], ["init"])

    def test_device_mapping_and_trace_opt_out(self):
        init, = self.events()
        self.assertEqual((init["rank"], init["world_size"], init["logical"], init["physical"]),
                         (1, 4, 1, 17))
        self.bridge.trace = False
        self.bridge.emit("restore", requests=["test"])
        self.assertEqual(self.events(), [init])

    def test_conflicting_slots_bad_geometry_and_stale_epoch(self):
        self.fake_cache()
        for bad in (dict(slot=-1), dict(slot=2), dict(slot=False), dict(n=-1), dict(n=N+128),
                    dict(n=N-1), dict(epoch=0), dict(epoch=2), dict(mode="unexpected"),
                    dict(mode="cold", epoch=1)):
            with self.subTest(bad=bad), self.assertRaises(RuntimeError):
                self.ticket("a", **bad)
                self.runner.execute_model(schedule(request("a", 0 if bad.get("mode")=="cold" else N)))
        for first_mode in ("cold", "hot"):
            self.ticket("a", mode=first_mode, epoch=2 if first_mode=="cold" else 1)
            self.ticket("b", mode="cold", epoch=3)
            with self.assertRaisesRegex(RuntimeError, "conflicting slot"):
                self.runner.execute_model(schedule(request("a", N if first_mode=="hot" else 0),
                                                   request("b")))
        self.assertFalse(any(self.bridge.tickets.iterdir()))
        self.runner.native.assert_not_called()

    def test_two_prefixes_in_one_batch_mixed_writes_and_eviction(self):
        self.arrange(False)
        layers = self.bridge.fa + self.bridge.gdn
        # Page tables may contain garbage beyond each row's own prefix.
        for table in self.tables:
            table.fill_(-1)
            table[3, :3] = torch.tensor([1, 3, 5])
            table[1, :2] = torch.tensor([2, 4])
        for module in self.bridge.fa:
            module.kv_cache = tuple(torch.zeros((6, *module.shape[1:]), dtype=torch.uint8)
                                    for _ in range(2))
        seq_a = list(range(401))
        seq_b = list(range(7000, 7273))
        seq_c = list(range(1000, 1950))

        def admit(rid, ids, n, slot, epoch, hot):
            digest = hashlib.sha256(struct.pack(f"<{n}I", *ids[:n])).hexdigest()
            self.ticket(rid, digest, slot=slot, epoch=epoch, mode="hot" if hot else "cold", n=n)
            r = self.runner.input_batch.req_id_to_index[rid]
            self.runner.input_batch.num_computed_tokens_cpu[r] = n if hot else 0
            for state in self.states:
                state.prefill_has_initial_state[r-1] = hot
            return request(rid, n if hot else 0, ids)

        def run(*rows):
            step = schedule(*rows)
            for row, n in zip(rows, (384, 256)):
                step.num_scheduled_tokens[row.req_id] = 4 if row.num_computed_tokens else n
            self.runner.execute_model(step)

        def tensors(rid):
            r = self.runner.input_batch.req_id_to_index[rid]
            for i, layer in enumerate(self.bridge.fa):
                for page in self.tables[i % 2][r]:
                    if page == -1:
                        break
                    for t in layer.kv_cache:
                        yield t[int(page)]
            for i, layer in enumerate(self.bridge.gdn):
                index = int(self.states[i % 2].prefill_state_indices[r-1])
                for t in layer.kv_cache:
                    yield t[index]

        def fill(rid, value):
            for t in tensors(rid):
                t.fill_(value)

        def verify(rid, value):
            for t in tensors(rid):
                self.assertTrue((t == value).all().item())

        def clear():
            for layer in layers:
                for t in layer.kv_cache:
                    t.zero_()

        self.runner.native.side_effect = lambda step: (fill("a", 13), fill("b", 41))
        run(admit("a", seq_a, 384, 0, 1, False), admit("b", seq_b, 256, 1, 1, False))
        self.assertEqual(self.ready.read_text(), "1")
        ready_b = self.root / "slot-1-rank-1.ready"
        self.assertEqual(ready_b.read_text(), "1")
        self.assertEqual(set(self.bridge.entries), {0, 1})
        self.assertEqual(self.bridge.entries[0].tensors[layers[0]][0].shape[0], 3)
        self.assertEqual(self.bridge.entries[1].tensors[layers[0]][0].shape[0], 2)
        clear()
        self.runner.native.side_effect = lambda step: (verify("a", 13), verify("b", 41))
        run(admit("a", seq_a[:-3], 384, 0, 1, True), admit("b", seq_b+[70], 256, 1, 1, True))

        def mixed(step):
            self.assertEqual(set(self.bridge.entries), {0})  # no stale HBM copy during eviction
            verify("a", 13)
            verify("b", 0)
            fill("b", 57)

        clear()
        self.runner.native.side_effect = mixed
        run(admit("a", seq_a, 384, 0, 1, True), admit("b", seq_c, 256, 1, 2, False))
        self.assertEqual(ready_b.read_text(), "2")
        with self.assertRaisesRegex(RuntimeError, "no cache"):
            self.runner.execute_model(schedule(admit("b", seq_b, 256, 1, 1, True), count=4))
        clear()
        self.runner.native.side_effect = lambda step: (verify("a", 13), verify("b", 57))
        run(admit("a", seq_a, 384, 0, 1, True), admit("b", seq_c, 256, 1, 2, True))
        checks = [(e["slot"], e["epoch"], e["tokens"], e["checked"]) for e in self.events()
                  if e["event"] == "readback"]
        self.assertEqual(checks, [(0, 1, 384, 128), (1, 1, 256, 128), (1, 2, 256, 128)])
        self.assertFalse(any(self.bridge.tickets.iterdir()))

    def test_capacity_checked_before_publication(self):
        self.arrange(False)
        self.ticket("seed", mode="cold")
        with patch.object(target, "SLOT_BYTES", 1), self.assertRaisesRegex(RuntimeError, "capacity"):
            self.runner.execute_model(schedule(request("seed")))
        self.assertFalse(self.ready.exists())
        self.assertFalse(self.bridge.entries)

    def test_native_cache_writer_expands_the_actual_kernel_pages(self):
        module = self.bridge.fa[0]
        self.runner.device = "cpu"
        self.bridge.fa = [module]
        module.kv_cache = tuple(torch.zeros((258, 128, 1, 256), dtype=torch.bfloat16)
                                for _ in range(2))
        left = torch.arange(128).flip(0)
        right = torch.arange(129, 257)
        pages = [left, right]
        pair = tuple(torch.full((128,128,1,256), float(i), dtype=torch.bfloat16) for i in (3,7))
        payload = {module:pair}
        calls = []

        def write(key,value,key_cache,value_cache,slot_mapping):
            self.assertEqual(slot_mapping.dtype, torch.int32)
            self.assertEqual(tuple(key.shape), (16384,1,256))
            for source, pool in ((key, key_cache),(value, value_cache)):
                pool.view(-1,1,256).index_copy_(0,slot_mapping.long(),source)
            calls.append(slot_mapping)
        writer = NS(DeviceOperator=NS(reshape_and_cache=write))
        with patch.dict(sys.modules, {"vllm_ascend.device.device_op":writer}):
            self.bridge.restore_attention(payload, N, {module:pages})
        self.assertEqual(len(calls), 2)
        for i, offsets in enumerate(calls):
            self.assertTrue(torch.equal(offsets.reshape(-1,128)[:,0].long(),128*pages[i]))
        for source, pool in zip(pair, module.kv_cache):
            for dest in pages:
                self.assertTrue(torch.equal(source,pool.index_select(0,dest)))
            self.assertFalse(pool[128].any())
            self.assertFalse(pool[-1].any())

    def test_forward_failure_never_publishes_and_clears_active(self):
        self.arrange(False)
        self.ticket("seed", mode="cold")
        step = schedule(request("seed"))
        self.runner.native.side_effect = RuntimeError("native failure")
        with self.assertRaisesRegex(RuntimeError, "native failure"):
            self.runner.execute_model(step)
        self.assertIsNone(self.bridge.active)
        self.assertEqual(self.bridge.entries, {})
        self.assertFalse(self.ready.exists())
        self.ticket("seed", mode="cold")
        with self.assertRaisesRegex(RuntimeError, "no boundary forward"):
            self.bridge.execute(lambda *_: None, step)
        self.assertIsNone(self.bridge.active)


if __name__ == "__main__":
    unittest.main()
