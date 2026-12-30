"""Exercise physical vLLM cache geometry on CPU, without a model or a service."""

from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

SCRIPTS = str(Path(__file__).resolve().parents[2] / "scripts")
with patch.object(sys, "path", [SCRIPTS, *sys.path]):
    import switch_ascend_trace_reader as reader
    from switch_trial import digest


def ints(*values):
    return torch.tensor(values, dtype=torch.int32)


class ReaderTest(unittest.TestCase):
    def setUp(self):
        names = ["model.layers.0.linear_attn", "model.layers.1.self_attn.attn"]
        self.spec = dict(
            layer_types=["linear_attention", "full_attention"],
            prompt_tokens=3,
            decode_steps=2,
            input_sha256=digest([1, 4, 2]),
        )
        self.layout = dict(
            tp=4,
            dtype="BF16",
            num_key_value_heads=4,
            head_dim=2,
            linear_num_key_heads=4,
            linear_num_value_heads=8,
            linear_key_head_dim=2,
            linear_value_head_dim=3,
            linear_conv_kernel_dim=4,
        )
        # One logical 4-token scheduler block has two physical 2-token kernel pages.
        # Cold pages, padded state rows and one tail token stay non-finite.
        self.k = torch.full((8, 2, 1, 2), float("nan"), dtype=torch.bfloat16)
        self.v = torch.full_like(self.k, float("nan"))
        self.conv = torch.full((4, 4, 10), float("nan"), dtype=torch.bfloat16)[:, :3]
        self.ssm = torch.full((4, 3, 3, 2), float("nan"))[:, :2]
        self.conv[2].copy_(torch.arange(30).reshape(3, 10))
        self.ssm[2].copy_(torch.arange(12).reshape(2, 3, 2))
        self.linear = NS(prefix=names[0], kv_cache=(self.conv, self.ssm))
        self.full = NS(layer_name=names[1], kv_cache=(self.k, self.v))
        self.layers = [
            NS(layer_type="linear_attention", linear_attn=self.linear),
            NS(layer_type="full_attention", self_attn=NS(attn=self.full)),
        ]
        model = NS(language_model=NS(model=NS(layers=self.layers)))
        self.batch = NS(req_id_to_index={"r": 0}, req_ids=["r"], num_computed_tokens_cpu=[0])
        self.req = NS(
            req_id="r", prompt_token_ids=[1, 4, 2], num_computed_tokens=0, block_ids=([3], [2])
        )
        settings = NS(
            parallel_config=NS(
                tensor_parallel_size=4,
                pipeline_parallel_size=1,
                data_parallel_size=1,
                prefill_context_parallel_size=1,
                decode_context_parallel_size=1,
            ),
            scheduler_config=NS(async_scheduling=False),
            model_config=NS(enforce_eager=True),
            cache_config=NS(enable_prefix_caching=False, mamba_cache_mode="none"),
            speculative_config=None,
        )
        self.groups = [
            NS(layer_names=[name], kv_cache_spec=NS(block_size=4)) for name in reversed(names)
        ]
        self.runner = NS(
            model=model,
            input_batch=self.batch,
            requests={"r": self.req},
            query_start_loc=NS(np=[0, 3]),
            kv_cache_config=NS(kv_cache_groups=self.groups),
            kernel_block_sizes=[2, 4],
            dcp_size=1,
            vllm_config=settings,
        )
        self.worker = NS(model_runner=self.runner, device=torch.device("cpu"))
        self.context = NS(attn_metadata={}, capturing=False)
        self.names = names
        self.schedule(0)
        for key, value in (
            ("version", {"vllm": "0.30.0+empty", "vllm-ascend": "0.30.0"}.__getitem__),
            ("_context", lambda: self.context),
        ):
            p = patch.object(reader, key, value)
            p.start()
            self.addCleanup(p.stop)

    def start(self):
        return reader.Reader(self.worker, spec=self.spec, layout=self.layout, request_id="r")

    def schedule(self, step):
        width = 1 if step else 3
        start = 3 + step - width
        self.batch.num_computed_tokens_cpu[0] = self.req.num_computed_tokens = start
        self.runner.query_start_loc.np[1] = width
        if step == 2:
            self.req.block_ids[0].append(1)
        slots = [12, 13, 14, 15, 4][start : start + width]
        self.batch.block_table = [NS(slot_mapping=NS(gpu=ints(*slots, -1))), NS()]
        self.fa = NS(
            block_tables=ints(6, 7, 2, 3).reshape(1, -1),
            slot_mapping=ints(*slots),
            num_actual_tokens=width,
        )
        self.cc = NS(
            cache_indices=ints(2),
            query_start_loc=ints(0, width),
            initial_state_mode=ints(int(bool(step))),
        )
        extra = NS(causal_conv1d=self.cc)
        self.gdn = NS(
            num_actual_tokens=width,
            num_decodes=int(bool(step)),
            num_prefills=int(not step),
            num_decode_tokens=int(bool(step)),
            num_spec_decodes=0,
            num_spec_decode_tokens=0,
            spec_sequence_masks=None,
            non_spec_state_indices_tensor=ints(2),
            non_spec_query_start_loc=ints(0, width),
            prefill_state_indices=ints(2) if not step else None,
            prefill_has_initial_state=ints(0) if not step else None,
            non_spec_prefill_metadata=extra if not step else None,
            non_spec_decode_metadata=extra if step else None,
        )
        self.context.attn_metadata = dict(zip(self.names, [self.gdn, self.fa]))

    def read(self, probe, length):
        return [probe("r", i, kind, length) for i, kind in enumerate(self.spec["layer_types"])]

    def test_prefill_before_and_after_decode_cross_kernel_and_scheduler_pages(self):
        probe = self.start()
        self.assertIs(probe.model, self.runner.model)
        self.assertEqual(list(probe.layers), self.layers)
        for step in (0, 1, 2):
            if step:
                self.schedule(step)
                _, old = self.read(probe, 2 + step)
                self.assertEqual(old["slot_mapping"], [12, 13, 14, 15][: 2 + step])
                self.assertEqual(old["block_ids"], [6, 7])
            for slot in self.fa.slot_mapping.tolist():
                self.k[slot // 2, slot % 2] = slot
                self.v[slot // 2, slot % 2] = -slot
            lin, fa = self.read(probe, 3 + step)
            self.assertEqual(fa["block_ids"], [6, 7, 2][: 2 + int(step == 2)])
            self.assertEqual(fa["slot_mapping"], [12, 13, 14, 15, 4][: 3 + step])
            self.assertEqual(lin["slot"], 2)
            self.assertEqual(lin["state_index"], 2)
            self.assertEqual(lin["conv"].data_ptr(), self.conv.data_ptr())
            self.assertTrue(torch.equal(lin["conv"][2], self.conv[2].T))
            self.assertTrue(torch.equal(lin["recurrent"][2], self.ssm[2].transpose(-1, -2)))
            self.assertEqual(fa["key"].data_ptr(), self.k.data_ptr())
            self.assertEqual(fa["value"].data_ptr(), self.v.data_ptr())
        with self.assertRaises(ValueError):
            self.read(probe, 5)
        self.assertTrue(torch.isnan(self.k[2, 1]).all())

    def test_wrong_version_topology_mixed_layer_and_duplicate_group(self):
        with patch.object(reader, "version", return_value="0.23.0"), self.assertRaises(ValueError):
            self.start()
        for obj, key, bad in (
            (self.runner.vllm_config.parallel_config, "prefill_context_parallel_size", 2),
            (self.runner.vllm_config.parallel_config, "decode_context_parallel_size", 2),
            (self.runner, "dcp_size", 2),
            (self.runner.vllm_config, "speculative_config", NS()),
            (self.linear, "prefix", self.names[0].replace(".0.", ".1.")),
            (self.layers[0], "layer_type", "full_attention"),
            (self.groups[0], "layer_names", self.names),
        ):
            with self.subTest(key=key), patch.object(obj, key, bad), self.assertRaises(ValueError):
                self.start()

    def test_rejects_wrong_owner_step_layer_and_request_tokens(self):
        for args in (
            ("other", 0, "linear_attention", 3),
            ("r", 0, "linear_attention", 4),
            ("r", 1, "full_attention", 3),
            ("r", 0, "full_attention", 3),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                self.start()(*args)
        for obj, key, bad in (
            (self.batch, "req_ids", ["r", "x"]),
            (self.batch, "req_id_to_index", {"r": 1}),
            (self.req, "prompt_token_ids", [1, 2, 4]),
            (self.req, "num_computed_tokens", 1),
            (self.context, "capturing", True),
        ):
            with self.subTest(key=key), patch.object(obj, key, bad), self.assertRaises(ValueError):
                self.read(self.start(), 3)

    def test_scheduler_and_kernel_bindings_must_agree(self):
        for obj, key, bad in (
            (self.batch.block_table[0].slot_mapping, "gpu", ints(12, 13, 16, -1)),
            (self.runner, "kernel_block_sizes", [4, 4]),
            (self.req, "block_ids", ([1], [2])),
            (self.req, "block_ids", ([3], [1])),
            (self.fa, "block_tables", ints(6, 6, 2, 3).reshape(1, -1)),
            (self.fa, "slot_mapping", ints(12, 13, 15)),
            (self.fa, "slot_mapping", torch.tensor([12.0, 13.0, 14.0])),
            (self.cc, "cache_indices", ints(0)),
            (self.gdn, "prefill_state_indices", ints(1)),
            (self.gdn, "prefill_has_initial_state", ints(1)),
            (self.gdn, "spec_sequence_masks", ints(0)),
            (self.cc, "query_start_loc", ints(0, 2)),
        ):
            with self.subTest(key=key), patch.object(obj, key, bad), self.assertRaises(ValueError):
                self.read(self.start(), 3)

    def test_padding_is_never_an_extra_write(self):
        self.fa.slot_mapping = ints(12, 13, 14, -1)
        _, fa = self.read(self.start(), 3)
        self.assertEqual(fa["slot_mapping"], [12, 13, 14])
        self.fa.slot_mapping[3] = 15
        with self.assertRaises(ValueError):
            self.read(self.start(), 3)

    def test_packed_bnhd_and_bhnd_match_as_logical_views(self):
        self.layout["num_key_value_heads"] = 12
        kv = torch.arange(2 * 8 * 2 * 3 * 2, dtype=torch.bfloat16).reshape(2, 8, 2, 3, 2)
        for storage in (kv, kv.transpose(2, 3).contiguous()):
            self.full.kv_cache = storage
            _, fa = self.read(self.start(), 3)
            for idx, key in enumerate(("key", "value")):
                self.assertTrue(torch.equal(fa[key], kv[idx]))
                self.assertEqual(fa[key].data_ptr(), storage[idx].data_ptr())
        self.layout["num_key_value_heads"] = 8
        self.full.kv_cache = kv[:, :, :, :2, :].contiguous()
        with self.assertRaises(ValueError):
            self.read(self.start(), 3)

    def test_new_kernel_page_cannot_move_during_forward(self):
        probe = self.start()
        self.read(probe, 3)
        self.schedule(1)
        self.read(probe, 3)
        self.read(probe, 4)
        self.schedule(2)
        self.read(probe, 4)
        self.req.block_ids[0][1] = 2
        self.fa.block_tables[0, 2] = 4
        self.fa.slot_mapping[0] = self.batch.block_table[0].slot_mapping.gpu[0] = 8
        with self.assertRaisesRegex(ValueError, "inside forward"):
            self.read(probe, 5)

    def test_new_decode_slot_must_match_previous_before_and_after(self):
        probe = self.start()
        self.read(probe, 3)
        self.schedule(1)
        self.read(probe, 3)
        self.req.block_ids[1][0] = 1
        self.cc.cache_indices = self.gdn.non_spec_state_indices_tensor = ints(1)
        with self.assertRaises(ValueError):
            self.read(probe, 4)

    def test_cache_view_drift_and_compressed_shapes(self):
        probe = self.start()
        self.read(probe, 3)
        self.schedule(1)
        self.full.kv_cache = (self.k.clone(), self.v)
        with self.assertRaises(ValueError):
            self.read(probe, 3)
        for obj, bad in (
            (self.linear, (self.conv.transpose(1, 2), self.ssm)),
            (self.linear, (self.conv, self.ssm.transpose(-1, -2))),
            (self.full, (self.k.view(8, 2, 2), self.v)),
            (self.full, (self.k, self.k)),
        ):
            with (
                self.subTest(shape=bad[0].shape),
                patch.object(obj, "kv_cache", bad),
                self.assertRaises(ValueError),
            ):
                self.read(self.start(), 3)


if __name__ == "__main__":
    unittest.main()
