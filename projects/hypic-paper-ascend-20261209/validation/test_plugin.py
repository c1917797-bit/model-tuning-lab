"""Offline contracts. Run with an installed wheel or on the package's PYTHONPATH."""
import os
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from hypic_ascend import plugin
from hypic_ascend.adapters import v023, v030
from hypic_ascend.core.plan import segment_digest
from hypic_ascend.core.routing import find_body, resolve, pure_prompt
from hypic_ascend.core.worker import Request, select_request


class TestAdapter(unittest.TestCase):
    def test_off(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(plugin, "load_contract") as load:
            plugin.register()
            load.assert_not_called()

    def test_conflict_and_invalid_flag(self):
        for env in ({"HYPIC_ENABLE": "yes"},
                    {"HYPIC_ENABLE": "1", "HYPIC_WORKER_CONFIG": "legacy"}):
            with patch.dict(os.environ, env, clear=True), patch.object(plugin, "load_contract") as load:
                with self.assertRaises((ValueError, RuntimeError)):
                    plugin.register()
                load.assert_not_called()

    def test_cli_warm_approval(self):
        from hypic_ascend.cli import prime
        import io
        import json
        body = list(range(20))
        with patch("urllib.request.build_opener") as client:
            client.return_value.open.return_value = io.BytesIO(b'{"choices":[{}]}')
            with self.assertRaises(ValueError):
                prime("http://outside.invalid", "qwen", body)
            client.assert_not_called()
            probe = prime("http://127.0.0.1:8000", "qwen", body)
            req = client.return_value.open.call_args.args[0]
            args = json.loads(req.data)
            self.assertEqual(args["prompt"], body)
            self.assertEqual(args["vllm_xargs"], dict(hypic_mode="warm", hypic_segment_length=20,
                                                       hypic_segment_start=0, hypic_probe_id=probe))
            self.assertEqual(req.full_url, "http://127.0.0.1:8000/v1/completions")

    def test_no_double_install(self):
        class Worker:
            def load_model(self):
                pass
        plugin.install(Worker, v030)
        first = Worker.load_model
        plugin.install(Worker, v030)
        self.assertIs(Worker.load_model, first)
        with self.assertRaises(RuntimeError):
            plugin.install(Worker, v023)

    def test_version_gate(self):
        self.assertIs(plugin.adapter_for("0.30.0+empty", "0.30.0"), v030)
        self.assertIs(plugin.adapter_for("0.23.0", "0.23.0"), v023)
        for version in ("0.31.0", "0.23.0", "0.30.1", "0.30.0rc1"):
            with self.assertRaises(RuntimeError):
                plugin.adapter_for("0.30.0", version)

    def test_speculation_gate(self):
        model = NS(enforce_eager=True)
        spec = NS(method="mtp", num_speculative_tokens=1)
        runner = NS(speculative_config=spec, model_config=model)
        self.assertTrue(v030.check(runner))
        with self.assertRaises(RuntimeError):
            v023.check(runner)
        spec.num_speculative_tokens = 2
        with self.assertRaises(RuntimeError):
            v030.check(runner)
        runner.speculative_config = None
        self.assertFalse(v030.check(runner))
        model.enforce_eager = False
        with self.assertRaises(RuntimeError):
            v030.check(runner)

    def test_absence_of_spec_and_mixed_work(self):
        schedule = NS(scheduled_spec_decode_tokens={}, scheduled_encoder_inputs={},
                      num_scheduled_tokens={"left": 11, "right": 22})
        meta = NS(num_decodes=0, num_spec_decodes=0, num_spec_decode_tokens=0,
                  spec_sequence_masks=None, num_prefills=2, num_actual_tokens=33)
        self.assertTrue(pure_prompt(schedule, meta, 33))
        self.assertFalse(pure_prompt(schedule, meta, 34))
        schedule.scheduled_spec_decode_tokens["left"] = [5]
        self.assertFalse(pure_prompt(schedule, meta, 33))
        schedule.scheduled_spec_decode_tokens.clear()
        meta.num_decodes = 1
        self.assertFalse(pure_prompt(schedule, meta, 33))


class TestRouting(unittest.TestCase):
    body = tuple(range(30, 42))

    def test_token_ids(self):
        for bad in ([True], [-1], [1.0], [2**31], []):
            with self.assertRaises(ValueError):
                segment_digest(bad)

    def test_approval(self):
        params = NS(extra_args={"hypic_mode": "warm"})
        row = NS(req_id="r", sampling_params=params, prompt_token_ids=self.body,
                 num_computed_tokens=0, mm_features=[], prompt_embeds=None, lora_request=None)
        schedule = NS(scheduled_new_reqs=[row], num_scheduled_tokens={"r": len(self.body)},
                      scheduled_encoder_inputs={})
        worker = NS(trusted=False, public=set(), limit=16384, capsules=NS(entries={}))
        self.assertIsNone(select_request(schedule, worker))
        worker.public.add(segment_digest(self.body))
        self.assertEqual(select_request(schedule, worker).mode, "warm")
        params.extra_args = {"hypic_mode": "off"}
        self.assertIsNone(select_request(schedule, worker))
        params.extra_args = {}
        row.cache_salt = "private"
        self.assertIsNone(select_request(schedule, worker))
        row.cache_salt = None
        params.prompt_logprobs = 3
        self.assertIsNone(select_request(schedule, worker))

    def test_exact_local_match(self):
        ids = (1, 2, 3) + self.body + (4,)
        self.assertEqual(find_body(ids, self.body, 0, len(ids)), 3)
        self.assertIsNone(find_body(ids, self.body, 4, len(ids)))
        self.assertIsNone(find_body(ids, self.body, 0, len(ids)-1))
        self.assertIsNone(find_body(ids, self.body[:-1]+(2,), 0, len(ids)))
        req = Request("r", "probe", ids, "auto", 0, len(ids), 0, len(ids))
        cache = NS(entries={})
        self.assertIsNone(resolve(req, cache, 0, len(ids)))
        cache.entries["A"] = (NS(ids=self.body[:10]), 1)
        cache.entries["B"] = (NS(ids=self.body), 1)
        hit, item = resolve(req, cache, 0, len(ids))
        self.assertEqual((hit.start, hit.length, item.ids), (3, 12, self.body))


if __name__ == "__main__":
    unittest.main()
