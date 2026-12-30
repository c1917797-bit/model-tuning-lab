"""Source-shaped V1 configuration doubles. No engine import or hardware access."""

from copy import deepcopy
import os
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import switch_ascend_engine_cases as fx


class EffectiveOptions(unittest.TestCase):
    def setUp(self):
        self.options = fx.runner.engine_args("model", fx.CFG, True, 2)
        self.config = fx._config(self.options)
        self.engine = NS(vllm_config=self.config, log_stats=False)

    def inspect(self):
        return fx.runner._dispatch(self.engine, None, "inspect", (self.options,), {})

    def test_receipt_includes_effective_inference_settings(self):
        receipt = self.inspect()
        self.assertEqual(receipt["settings"], self.options)

    def test_unobserved_new_argument_cannot_silently_disappear(self):
        self.options["unobserved_option"] = True
        with self.assertRaises(ValueError):
            self.inspect()

    def test_missing_or_changed_effective_fields(self):
        for owner, name, changed in (
            (self.config.parallel_config, "distributed_executor_backend", "ray"),
            (self.config.model_config, "generation_config", "auto"),
            (self.config.model_config.multimodal_config, "language_model_only", False),
            (self.config.model_config, "override_generation_config", {"temperature": 0.8}),
            (self.engine, "log_stats", True),
        ):
            expected = getattr(owner, name)
            for value in (changed, None):
                with self.subTest(field=name, value=value):
                    if value is None:
                        delattr(owner, name)
                    else:
                        setattr(owner, name, value)
                    with self.assertRaises(ValueError):
                        self.inspect()
            setattr(owner, name, expected)

    def test_initvar_and_zero_limits_do_not_prove_text_only_mode(self):
        model = self.config.model_config
        model.language_model_only = False
        self.assertIs(self.inspect()["settings"]["language_model_only"], True)
        model.language_model_only = True
        model.multimodal_config.limit_per_prompt = {"image": 0, "video": 0}
        model.multimodal_config.language_model_only = False
        with self.assertRaises(ValueError):
            self.inspect()
        model.multimodal_config = None
        with self.assertRaises(ValueError):
            self.inspect()

    def test_nonliteral_backend_and_nonboolean_modes_fail_closed(self):
        self.config.parallel_config.distributed_executor_backend = type("mp", (), {})
        with self.assertRaises(ValueError):
            self.inspect()
        self.config.parallel_config.distributed_executor_backend = "mp"
        self.config.model_config.multimodal_config.language_model_only = 1
        with self.assertRaises(ValueError):
            self.inspect()
        self.config.model_config.multimodal_config.language_model_only = True
        self.engine.log_stats = 0
        with self.assertRaises(ValueError):
            self.inspect()

    def test_child_rejects_rewritten_generation_mode_and_releases_engine(self):
        fixture = fx.Process()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        pipe = Mock()
        config = fx._config(fixture.job["options"])
        config.model_config.generation_config = "auto"
        with (
            patch.dict(os.environ, VLLM_DP_SIZE="1", VLLM_DP_RANK="0", VLLM_DP_RANK_LOCAL="0"),
            patch.object(fx, "_config", return_value=config),
        ):
            fx._cpu_child(pipe, fixture.job)
        pipe.send.assert_called_once_with((False, "ValueError"))
        pipe.close.assert_called_once_with()
        self.assertEqual(len(fixture.shutdowns()), 1)


class Admission(unittest.TestCase):
    def setUp(self):
        self.fixture = fx.Process()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        env = patch.dict(os.environ, VLLM_DP_SIZE="1", VLLM_DP_RANK="0", VLLM_DP_RANK_LOCAL="0")
        env.start()
        self.addCleanup(env.stop)

    def test_rejects_wrong_resources_or_launch_policy_before_spawn(self):
        original = self.fixture.job["options"]
        for field, value in (
            ("tensor_parallel_size", 4),
            ("pipeline_parallel_size", True),
            ("data_parallel_size", 1.0),
            ("distributed_executor_backend", "ray"),
            ("generation_config", "auto"),
            ("trust_remote_code", True),
            ("language_model_only", False),
            ("disable_log_stats", False),
            ("async_scheduling", True),
            ("extra", None),
        ):
            with (
                self.subTest(field=field),
                patch.dict(original, {field: value}),
                patch.object(fx.runner.multiprocessing, "get_context", side_effect=AssertionError),
                self.assertRaises(ValueError),
            ):
                self.fixture.launch()

    def test_constructor_cannot_rewrite_request_before_engine_creation(self):
        job = self.fixture.job
        job["options"]["speculative_config"] = dict(method="mtp", num_speculative_tokens=2)
        original = deepcopy(job["options"])
        for field, value in (
            ("distributed_executor_backend", "ray"),
            ("tokenizer", "other"),
            ("tensor_parallel_size", 1),
            ("max_num_batched_tokens", 2048),
            ("override_generation_config", {"top_k": 8}),
            ("num_speculative_tokens", 3),
        ):
            pipe = Mock()

            def rewrite(args, **kw):
                vars(args).update(kw)
                args.override_generation_config = {}
                if field == "num_speculative_tokens":
                    args.speculative_config[field] = value
                else:
                    setattr(args, field, value)

            with (
                self.subTest(field=field),
                patch.object(fx._Args, "__init__", rewrite),
                patch.object(
                    fx._CpuEngine, "from_engine_args", side_effect=AssertionError
                ) as build,
            ):
                fx._cpu_child(pipe, job)
                build.assert_not_called()
                pipe.send.assert_called_once_with((False, "ValueError"))
                self.assertEqual(job["options"], original)

    def test_builder_mutating_draft_count_does_not_change_the_approved_reference(self):
        job = self.fixture.job
        job["options"]["speculative_config"] = dict(method="mtp", num_speculative_tokens=2)
        original = deepcopy(job["options"])
        factory = fx._CpuEngine.from_engine_args

        def mutate(args, **kwargs):
            args.speculative_config["num_speculative_tokens"] = 3
            return factory(args, **kwargs)

        pipe = Mock()
        pipe.recv.return_value = ("close", (), {})
        with patch.object(fx._CpuEngine, "from_engine_args", side_effect=mutate):
            fx._cpu_child(pipe, job)
        self.assertEqual(job["options"], original)
        pipe.send.assert_called_once_with((False, "ValueError"))
        self.assertEqual(len(self.fixture.shutdowns()), 1)
