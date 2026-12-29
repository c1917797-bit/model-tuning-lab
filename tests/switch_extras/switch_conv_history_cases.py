"""Synthetic arithmetic, storage contract, provenance and replay checks."""

import base64
from copy import deepcopy
import hashlib
import importlib.metadata
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
try:
    import switch_conv_history as conv
    from switch_trial import digest
finally:
    sys.path.pop(0)


def pack(a):
    return dict(shape=list(a.shape), fp32_le=base64.b64encode(a.tobytes()).decode("ascii"))


def store(a):
    return dict(shape=list(a.shape), dtype="FP32", sha256=hashlib.sha256(a.tobytes()).hexdigest())


class Numerics(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        states, self.filters = {}, {}
        self.gold = [dict(layers=[{}, {}, {}]) for _ in range(4)]
        for i in conv.LAYERS:
            states[i] = rng.normal(size=(1, 544, 4)).astype("<f4")
            self.gold[0]["layers"][i]["conv"] = store(states[i])
            self.filters[i] = rng.normal(size=(544, 1, 4)).astype("<f4")
        self.protocol = dict(
            schema="switch-conv-history/v1",
            reference_sha256=digest(self.gold),
            feedback_sha256=digest("fixture"),
            weights_sha256=digest("filters"),
            source=dict(activation_line=431),
        )
        events = []
        for step in (1, 2, 3):
            for layer in conv.LAYERS:
                before = states[layer]
                x = rng.normal(size=(1, 544, 1)).astype("<f4")
                full = np.concatenate((before, x), axis=-1)
                after = states[layer] = full[:, :, 1:]
                self.gold[step]["layers"][layer]["conv"] = store(after)
                w = self.filters[layer].reshape(1, 544, 4)
                # Direct two-window calculation in FP32, distinct from the replay oracle.
                dots = np.stack([(v * w).sum(-1) for v in (before, after)], axis=2)
                z = dots[..., -1:]
                events.append(
                    dict(
                        step=step,
                        layer=layer,
                        before=pack(before),
                        after=pack(after),
                        input=pack(x),
                        concat=pack(full),
                        convolution=pack(dots),
                        activation=pack(z / (1 + np.exp(-z))),
                        storage=deepcopy(conv.STORAGE),
                    )
                )
        self.protocol["reference_sha256"] = digest(self.gold)
        self.raw = dict(
            protocol=self.protocol,
            state=dict(run_id=digest("synthetic"), steps=deepcopy(self.gold)),
            events=events,
        )

    def check(self, data):
        return conv.summarize(data, self.protocol, self.gold, self.filters)

    def test_accounting_uses_returned_slice_and_whole_raw_convolution(self):
        result = self.check(self.raw)
        self.assertEqual(result["calls"], 6)
        self.assertEqual(
            result["totals"],
            dict(
                computed_macs=26112,
                used_macs=13056,
                discarded_macs=13056,
                cat_write_bytes=65280,
                cache_copy_bytes=52224,
            ),
        )
        self.assertEqual(result["storage"]["inplace_updates"], 6)
        self.assertFalse(result["device_requested"] or result["deployment_permitted"])
        self.assertTrue(result["synthetic"] and result["native_only"])

    def test_changed_observation_or_discarded_column_rejected(self):
        for key in conv.FIELDS:
            data = deepcopy(self.raw)
            tensor = data["events"][3][key]
            array = conv._array(tensor, conv.FIELDS[key]).copy()
            array[0, 0, 0] += 1
            data["events"][3][key] = pack(array)
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.check(data)
        # A wrong first column leaves the activation unchanged. Still reject it.
        with self.assertRaisesRegex(ValueError, "convolution"):
            self.filters[0][:] = self.filters[0][:, :, ::-1]
            self.check(self.raw)

    def test_incomplete_or_inconsistent_history_and_aliases_rejected(self):
        for edit in (
            lambda x: x["events"].pop(),
            lambda x: x["events"].reverse(),
            lambda x: x["events"][2].update(layer=False),
            lambda x: x["events"][0]["storage"].update(inplace=False),
            lambda x: x["events"][1]["storage"].update(distinct_concat=False),
            lambda x: x["events"][1]["storage"].update(same_cache=1),
            lambda x: x["events"][3]["activation"].update(shape=[544]),
            lambda x: x["state"]["steps"][0]["layers"][0].clear(),
            lambda x: x["protocol"].update(feedback_sha256=digest("other")),
        ):
            data = deepcopy(self.raw)
            edit(data)
            with self.assertRaises(ValueError):
                self.check(data)

    def test_require_the_actual_feedback_instruction(self):
        feedback = dict(
            replayed=True,
            feedback=dict(action="profile_native_gdn"),
            targets=dict(decode=dict(next_action="inspect_delta_rule_state_updates")),
        )
        with patch.object(conv.switch_improve, "run", return_value=feedback) as verify:
            with self.assertRaisesRegex(ValueError, "diagnostic requested"):
                conv._protocol("probe", None, "feedback")
            verify.assert_called_once_with("probe", prior=None, replay="feedback")

    def test_replay_does_not_run_the_model_and_guards_source_directories(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work).resolve()
            prior = root / "feedback"
            args = dict(probe=root / "probe", study=root / "study", feedback=prior)
            for src in (args["probe"], args["study"], prior / "gdn", prior / "study"):
                with self.assertRaisesRegex(ValueError, "separate"):
                    conv.run(**args, out=src / "extra")
            folder = prior / "followup" / "convolution"
            with (
                patch.object(conv, "_protocol", return_value=(self.protocol, {}, self.gold)),
                patch.object(conv, "_weights", return_value=self.filters),
                patch.object(conv, "collect", return_value=self.raw) as collect,
            ):
                result = conv.run(**args, out=folder)
                self.assertEqual(result, conv.run(**args, replay=folder))
                collect.assert_called_once()
                (folder / "report.json").write_text("{}")
                with self.assertRaisesRegex(ValueError, "report"):
                    conv.run(**args, replay=folder)


class NativeObserver(unittest.TestCase):
    def test_installed_decode_function_with_noncontiguous_history(self):
        if sys.gettrace() is not None:
            self.skipTest("observation conflicts with a debugger or coverage tracing")
        try:
            version = importlib.metadata.version("transformers")
            import torch
        except (importlib.metadata.PackageNotFoundError, ImportError) as exc:
            raise unittest.SkipTest("requires installed CPU framework") from exc
        if version != "4.57.6":
            self.skipTest("requires pinned Transformers")
        with patch.dict(
            os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", USE_TF="0", USE_FLAX="0"
        ):
            from transformers.models.qwen3_next.modeling_qwen3_next import (
                torch_causal_conv1d_update as update,
            )

        class Fixture:
            layer_idx = 0
            conv1d = SimpleNamespace(weight=torch.ones((544, 1, 4), device="cpu"))

            def forward(self, cache_params):
                return update(
                    torch.ones((1, 544, 1), device="cpu"),
                    cache_params.conv_states[0],
                    self.conv1d.weight.squeeze(1),
                )

        owner = Fixture()
        tensor = torch.zeros((1, 4, 544), device="cpu").transpose(1, 2)
        cache = SimpleNamespace(conv_states=[tensor])
        rows = []
        with torch.inference_mode(), conv._observe(update, {0: owner}, rows):
            expected = owner.forward(cache)
        self.assertIsNone(sys.gettrace())
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["storage"], conv.STORAGE)
        self.assertEqual(row["activation"], conv._pack(expected))
        self.assertEqual(row["after"], conv._pack(tensor))
        self.assertFalse(conv._array(row["before"], 4).any())
        self.assertEqual(conv._array(row["convolution"], 2).sum(), 544)
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            with conv._observe(update, {0: owner}, []):
                raise RuntimeError("interrupted")
        self.assertIsNone(sys.gettrace())
