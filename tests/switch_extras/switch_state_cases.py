"""Exercise the actual CPU collector, including silent cache damage and hook cleanup."""

from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import switch_state_capture as capture
    import switch_state_trace as trace
    from switch_adaptation import verify
    from switch_cpu import step
    from switch_trial import digest
    from switch_transition import assess
    from switch_arch import inspect_config
finally:
    sys.path.pop(0)


class Tiny(nn.Module):
    """Two distinct layers, recurrent and full. Expose both live state layouts."""

    def __init__(self):
        super().__init__()
        self.register_buffer(
            "table", torch.arange(32, dtype=torch.float32, device="cpu").reshape(8, 4) / 32
        )
        self.layers = nn.ModuleList([nn.Identity(), nn.Identity()])

    def forward(self, ids, cache):
        width = ids.shape[1]
        hidden = self.table[ids]
        if cache is None:
            cache = SimpleNamespace(
                conv_states=[hidden.new_zeros(1, 6, 2), None],
                recurrent_states=[hidden.new_zeros(1, 1, 2, 2), None],
                key_cache=[None, hidden.new_empty(1, 1, 0, 2)],
                value_cache=[None, hidden.new_empty(1, 1, 0, 2)],
            )
        state = cache.recurrent_states[0][:, 0]
        rows = []
        for token in hidden.unbind(1):
            k, v = token.chunk(2, -1)
            state, out = step(state, k, k, v, 1, 1)
            cache.conv_states[0] = torch.cat(
                [cache.conv_states[0][:, :, -1:], torch.cat((k, k, v), 1).unsqueeze(2)], 2
            )
            rows.append(torch.cat((out, v), 1))
        cache.recurrent_states[0] = state.unsqueeze(1)
        hidden = self.layers[0](torch.stack(rows, 1))
        k, v = hidden.chunk(2, -1)
        cache.key_cache[1] = torch.cat((cache.key_cache[1], k.unsqueeze(1)), 2)
        cache.value_cache[1] = torch.cat((cache.value_cache[1], v.unsqueeze(1)), 2)
        prefix = cache.key_cache[1].size(2) - width
        scores = k @ cache.key_cache[1][:, 0].transpose(1, 2)
        mask = torch.ones_like(scores, dtype=torch.bool).triu(prefix + 1)
        attn = scores.masked_fill(mask, float("-inf")).softmax(-1) @ cache.value_cache[1][:, 0]
        h = self.layers[1](torch.cat((k, attn), -1))
        return SimpleNamespace(logits=h @ self.table.T, past_key_values=cache)


def native(model, ids, cache):
    return model(ids, cache)


def alternate(model, ids, cache):
    return model(ids.clone(), cache)


class StateProbe(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.model = Tiny().eval()
        self.tokens = [2, 4, 0]
        config = dict(
            model_type="qwen3_5_text",
            hidden_size=4,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=2,
            num_hidden_layers=2,
            layer_types=["linear_attention", "full_attention"],
            linear_num_value_heads=1,
            linear_num_key_heads=1,
            linear_key_head_dim=2,
            linear_value_head_dim=2,
            linear_conv_kernel_dim=2,
        )
        self.source = self.root / "old.json"
        self.target = self.root / "new.json"
        self.source.write_text(json.dumps(dict(config, use_cache=False)))
        self.target.write_text(json.dumps(dict(config, use_cache=True)))
        dst = inspect_config(self.target)
        self.case = json.loads((ROOT / "configs/switch_joint.json").read_text(encoding="utf-8"))
        self.case.pop("evidence")
        self.case["model"].update(
            name="private-cpu-example",
            framework="test",
            dtype="FP32",
            architecture=dst["model_type"],
            structure=dst["features"],
            config_sha256=dst["sha256"],
            parameter_count=32,
            weight_index_sha256=digest("fixture index"),
        )
        self.case["baseline"]["tp"] = 1
        self.case["state_probe"] = capture.probe_spec(
            self.model, self.tokens, vocab_size=8, repeats=2, decode_steps=2
        )
        self.catalog = dict(
            reviewed=True,
            cost_unit="hours",
            evidence="fixture",
            source_sha256=inspect_config(self.source)["sha256"],
            target_sha256=dst["sha256"],
            options={
                "new-config": dict(cost=1, mode="adapt", kind="configuration", covers=dst["nodes"])
            },
            interactions=[],
        )
        self.work = self.decide()["integration_request"]
        self.active = dict(
            active=["new-config"],
            checks={
                "new-config": dict(
                    delivery="configuration", covers=dst["nodes"], settings=self.case["baseline"]
                )
            },
        )
        (self.root / "bindings.json").write_text(json.dumps(self.active))

    def decide(self, **kwargs):
        return assess(self.case, self.source, self.target, self.catalog, **kwargs)

    def collect(self, adapted=alternate, **options):
        return capture.capture(
            self.root,
            self.case,
            self.work,
            self.model,
            self.tokens,
            native=native,
            adapted=adapted,
            modules=self.model.layers,
            author="tester",
            runtime_sha256=digest("runtime"),
            **options,
        )

    def check_clean(self):
        self.assertTrue(all(not layer._forward_hooks for layer in self.model.layers))

    def test_paired_hidden_kv_and_recurrent_replay(self):
        before = capture.weights(self.model)
        result = self.collect()
        self.assertEqual(result["action"], "independent_review_required")
        self.assertEqual(result["scope"], "offline")
        self.assertEqual(before, capture.weights(self.model))
        self.assertFalse((self.root / "review.json").exists())
        self.check_clean()
        with self.assertRaisesRegex(ValueError, "fresh capture"):
            self.collect()
        self.assertEqual(self.decide(integration=self.root)["action"], "reject")
        review = dict(
            schema="switch-integration-review/v1",
            state="adopted",
            reviewer="peer",
            reviewed_on="2020-01-01",
            review_by="2099-01-01",
            result_sha256=result["result_sha256"],
        )
        (self.root / "review.json").write_text(json.dumps(review))
        resumed = self.decide(integration=self.root)
        self.assertEqual(resumed["action"], "profile_and_tune", resumed["reason"])
        self.assertTrue(resumed["diagnostic_only"])
        path = self.root / "native.trace.json"
        data = json.loads(path.read_text())
        self.assertEqual(len(data["runs"]), 2)
        self.assertEqual(data["runs"][0]["steps"][1]["layers"][1]["key"]["shape"], [1, 1, 4, 2])
        data["runs"][1]["steps"][1]["cache_before_sha256"] = digest("stale")
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "cache handoff"):
            verify(self.root, self.work, self.case)

    def test_last_value_drift_is_localized_even_when_every_logit_matches(self):
        def damage(model, ids, cache):
            out = model(ids, cache)
            if out.past_key_values.key_cache[1].size(2) == 5:
                out.past_key_values.value_cache[1][0, 0, -1, 0] += 1
            return out

        with self.assertRaisesRegex(ValueError, "first adapted state mismatch"):
            self.collect(damage)
        self.assertFalse((self.root / "result.json").exists())
        mismatch = json.loads((self.root / "first-difference.json").read_text())
        self.assertEqual((mismatch["step"], mismatch["layer"], mismatch["role"]), (2, 1, "value"))
        rows = [
            json.loads((self.root / (name + ".trace.json")).read_text())["runs"][0]["steps"]
            for name in ("native", "adapted")
        ]
        self.assertEqual(*[[s["logits"] for s in r] for r in rows])
        self.assertEqual(*[[s["token_sha256"] for s in r] for r in rows])
        self.check_clean()

    def test_silent_delta_state_corruption_can_change_a_later_token(self):
        k = torch.tensor([[1.0, 0.0]], device="cpu")
        other = torch.tensor([[0.0, 1.0]], device="cpu")
        state = torch.tensor([[[0.0, 0.0], [0.0, 2.0]]], device="cpu")
        corrupted = state.clone()
        corrupted[:, 1] = torch.tensor([5.0, 0.0], device="cpu")
        for value in (k, other * 3):
            state, a = step(state, k, k, value, 1, 1)
            corrupted, b = step(corrupted, k, k, value, 1, 1)
            self.assertTrue(torch.equal(a, b))
            self.assertNotEqual(capture.fingerprint(state), capture.fingerprint(corrupted))
        self.assertEqual(
            (
                step(state, other, k, k, 1, 1)[1].argmax().item(),
                step(corrupted, other, k, k, 1, 1)[1].argmax().item(),
            ),
            (1, 0),
        )

    def test_within_arm_inconsistency_is_not_hidden_by_matching_first_round(self):
        calls = []

        def unstable(model, ids, cache):
            out = model(ids, cache)
            calls.append(1)
            if len(calls) == 6:
                out.past_key_values.recurrent_states[0] += 1
            return out

        with self.assertRaisesRegex(ValueError, "non-deterministic adapted.*recurrent"):
            self.collect(unstable)
        self.check_clean()

    def test_live_handoff_is_checked_against_the_previous_write(self):
        calls = []

        def drift(cache, i, kind):
            data = capture._cached(cache, i, kind)
            if i == 0:
                calls.append(i)
                if len(calls) == 2:
                    data["conv"] = data["conv"] + 1
            return data

        with self.assertRaisesRegex(ValueError, "cache handoff"):
            self.collect(reader=drift)
        self.check_clean()

    def test_wrong_implementation_never_reaches_inference(self):
        self.active["active"] = ["unreviewed"]
        (self.root / "bindings.json").write_text(json.dumps(self.active))
        with self.assertRaisesRegex(ValueError, "active cover"):
            self.collect()
        self.assertFalse((self.root / "native.trace.json").exists())
        self.check_clean()

    def test_skipped_execution_cannot_count_as_an_observed_layer(self):
        def skipped(model, ids, cache):
            return SimpleNamespace(logits=None, past_key_values=None)

        with self.assertRaisesRegex(ValueError, "missed decoder layers"):
            self.collect(skipped)
        self.check_clean()

    def test_bad_forward_always_restores_hooks(self):
        def fail(model, ids, cache):
            model.layers[0](model.table[ids])
            raise RuntimeError("interrupted")

        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.collect(fail)
        self.check_clean()
        self.assertFalse((self.root / "result.json").exists())

    def test_weights_prompt_and_nonfinite_evidence_are_rejected(self):
        self.tokens[0] += 1
        with self.assertRaisesRegex(ValueError, "input"):
            self.collect()
        self.tokens[0] -= 1
        self.model.table[1, 0] += 1
        with self.assertRaisesRegex(ValueError, "parameter drift"):
            self.collect()
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            capture.fingerprint(torch.tensor([float("nan")], device="cpu"))
        original = self.work["state_probe"]
        for key, value in (
            ("repeats", 1),
            ("prompt_tokens", True),
            ("decode_steps", 0),
            ("weights_sha256", "0" * 64),
        ):
            case = deepcopy(self.case)
            case["state_probe"][key] = value
            with self.assertRaises(ValueError):
                trace.freeze(case, original["layer_types"])


if __name__ == "__main__":
    unittest.main()
