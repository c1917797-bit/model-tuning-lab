"""CPU-only TP state reconstruction. No distributed groups, checkpoints or device calls."""

from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[2]
with patch.object(sys, "path", [str(ROOT / "scripts"), *sys.path]):
    import switch_ascend_trace_merge as tp
    import switch_ascend_trace_worker as worker
    import switch_state_trace as contract
    from switch_trial import digest, script_id

FULL = "full_attention"
LINEAR = "linear_attention"


def _sample(shape, dtype=torch.float32):
    return torch.arange(shape.numel(), dtype=torch.int32).remainder(197).to(dtype).reshape(shape)


def _split_state(conv, recurrent, layout):
    # Split the complete logical tensor into global projected Q/K/V blocks first.
    width = layout["linear_num_key_heads"] * layout["linear_key_head_dim"]
    q = conv[:, :width]
    k = conv[:, width : 2 * width]
    v = conv[:, 2 * width :]
    return [
        dict(conv=torch.cat([a, b, c], dim=1), recurrent=s)
        for a, b, c, s in zip(*(t.chunk(layout["tp"], dim=1) for t in (q, k, v, recurrent)))
    ]


class Merge(unittest.TestCase):
    def setUp(self):
        self.case = dict(
            baseline=dict(tp=4, dp=1, pp=1, max_model_len=16),
            model=dict(
                dtype="FP32",
                layer_types=[LINEAR, FULL],
                structure=dict(
                    linear_layers=1,
                    full_layers=1,
                    num_hidden_layers=2,
                    hidden_size=4,
                    num_attention_heads=16,
                    num_key_value_heads=8,
                    head_dim=2,
                    linear_num_key_heads=4,
                    linear_num_value_heads=8,
                    linear_key_head_dim=2,
                    linear_value_head_dim=3,
                    linear_conv_kernel_dim=4,
                ),
            ),
            state_probe=dict(
                prompt_tokens=3,
                decode_steps=1,
                repeats=2,
                vocab_size=8,
                input_sha256=digest([1, 4, 2]),
                weights_sha256=digest("fixture"),
            ),
        )
        self.layout = tp.make_layout(self.case)
        self.conv = _sample(torch.Size([1, 40, 4]))
        self.ssm = _sample(torch.Size([1, 8, 2, 3]))
        self.parts = _split_state(self.conv, self.ssm, self.layout)

    def test_joint_tp4_dimensions_and_conv_tail(self):
        case = json.loads((ROOT / "configs/switch_joint.json").read_bytes())
        layout = tp.make_layout(case)
        self.assertEqual(layout["tp"], 4)
        self.assertEqual(layout, json.loads(json.dumps(layout)))
        self.assertEqual(tp.code_pin(), script_id("switch_ascend_trace_merge.py"))
        # Exercise one full-width layer of each type, without loading model weights.
        conv = _sample(torch.Size([1, 10240, 3]), torch.bfloat16)
        ssm = _sample(torch.Size([1, 48, 128, 128]))
        parts = _split_state(conv, ssm, layout)
        self.assertEqual(parts[0]["conv"].shape, (1, 2560, 3))
        self.assertEqual(parts[0]["recurrent"].shape, (1, 12, 128, 128))
        combined = tp.merge(parts, layout=layout, kind=LINEAR)
        self.assertTrue(torch.equal(combined["conv"], conv))
        self.assertTrue(torch.equal(combined["recurrent"], ssm))
        self.assertFalse(torch.equal(torch.cat([row["conv"] for row in parts], 1), conv))
        keys = _sample(torch.Size([1, 4, 5, 256]), torch.bfloat16)
        kv = [dict(key=k, value=-k) for k in keys.chunk(4, dim=1)]
        out = tp.merge(kv, layout=layout, kind=FULL)
        self.assertTrue(torch.equal(out["key"], keys))
        self.assertTrue(torch.equal(out["value"], -keys))

    def test_reference_step_and_handoff_match_for_tp1_tp2_tp4(self):
        original = deepcopy(self.case)
        for degree in (1, 2, 4):
            self.case["baseline"]["tp"] = degree
            layout = tp.make_layout(self.case)
            spec = contract.freeze(self.case, [LINEAR, FULL])
            previous = None
            for i in range(2):
                k = _sample(torch.Size([1, 8, 3 + i, 2]))
                kv = [dict(key=part, value=part + 2) for part in k.chunk(degree, dim=1)]
                pieces = _split_state(self.conv, self.ssm, layout)
                recovered = [
                    tp.merge(pieces, layout=layout, kind=LINEAR),
                    tp.merge(kv, layout=layout, kind=FULL),
                ]
                hidden = torch.zeros(1, 1 if i else 3, 4)
                layers = []
                for observed, expected in zip(
                    recovered,
                    (
                        dict(conv=self.conv, recurrent=self.ssm),
                        dict(key=k, value=k + 2),
                    ),
                ):
                    layer = {"hidden": worker._fingerprint(hidden)}
                    for name, tensor in observed.items():
                        self.assertTrue(tensor.is_contiguous())
                        layer[name] = worker._fingerprint(tensor)
                        self.assertEqual(layer[name], worker._fingerprint(expected[name]))
                    layers.append(layer)
                row = dict(
                    layers=layers,
                    logits=worker._fingerprint(torch.zeros(1, 8)),
                    input_sha256=previous["token_sha256"] if previous else spec["input_sha256"],
                    token_sha256=digest([3]),
                    cache_before_sha256=contract.cache_digest(previous["layers"])
                    if previous
                    else None,
                )
                contract._step(row, i, self.case, spec, previous)
                previous = row
        self.assertEqual(self.case, original)

    def test_full_attention_only_without_gdn_dimensions(self):
        case = deepcopy(self.case)
        case["model"].update(
            dtype="FP16",
            layer_types=[FULL],
            structure=dict(
                num_attention_heads=16,
                num_key_value_heads=1,
                head_dim=2,
                num_hidden_layers=1,
                full_layers=1,
                linear_layers=0,
            ),
        )
        layout = tp.make_layout(case)
        key = _sample(torch.Size([1, 1, 528, 2]), torch.float16)
        shards = [dict(key=key.clone(), value=key + 1) for _ in range(4)]
        out = tp.merge(shards, layout=layout, kind=FULL)
        self.assertTrue(torch.equal(out["key"], key))
        self.assertTrue(torch.equal(out["value"], key + 1))
        with self.assertRaisesRegex(ValueError, "missing linear"):
            tp.merge(self.parts, layout=dict(layout, dtype="FP32"), kind=LINEAR)
        with self.assertRaisesRegex(ValueError, "length"):
            tp.merge(
                [{k: torch.cat((t, t), 2) for k, t in s.items()} for s in shards],
                layout=layout,
                kind=FULL,
            )

    def test_check_replica_bits_before_collapsing_gqa(self):
        layout = dict(self.layout, num_key_value_heads=2)
        kv = [
            dict(
                key=torch.full((1, 1, 2, 2), float(i // 2)),
                value=torch.full((1, 1, 2, 2), float(5 + i // 2)),
            )
            for i in range(4)
        ]
        out = tp.merge(kv, layout=layout, kind=FULL)
        self.assertEqual(out["key"][0, :, 0, 0].tolist(), [0, 1])
        self.assertEqual(out["value"][0, :, 0, 0].tolist(), [5, 6])
        for role, rank, val in (("key", 1, -0.0), ("value", 3, -7.0)):
            drift = deepcopy(kv)
            drift[rank][role][0, 0, 0, 0] = val
            with self.assertRaisesRegex(ValueError, role + " replica"):
                tp.merge(drift, layout=layout, kind=FULL)

    def test_shard_coverage_and_dimensions_are_strict(self):
        for edit in (
            lambda p: p.pop(),
            lambda p: p[0].pop("conv"),
            lambda p: p[1].update(extra=torch.zeros(1)),
            lambda p: p[2].update(conv=p[2]["conv"][:, :, :-1]),
            lambda p: p[3].update(conv=p[3]["conv"][:, :-1]),
            lambda p: p[0].update(recurrent=p[0]["recurrent"].transpose(-1, -2)),
            lambda p: p[1].update(recurrent=p[1]["recurrent"].half()),
            lambda p: p[2]["conv"].fill_(float("nan")),
        ):
            pieces = deepcopy(self.parts)
            edit(pieces)
            with self.assertRaises(ValueError):
                tp.merge(pieces, layout=self.layout, kind=LINEAR)
        k = torch.zeros(1, 2, 3, 2)
        for bad in (torch.zeros(1, 2, 4, 2), torch.zeros(1, 2, 3, 3), k.half(), k + float("inf")):
            kv = [dict(key=k, value=k) for _ in range(4)]
            kv[3]["value"] = bad
            with self.assertRaises(ValueError):
                tp.merge(kv, layout=self.layout, kind=FULL)

    def test_changed_one_rank_local_state_changes_global_fingerprint(self):
        before = tp.merge(self.parts, layout=self.layout, kind=LINEAR)
        self.parts[2]["conv"][0, 0, 2] += 1
        after = tp.merge(self.parts, layout=self.layout, kind=LINEAR)
        self.assertTrue(torch.equal(self.conv, before["conv"]))
        self.assertNotEqual(worker._fingerprint(before["conv"]), worker._fingerprint(after["conv"]))
        self.assertEqual(torch.nonzero(after["conv"] != before["conv"]).tolist(), [[0, 4, 2]])
        self.assertTrue(torch.equal(before["recurrent"], after["recurrent"]))

    def test_reject_uneven_heads_and_wrong_group(self):
        for delta in (
            dict(num_key_value_heads=3),
            dict(num_attention_heads=9),
            dict(linear_num_key_heads=6),
            dict(linear_num_value_heads=9),
            dict(linear_num_key_heads=0),
            dict(head_dim=True),
        ):
            case = deepcopy(self.case)
            case["model"]["structure"].update(delta)
            with self.assertRaises(ValueError):
                tp.make_layout(case)
        for delta in (dict(tp=True), dict(tp=0), dict(dp=2), dict(pp=2)):
            case = deepcopy(self.case)
            case["baseline"].update(delta)
            with self.assertRaises(ValueError):
                tp.make_layout(case)
        with self.assertRaises(ValueError):
            tp.merge(self.parts, layout=dict(self.layout, tp=False), kind=LINEAR)
        with self.assertRaises(ValueError):
            tp.merge(self.parts, layout=self.layout, kind="unknown")


if __name__ == "__main__":
    unittest.main()
