"""Synthetic clocks for the native Prefill length protocol. No runtime or device imports."""

from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
try:
    import switch_gdn_lengths as lengths
    import switch_gdn_profile as gdn
    from switch_trial import digest
finally:
    sys.path.pop(0)


def _state(n):
    def tensor(*shape):
        return dict(dtype="FP32", shape=list(shape), sha256=digest([n, *shape]))

    layers = []
    for i in range(3):
        layer = dict(hidden=tensor(1, n, 32))
        if i == 1:
            layer.update(key=tensor(1, 2, n, 8), value=tensor(1, 2, n, 8))
        else:
            layer.update(conv=tensor(1, 544, 4), recurrent=tensor(1, 4, 8, 128))
        layers.append(layer)
    return dict(
        input_sha256=digest(lengths._prompt(n)),
        token_sha256=digest(n),
        cache_before_sha256=None,
        logits=tensor(1, 128),
        layers=layers,
    )


def _raw(protocol):
    samples = []
    cursor = 0
    for stage, i, n in lengths._schedule():
        windows = []
        if stage == "measure":
            for layer in (0, 2):
                start = cursor + 10
                cursor = start
                events = []
                for name, (ins, outs) in gdn._layout(n).items():
                    span = (i + 1) * 10 * (2 if n > 64 else 1) if name == gdn.CHUNK else 1
                    events.append(
                        dict(
                            name=name,
                            input_shapes=ins,
                            output_shapes=outs,
                            start_ns=cursor + 1,
                            end_ns=cursor + 1 + span,
                        )
                    )
                    cursor += span + 1
                windows.append(
                    dict(
                        step=0,
                        layer=layer,
                        start_ns=start,
                        end_ns=cursor + 1,
                        io_shapes=[[1, n, 32]] * 2,
                        events=events,
                    )
                )
        samples.append(
            dict(
                stage=stage,
                round=i,
                length=n,
                run_id=digest([stage, i, n]),
                state=_state(n),
                windows=windows,
            )
        )
    return dict(protocol=deepcopy(protocol), samples=samples, rollback=True)


class Lengths(unittest.TestCase):
    def setUp(self):
        sites = {k: dict() for k in gdn._layout(5)}
        sites[gdn.CHUNK]["source_chunk_size"] = 64
        protocol = dict(sites=sites, example_max_model_len=64)
        case = dict(
            model=dict(
                dtype="FP32",
                structure=dict(
                    hidden_size=32,
                    num_key_value_heads=2,
                    head_dim=8,
                    linear_num_key_heads=2,
                    linear_key_head_dim=8,
                    linear_num_value_heads=4,
                    linear_value_head_dim=128,
                    linear_conv_kernel_dim=4,
                ),
            )
        )
        spec = dict(
            vocab_size=128, layer_types=["linear_attention", "full_attention", "linear_attention"]
        )
        self.args = (protocol, case, spec, _state(5))
        self.raw = _raw(protocol)

    def test_padding_fixed_prefix_and_order_balanced_pairs(self):
        full = lengths._prompt(128)
        self.assertEqual(full[:5], [7, 99, 51, 6, 12])
        report = lengths.summarize(self.raw, *self.args)
        self.assertFalse(report["service_evidence"] or report["deployment_permitted"])
        seq = [5, 63, 64, 65, 127, 128]
        self.assertEqual(
            [x["length"] for x in self.raw["samples"] if x["stage"] == "measure"],
            (seq + seq[::-1]) * 2,
        )
        for n, pad in zip(seq, [59, 1, 0, 63, 1, 0]):
            self.assertEqual(full[:n], lengths._prompt(n))
            row = report["profile"][str(n)]
            self.assertEqual(row["inferred_padding_tokens"], pad)
            self.assertEqual(row["chunk_calls"], 8)
            self.assertEqual(row["median_chunk_pair_ns"], 100 if n > 64 else 50)
            self.assertEqual(row["exceeds_example_max_model_len"], n > 64)
        self.assertEqual(report["boundary"]["64_to_65"]["paired_ratios"], [2] * 4)
        self.assertEqual(report["boundary"]["63_to_64"]["median_paired_ratio"], 1)
        self.assertEqual(report["boundary"]["127_to_128"]["median_paired_ratio"], 1)

    def test_scope_and_schedule_cannot_hide_drift(self):
        for bad in (
            "feedback",
            "state",
            "prompt",
            "cache",
            "gate",
            "dispatch",
            "clock",
            "shape",
            "layer",
            "length",
            "round",
            "duplicate",
            "partial",
            "rollback",
            "warmup",
        ):
            raw = deepcopy(self.raw)
            rows = raw["samples"]
            measured = rows[9]
            event = measured["windows"][0]["events"][4]
            if bad == "feedback":
                raw["protocol"]["feedback_sha256"] = digest("different")
            elif bad == "state":
                rows[-1]["state"]["logits"]["sha256"] = digest("drift")
            elif bad == "prompt":
                measured["state"]["input_sha256"] = digest([1])
            elif bad == "cache":
                measured["state"]["layers"][0]["conv"]["shape"] = [1]
            elif bad == "gate":
                rows[0]["state"]["token_sha256"] = digest("drift")
            elif bad == "dispatch":
                event["name"] = gdn.RECURRENT
            elif bad == "clock":
                event["end_ns"] = event["start_ns"]
            elif bad == "shape":
                event["input_shapes"][0] = [1, 64, 4, 8]
            elif bad == "layer":
                measured["windows"][0]["layer"] = 2
            elif bad == "length":
                measured["length"] = 129
            elif bad == "round":
                measured["round"] = 2
            elif bad == "duplicate":
                measured["run_id"] = rows[0]["run_id"]
            elif bad == "partial":
                rows.pop()
            elif bad == "rollback":
                raw["rollback"] = False
            else:
                rows[1]["windows"] = measured["windows"]
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                lengths.summarize(raw, *self.args)

    def test_requires_existing_feedback_before_model_or_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve()
            probe = folder / "probe"
            feedback = folder / "feedback"
            for study in (None, folder / "study"):
                decision = dict(
                    replayed=True,
                    targets={},
                    feedback=dict(action="profile_native_gdn", operator_enabled=False),
                )
                with (
                    patch.object(lengths.switch_improve, "run", return_value=decision) as verify,
                    patch.object(
                        lengths, "collect", side_effect=AssertionError("unexpected execution")
                    ),
                ):
                    with self.assertRaisesRegex(ValueError, "did not request"):
                        lengths.run(probe, feedback=feedback, study=study, out=folder / "out")
                    verify.assert_called_once_with(probe, prior=study, replay=feedback)
                    self.assertFalse((folder / "out").exists())

    def test_replay_does_not_repeat_collection(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(lengths, "_source", return_value=self.args),
        ):
            folder = Path(tmp)
            probe = folder / "probe"
            feedback = folder / "feedback"
            feedback.mkdir()
            out = feedback / "lengths"
            with patch.object(lengths, "collect", return_value=self.raw):
                expected = lengths.run(probe, feedback=feedback, out=out)
            with patch.object(
                lengths, "collect", side_effect=AssertionError("unexpected execution")
            ):
                self.assertEqual(lengths.run(probe, feedback=feedback, replay=out), expected)
                f = out / "report.json"
                f.write_bytes(f.read_bytes().replace(b'"chunk_calls": 8', b'"chunk_calls": 9'))
                with self.assertRaisesRegex(ValueError, "drift"):
                    lengths.run(probe, feedback=feedback, replay=out)


if __name__ == "__main__":
    unittest.main()
