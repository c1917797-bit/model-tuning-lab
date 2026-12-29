"""Synthetic clocks exercise the recomputation contract only. No timing claims."""

from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
try:
    import switch_hybrid_study as study
    from switch_trial import digest
finally:
    sys.path.pop(0)


def _events(seq, start, patched):
    layout = study._layout(seq)
    rows = {}
    for key in sorted(layout):
        role, shape = layout[key]
        parent = key.rpartition(".")[0]
        if parent in rows:
            left = rows[parent]["start_ns"] + (35 if key.endswith("q_norm") else 10)
            duration = 10
        else:
            start += 1000
            left = start
            duration = {"gdn": 200, "moe": 400 if patched else 100, "attention": 100}.get(role, 20)
        rows[key] = dict(name=key, shape=list(shape), start_ns=left, end_ns=left + duration)
    return list(rows.values())


class Study(unittest.TestCase):
    def setUp(self):
        self.protocol = dict(scope="offline", probe_sha256=digest("sample"))
        self.gold = [dict(token_sha256=digest(i)) for i in range(4)]
        tokens = digest([s["token_sha256"] for s in self.gold])
        gate = {
            k: dict(
                steps=deepcopy(self.gold),
                run_id=digest(k),
                dispatch=study._dispatch(k == "patched", 1),
            )
            for k in study.GATES
        }
        samples = []
        cursor = 0
        for stage, pair, arm in study._schedule():
            enabled = arm == "patched"
            sample = dict(stage=stage, pair=pair, arm=arm, dispatch=study._dispatch(enabled, 2))
            for label in ("warmup", "measured"):
                dt = 2_000_000 if not enabled else 3_000_000
                if label == "warmup" or stage == "profile":
                    dt = 100_000_000
                stamps = [cursor + 1 + i * dt for i in range(5)]
                cursor = stamps[-1]
                run = dict(stamp_ns=stamps, step_ns=[dt] * 4, tokens_sha256=tokens, events=[])
                if label == "warmup":
                    run["hits"] = study._dispatch(enabled, 1)["hits"]
                elif stage == "profile":
                    for i, t in enumerate(stamps[:-1]):
                        run["events"].extend(_events(1 if i else 5, t, enabled))
                sample[label] = run
            samples.append(sample)
        self.raw = dict(protocol=self.protocol, gate=gate, samples=samples)

    def report(self, raw=None):
        return study.summarize(self.raw if raw is None else raw, self.protocol, self.gold)

    def test_interleaving_and_timing_exclude_warmup_and_hooks(self):
        order = [s["arm"] for s in self.raw["samples"]]
        self.assertEqual(order, ["native", "patched", "patched", "native"] * 4)
        result = self.report()
        self.assertFalse(result["service_evidence"] or result["deployment_permitted"])
        times = result["timing"]
        for key in ("first_token_ms", "mean_decode_interval_ms"):
            self.assertEqual(times[key]["median"], dict(native=2, patched=3))
            self.assertEqual(times[key]["paired_relative_changes"], [0.5] * 6)
        throughput = times["output_tokens_per_second"]
        self.assertEqual(throughput["median"]["native"], 500)
        self.assertAlmostEqual(throughput["median_paired_change"], -1 / 3)

    def test_nested_norm_subtracted_from_gdn(self):
        phases = self.report()["profile"]
        for phase, n, shape in (("prefill", 4, "20x128"), ("decode", 12, "4x128")):
            row = phases[phase]
            self.assertTrue(row["dominant_changed"])
            self.assertEqual(row["native"]["dominant_tracked"], "gdn")
            self.assertEqual(row["patched"]["dominant_tracked"], "moe")
            native = row["native"]
            groups = native["groups"]
            self.assertEqual(groups["gdn"]["exclusive_ns"], 190 * n)
            self.assertEqual(groups["gated_norm"]["exclusive_ns"], 10 * n)
            self.assertEqual(groups["gated_norm"]["shapes"], {shape: n})
            self.assertEqual(groups["gated_norm"]["calls"], n)
            self.assertEqual(
                sum(r["exclusive_ns"] for r in groups.values()) + native["unattributed_ns"],
                native["wall_ns"],
            )

    def test_missing_arm_drift_fallback_or_wrong_clock_fails(self):
        for label in (
            "partial",
            "input",
            "arm",
            "state",
            "rollback",
            "hit",
            "warm",
            "order",
            "duration",
            "token",
            "hook",
        ):
            raw = deepcopy(self.raw)
            samples = raw["samples"]
            run = samples[1]["measured"]
            if label == "partial":
                samples.pop()
            elif label == "input":
                raw["protocol"]["scope"] = "service"
            elif label == "arm":
                samples[0]["arm"] = "patched"
            elif label == "state":
                raw["gate"]["patched"]["steps"][0]["token_sha256"] = digest("different")
            elif label == "rollback":
                raw["gate"]["restored"]["dispatch"]["restored"] = False
            elif label == "hit":
                samples[1]["dispatch"]["stats"]["fallback"] = 1
            elif label == "warm":
                samples[1]["warmup"]["hits"] = {}
            elif label == "order":
                run["stamp_ns"][2] = run["stamp_ns"][1]
            elif label == "duration":
                run["step_ns"][0] += 1
            elif label == "token":
                run["tokens_sha256"] = digest("wrong")
            else:
                run["events"] = [{}]
            with self.subTest(label=label), self.assertRaises(ValueError):
                self.report(raw)

    def test_missing_or_crossing_modules_do_not_double_count(self):
        for bad in ("shape", "cross", "missing", "duplicate"):
            raw = deepcopy(self.raw)
            rows = raw["samples"][-1]["measured"]["events"]
            if bad == "shape":
                rows[0]["shape"] = [99]
            if bad == "cross":
                child = next(e for e in rows if e["name"].endswith("linear_attn.norm"))
                child["end_ns"] += 500
            if bad == "missing":
                rows.pop()
            if bad == "duplicate":
                rows[1]["name"] = rows[0]["name"]
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.report(raw)

    def test_replay_does_not_run_model_and_rejects_modified_summary_or_raw(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(study, "_source", return_value=(self.protocol, {}, self.gold)),
        ):
            path = Path(tmp) / "study"
            with patch.object(study, "collect", return_value=self.raw):
                expected = study.run(tmp + "-probe", out=path)
            with patch.object(study, "collect", side_effect=AssertionError("unexpected execution")):
                self.assertEqual(study.run(tmp + "-probe", replay=path), expected)
                for name in ("raw", "report"):
                    f = path / (name + ".json")
                    data = f.read_bytes()
                    changed = dict(json.loads(data), unexpected=True)
                    f.write_text(json.dumps(changed), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "drift"):
                        study.run(tmp + "-probe", replay=path)
                    f.write_bytes(data)


if __name__ == "__main__":
    unittest.main()
