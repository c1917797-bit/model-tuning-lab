"""Private arithmetic examples only. These packets are not runtime evidence."""

from copy import deepcopy
from pathlib import Path
import json
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import switch_speculation as spec
    from switch_trial import digest
finally:
    sys.path.pop(0)


def _seal(packet):
    review = packet["review"]
    review["payload_sha256"] = digest(packet["payload"])
    review.pop("review_sha256", None)
    review["review_sha256"] = digest(review)
    return packet


def _packet(payload, day):
    return _seal(
        dict(
            payload=payload,
            review=dict(author="test-a", reviewer="test-b", state="adopted", reviewed_on=day),
        )
    )


def enable(case, *, max_steps=4, reuse=True, workspace=4096, before="2026-01-10"):
    """Install a private capability example. Never use for a service."""
    runtime = digest("test-runtime")
    capability = _packet(
        dict(
            target_sha256=spec.target_sha256(case),
            physical_layers=case["model"]["structure"]["mtp_layers"],
            max_draft_steps=max_steps,
            layer_reuse=reuse,
            workspace_bytes_per_slot=workspace,
            runtime_sha256=runtime,
            evidence_sha256=digest("capability-example"),
        ),
        "2026-01-02",
    )
    case["speculation"] = {
        "schema": "switch-speculation/v1",
        "before": before,
        "runtime_sha256": runtime,
        "output_mode": "exact",
        "references": [digest(["example", w]) for w in case["workloads"]],
        "capability": capability,
        "history": [],
    }
    return case


def add(case, cfg, *, index=0, accepted=None, native=100, draft=20, verify=110, repeats=3):
    """One histogram packet for an exact configuration and workload, entirely in memory."""
    w = case["workloads"][index]
    width = case["traffic"][index]["concurrency"] if case.get("traffic") else w["batch"]
    remaining = w["output_tokens"] - 1
    hist = []
    while remaining > 0:
        proposed = min(cfg["mtp"], remaining)
        prefix = proposed if accepted is None else min(accepted, proposed)
        hist.append(dict(remaining=remaining, proposed=proposed, accepted=prefix, rounds=width))
        remaining -= min(remaining, 1 + prefix)
    history = case["speculation"]["history"]
    pin = digest(["example", cfg, w, len(history)])
    packet = _packet(
        dict(
            context_sha256=spec.context_sha256(case),
            settings=deepcopy(cfg),
            workload_sha256=digest(w),
            measured_on="2026-01-03",
            quality_pass=True,
            evidence_sha256=pin,
            runs=[
                dict(
                    sample_sha256=digest([pin, j]),
                    histogram=deepcopy(hist),
                    native_step_ns=native,
                    draft_round_ns=draft,
                    verify_round_ns=verify,
                )
                for j in range(repeats)
            ],
        ),
        "2026-01-05",
    )
    history.append(packet)
    return packet


class Speculation(unittest.TestCase):
    def setUp(self):
        self.case = json.loads((ROOT / "configs/switch_joint.json").read_text(encoding="utf-8"))
        self.case["workloads"] = self.case["workloads"][:1]
        self.cfg = dict(self.case["baseline"], mtp=3)

    def test_explicit_reuse_and_additional_per_rank_storage(self):
        case, cfg = self.case, self.cfg
        spec.validate(case)
        self.assertEqual(spec.max_steps(case), 1)
        self.assertEqual(spec.workspace_bytes(case, dict(cfg, mtp=1)), 0)
        with self.assertRaises(ValueError):
            spec.signals(case, cfg)
        enable(case, reuse=False)
        with self.assertRaisesRegex(ValueError, "capability"):
            spec.validate(case)
        enable(case)
        spec.validate(case)
        self.assertEqual(spec.max_steps(case), 4)
        self.assertEqual(spec.workspace_bytes(case, cfg), 32 * 3 * 4096)
        self.assertEqual(spec.workspace_bytes(case, dict(cfg, mtp=0)), 0)
        for n in range(1, 5):
            result = spec.signals(case, dict(cfg, mtp=n))
            self.assertFalse(result["known"])
            self.assertEqual(result["physical_layers"], 1)
            self.assertEqual(result["net_gain"], 0)
        with self.assertRaisesRegex(ValueError, "offline"):
            spec.validate(case, policy=dict(scope="service"))
        case["model"]["structure"]["mtp_layers"] = 0
        enable(case)
        with self.assertRaisesRegex(ValueError, "capability"):
            spec.validate(case)
        case.pop("speculation")
        spec.validate(case, policy=dict(scope="service"))
        self.assertEqual(spec.max_steps(case), 0)
        self.assertEqual(spec.signals(case, dict(cfg, mtp=0))["net_gain"], 0)

    def test_terminal_bonus_and_both_costs(self):
        case, cfg = enable(self.case), self.cfg
        packet = add(case, cfg)
        spec.validate(case)
        estimate = spec.signals(case, cfg)
        # 16 generated tokens include one from Prefill. Four verification
        # rounds yield 4, 4, 4, 3. The last accepted prefix has no bonus.
        self.assertTrue(estimate["known"])
        self.assertEqual(estimate["coverage"], 1)
        self.assertEqual(estimate["effective_tokens"], 15 / 4)
        self.assertAlmostEqual(estimate["net_gain"], (15 / 4) / 1.3 - 1)
        run = estimate["cells"][0]["runs"][0]
        self.assertEqual((run["accepted"], run["proposals"], run["tokens"]), (12, 12, 15))
        # One costly repeat must not be hidden by averaging faster runs.
        packet["payload"]["runs"][1]["draft_round_ns"] = 290
        _seal(packet)
        spec.validate(case)
        self.assertEqual(spec.signals(case, cfg)["net_gain"], (15 / 4) / 4 - 1)
        self.assertEqual(len(spec.evidence_ids(case)), 9)

    def test_complete_rejection_and_short_output_are_bounded(self):
        for output, accepted, expected in ((2, 1, 1), (3, 2, 2), (16, 0, 1)):
            self.case["workloads"][0]["output_tokens"] = output
            case = enable(self.case)
            add(case, self.cfg, accepted=accepted, draft=40, verify=100)
            spec.validate(case)
            result = spec.signals(case, self.cfg)
            self.assertEqual(result["effective_tokens"], expected)
            self.assertAlmostEqual(result["net_gain"], expected / 1.4 - 1)
        enable(self.case)
        add(self.case, self.cfg, native=100, verify=1, draft=1)
        spec.validate(self.case)
        result = spec.signals(self.case, self.cfg)
        self.assertLessEqual(result["net_gain"], result["effective_tokens"] - 1)

    def test_full_setting_and_workload_coverage_before_reward(self):
        case = self.case
        case["workloads"].append(dict(case["workloads"][0], batch=4, weight=0.75))
        enable(case)
        add(case, self.cfg)
        spec.validate(case)
        partial = spec.signals(case, self.cfg)
        self.assertEqual(partial["coverage"], 0.25)
        self.assertFalse(partial["known"])
        self.assertEqual(partial["net_gain"], 0)
        add(case, self.cfg, index=1, accepted=0)
        spec.validate(case)
        self.assertLess(spec.signals(case, self.cfg)["net_gain"], 0)
        for k, v in (("graph", 1), ("mtp", 2), ("tp", 2), ("kv_cache_gib", 24)):
            estimate = spec.signals(case, dict(self.cfg, **{k: v}))
            self.assertEqual(estimate["coverage"], 0)
            self.assertEqual(estimate["net_gain"], 0)
        case["baseline"]["graph"] = 1
        spec.validate(case)
        self.assertLess(spec.signals(case, self.cfg)["net_gain"], 0)

    def test_reused_evidence_and_resigned_other_setting_are_rejected(self):
        case = enable(self.case)
        first = add(case, self.cfg)
        second = add(case, dict(self.cfg, graph=1))
        spec.validate(case)
        for key in ("sample_sha256", "evidence_sha256"):
            bad = deepcopy(second)
            source, dst = first["payload"], bad["payload"]
            if key == "sample_sha256":
                source, dst = source["runs"][0], dst["runs"][0]
            dst[key] = source[key]
            case["speculation"]["history"][1] = _seal(bad)
            with self.assertRaisesRegex(ValueError, "reused"):
                spec.validate(case)
        case["speculation"]["history"] = [first]
        first["payload"]["settings"]["graph"] = 1
        with self.assertRaisesRegex(ValueError, "changed"):
            spec.validate(case)

    def test_runtime_shape_reference_and_trace_must_match(self):
        case = enable(self.case)
        add(case, self.cfg)
        for path, key, value in (
            ("model", "config_sha256", digest("new")),
            ("hardware", "soc", "changed"),
            ("speculation", "runtime_sha256", digest("runtime-drift")),
            ("speculation", "references", [digest("different-input")]),
            ("speculation", "output_mode", "natural"),
            (None, "batch_timeout_ms", 5),
            (None, "traffic", [dict(concurrency=2)]),
            (None, "checkpoints", dict(weights_sha256=digest("updated"))),
        ):
            altered = deepcopy(case)
            (altered[path] if path else altered)[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                spec.validate(altered)

    def test_explicit_policy_and_each_historical_setting_are_checked(self):
        case = enable(self.case)
        packet = add(case, self.cfg)
        policy = dict(
            scope="offline",
            runtime_sha256=case["speculation"]["runtime_sha256"],
            references=case["speculation"]["references"],
            output_mode="exact",
        )
        spec.validate(case, policy=policy)
        for field, value in (
            ("runtime_sha256", digest("other")),
            ("references", [digest("other")]),
            ("output_mode", "natural"),
        ):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "policy"):
                spec.validate(case, policy=dict(policy, **{field: value}))
        for key, value in (("tp", 0), ("graph", 2), ("gdn", True), ("max_num_seqs", 0)):
            invalid = deepcopy(packet)
            invalid["payload"]["settings"][key] = value
            case["speculation"]["history"] = [_seal(invalid)]
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "observation"):
                spec.validate(case)

    def test_natural_lengths_and_mixed_concurrency(self):
        case = self.case
        case["traffic"] = [dict(concurrency=2)]
        enable(case)
        case["speculation"]["output_mode"] = "natural"
        packet = add(case, self.cfg)
        for r in packet["payload"]["runs"]:
            r["histogram"] = [
                dict(remaining=3, proposed=3, accepted=2, rounds=1),
                dict(remaining=1, proposed=3, accepted=1, rounds=1),
            ]
        _seal(packet)
        spec.validate(case)
        self.assertEqual(spec.signals(case, self.cfg)["effective_tokens"], 2)
        case["speculation"]["output_mode"] = "exact"
        packet["payload"]["context_sha256"] = spec.context_sha256(case)
        _seal(packet)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            spec.validate(case)

    def test_cannot_invent_prefixes_or_drop_tail_rounds(self):
        case = enable(self.case)
        good = add(case, self.cfg)
        for kind in ("missing", "extra", "float", "prefix", "overshoot", "draft", "verify", "runs"):
            bad = deepcopy(good)
            runs = bad["payload"]["runs"]
            run = runs[0]
            hist = run["histogram"]
            if kind == "missing":
                hist.pop()
            elif kind == "extra":
                hist.append(dict(hist[0]))
            elif kind == "float":
                hist[0]["accepted"] = 3.0
            elif kind == "prefix":
                hist[0]["proposed"] = 1
            elif kind == "overshoot":
                hist[0]["proposed"] = 4
            elif kind == "runs":
                runs.pop()
            else:
                run[kind + "_round_ns"] = 0
            case["speculation"]["history"] = [_seal(bad)]
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                spec.validate(case)

    def test_independent_review_as_of_cutoff_and_quality_gate(self):
        case = enable(self.case)
        good = add(case, self.cfg)
        with self.assertRaisesRegex(ValueError, "cutoff"):
            spec.validate(case, before="2026-01-03")
        for part, key, value in (
            ("review", "reviewer", " TEST-A "),
            ("review", "state", "pending"),
            ("review", "reviewed_on", "2026-01-10"),
            ("payload", "measured_on", "2026-01-06"),
            ("payload", "measured_on", "2026-01-01"),
            ("payload", "quality_pass", False),
            ("payload", "synthetic", True),
            ("payload", "evidence_sha256", "0" * 64),
        ):
            bad = deepcopy(good)
            bad[part][key] = value
            case["speculation"]["history"] = [_seal(bad)]
            with self.subTest(key=key), self.assertRaises(ValueError):
                spec.validate(case)


if __name__ == "__main__":
    unittest.main()
