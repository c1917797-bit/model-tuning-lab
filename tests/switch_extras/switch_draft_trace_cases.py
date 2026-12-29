"""Synthetic private histories in memory. Never a source of approvals or service evidence."""

from collections import Counter, defaultdict
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

import switch_aux_planning_cases as aux
import switch_speculation_cases as fixture

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import switch_draft_trace as audit
    import switch_speculation as spec
    from switch_trial import digest
finally:
    sys.path.pop(0)


def _paths(run):
    remaining = Counter()
    options = defaultdict(list)
    for row in run["histogram"]:
        r, p, a, n = (row[k] for k in ("remaining", "proposed", "accepted", "rounds"))
        options[r].extend([(p, a)] * n)
        remaining[r] += n
        remaining[max(0, r - a - 1)] -= n
    paths = []
    for start in sorted(remaining.elements(), reverse=True):
        steps = []
        r = start
        while r > 0:
            p, a = options[r].pop()
            steps.append((p, a))
            r -= a + 1
        paths.append((start, steps))
    return paths


def _arm(role, cfg, work, reference, runtime, paths, run, start):
    requests, end = [], start
    for ref, (length, steps) in zip(reference, paths):
        tokens = [(ref["id"] + j) % 2 for j in range(length + 1)]
        row = dict(
            id=ref["id"],
            prompt_sha256=ref["prompt_sha256"],
            input_tokens=work["input_tokens"],
            first_token=tokens[0],
            first_ns=start,
            finish="stop",
        )
        now = start
        if role == "native":
            row["steps"] = []
            for token in tokens[1:]:
                now += run["native_step_ns"]
                row["steps"].append(dict(token=token, end_ns=now))
        else:
            row["rounds"] = []
            cursor = 1
            for p, a in steps:
                target = tokens[cursor : cursor + p + 1]
                emitted = target[: a + 1]
                middle = now + run["draft_round_ns"]
                now = middle + run["verify_round_ns"]
                row["rounds"].append(
                    dict(
                        draft=target[:a]
                        + [1 - target[k] if k < len(target) else 0 for k in range(a, p)],
                        verified=target,
                        accepted=a,
                        emitted=emitted,
                        rollback=p - a,
                        draft_end_ns=middle,
                        end_ns=now,
                    )
                )
                cursor += len(emitted)
        requests.append(row)
        end = max(end, now)
    return (
        dict(
            settings=dict(cfg, mtp=0) if role == "native" else deepcopy(cfg),
            sample_sha256=digest(["test-only", role, start]),
            runtime_sha256=runtime,
            requests=requests,
        ),
        end,
    )


def trace_for(case, *, prompts=None):
    """Rebind illustrative packet IDs for the local test fixture, never for a real capture."""
    plan = case["speculation"]
    cap = plan["capability"]
    cap["payload"]["target_sha256"] = spec.target_sha256(case)
    fixture._seal(cap)
    refs = {}
    loads = {digest(w): w for w in case["workloads"]}
    prompts = prompts or {}
    assert prompts.keys() <= loads.keys()
    for i, (key, w) in enumerate(loads.items()):
        width = case["traffic"][i]["concurrency"] if case.get("traffic") else w["batch"]
        pins = prompts.get(key, [digest(["example-prompt", key, j]) for j in range(width)])
        assert len(pins) == width
        lengths = [w["output_tokens"]] * width
        for packet in plan["history"]:
            data = packet["payload"]
            if data["workload_sha256"] == key:
                lengths = [r + 1 for r, _ in _paths(data["runs"][0])]
                break
        refs[key] = [
            dict(
                id=j,
                prompt_sha256=pins[j],
                answer_sha256=digest([(j + k) % 2 for k in range(lengths[j])]),
            )
            for j in range(width)
        ]
    plan["references"] = [digest(values) for values in refs.values()]
    trace = dict(schema=audit.SCHEMA, packets=[])
    start = 100
    context = spec.context_sha256(case)
    for item in plan["history"]:
        data = item["payload"]
        data["context_sha256"] = context
        key = data["workload_sha256"]
        record = {
            k: deepcopy(data[k])
            for k in ("context_sha256", "settings", "workload_sha256", "measured_on")
        }
        record.update(reference=deepcopy(refs[key]), runs=[])
        for j, run in enumerate(data["runs"]):
            paths = _paths(run)
            raw = {}
            for role in ("treatment", "native") if j % 2 else ("native", "treatment"):
                raw[role], end = _arm(
                    role,
                    data["settings"],
                    loads[key],
                    refs[key],
                    plan["runtime_sha256"],
                    paths,
                    run,
                    start,
                )
                start = end + 100
            record["runs"].append(raw)
            run["sample_sha256"] = digest(raw)
        trace["packets"].append(record)
        data["evidence_sha256"] = digest(record)
        fixture._seal(item)
    return trace


class DraftTrace(unittest.TestCase):
    def small(self, *, accepted=1, length=8, width=1, loads=1):
        case = json.loads((ROOT / "configs/switch_joint.json").read_text(encoding="utf-8"))
        case["workloads"] = [
            dict(input_tokens=32 + i, output_tokens=length, batch=width, weight=1 / loads)
            for i in range(loads)
        ]
        fixture.enable(case)
        for i in range(loads):
            fixture.add(case, dict(case["baseline"], mtp=3), index=i, accepted=accepted)
        trace = trace_for(case)
        return case, trace

    @staticmethod
    def rebind(case, trace, i=0):
        # An independently re-sealed test hash must not bypass semantic checks.
        item = case["speculation"]["history"][i]
        packet = trace["packets"][i]
        for run, raw in zip(item["payload"]["runs"], packet["runs"]):
            run["sample_sha256"] = digest(raw)
        item["payload"]["evidence_sha256"] = digest(packet)
        fixture._seal(item)

    @staticmethod
    def run_args(case, trace):
        w = case["workloads"][0]
        rec = trace["packets"][0]
        return dict(
            settings=rec["settings"],
            runtime_sha256=case["speculation"]["runtime_sha256"],
            reference=rec["reference"],
            input_tokens=w["input_tokens"],
            output_tokens=w["output_tokens"],
        )

    def test_complete_visual_example_and_private_summary(self):
        case = aux.example()
        case["model"]["visual_processor_sha256"] = digest("local-test")
        prompts = {
            digest(w): [digest(["visual", i, j]) for j in range(w["batch"])]
            for i, w in enumerate(case["workloads"])
            if "vision" in w
        }
        trace = trace_for(case, prompts=prompts)
        identity = digest(case)
        result = audit.verify(case, trace)
        self.assertEqual(digest(case), identity)
        self.assertEqual(result["trace_sha256"], digest(trace))
        self.assertEqual(result["packets"], 12)
        self.assertEqual(result["runs"], 36)
        self.assertEqual(result["requests"], 3 * 3 * 66)
        self.assertEqual(result["rounds"], 3 * 66 * (8 + 5 + 15))
        self.assertEqual(result["accepted"] + result["rollback"], result["proposals"])
        self.assertEqual(len(set(result["sample_ids"])), 72)
        self.assertFalse(result["device_requested"] or result["deployment_permitted"])
        for record in trace["packets"]:
            key = record["workload_sha256"]
            if key in prompts:
                self.assertEqual([r["prompt_sha256"] for r in record["reference"]], prompts[key])
        for field in ("prompt_sha256", "first_token", "emitted", "verified", "histogram"):
            self.assertNotIn(field, json.dumps(result, allow_nan=False))

    def test_stop_at_first_rejection_and_check_correction(self):
        case, trace = self.small()
        raw = trace["packets"][0]["runs"][0]
        args = self.run_args(case, trace)
        event = raw["treatment"]["requests"][0]["rounds"][0]
        event["draft"][2] = event["verified"][2]
        result = audit.summarize_run(raw, **args)
        self.assertEqual(result["histogram"][0]["accepted"], 1)
        for key, value in (
            ("accepted", 2),
            ("accepted", True),
            ("rollback", 0),
            ("emitted", event["verified"][:3]),
            ("emitted", event["draft"][:2]),
            ("verified", event["verified"][:2]),
            ("draft", [True, 42, 42]),
        ):
            altered = deepcopy(raw)
            altered["treatment"]["requests"][0]["rounds"][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.summarize_run(altered, **args)

    def test_vocabulary_covers_uncommitted_suffixes_as_well_as_output(self):
        case, trace = self.small()
        audit.verify(case, trace, vocab_size=2)
        with self.assertRaisesRegex(ValueError, "token"):
            audit.verify(case, trace, vocab_size=1)
        case["model"]["vocab_size"] = 2
        trace = trace_for(case)
        self.assertEqual(audit.verify(case, trace), audit.verify(case, trace, vocab_size=2))
        for invalid in (3, 0, True, 2.0):
            with self.subTest(vocab=invalid), self.assertRaisesRegex(ValueError, "vocabulary"):
                audit.verify(case, trace, vocab_size=invalid)
        for key in ("draft", "verified", "emitted", "native", "first_token"):
            altered = deepcopy(trace)
            raw = altered["packets"][0]["runs"][0]
            row = raw["treatment"]["requests"][0]
            if key == "native":
                raw["native"]["requests"][0]["steps"][1]["token"] = 2
            elif key == "first_token":
                row[key] = 2
            else:
                # The last proposed and verified tokens are after the first rejection.
                row["rounds"][0][key][-1] = 2
            self.rebind(case, altered)
            with self.subTest(field=key), self.assertRaisesRegex(ValueError, "token|prefill"):
                audit.verify(case, altered)
            with self.assertRaises(ValueError):
                audit.summarize_run(raw, **self.run_args(case, altered), vocab_size=2)

    def test_last_slot_does_not_create_a_bonus_or_keep_discarded_tail(self):
        case, trace = self.small(accepted=None, length=2)
        args = self.run_args(case, trace)
        raw = trace["packets"][0]["runs"][0]
        event = raw["treatment"]["requests"][0]["rounds"][0]
        event["draft"].extend([22, 33])
        event["rollback"] = 2
        run = audit.summarize_run(raw, **args)
        self.assertEqual(run["histogram"], [dict(remaining=1, proposed=3, accepted=1, rounds=1)])
        self.assertEqual(
            run,
            audit.summarize_run(raw, **dict(args, output_mode="natural", output_tokens=8)),
        )
        event["emitted"].append(22)
        with self.assertRaises(ValueError):
            audit.summarize_run(raw, **args)
        case, trace = self.small(accepted=None)
        raw = trace["packets"][0]["runs"][0]
        event = raw["treatment"]["requests"][0]["rounds"][0]
        event["emitted"].pop()
        with self.assertRaisesRegex(ValueError, "bonus"):
            audit.summarize_run(raw, **self.run_args(case, trace))

    def test_fallback_charged_once_and_rounding_is_conservative(self):
        case, trace = self.small(accepted=0, length=4)
        raw = trace["packets"][0]["runs"][0]
        events = raw["treatment"]["requests"][0]["rounds"]
        event = events[1]
        event.update(
            draft=[],
            rollback=0,
            verified=event["verified"][:1],
            draft_end_ns=events[0]["end_ns"],
        )
        run = audit.summarize_run(raw, **self.run_args(case, trace))
        self.assertEqual(run["draft_round_ns"], 14)
        self.assertEqual(run["verify_round_ns"], 117)
        self.assertEqual(run["native_step_ns"], 100)
        case["speculation"]["history"][0]["payload"]["runs"][0] = run
        self.rebind(case, trace)
        result = audit.verify(case, trace)
        self.assertEqual(result["fallback_rounds"], 1)
        self.assertEqual(result["accepted"], 0)

    def test_distinct_arms_requests_references_and_timings(self):
        case, trace = self.small(width=2)
        for field in (
            "runtime",
            "role",
            "prompt",
            "token",
            "order",
            "first",
            "finish",
            "sample",
            "clock",
            "overlap",
            "draft",
            "bool",
            "missing",
            "extra",
        ):
            bad = deepcopy(trace)
            raw = bad["packets"][0]["runs"][0]
            ctrl, test = raw["native"], raw["treatment"]
            n, t = ctrl["requests"][0], test["requests"][0]
            if field == "runtime":
                test["runtime_sha256"] = digest("foreign")
            elif field == "role":
                ctrl["settings"]["mtp"] = 3
            elif field == "prompt":
                n["prompt_sha256"] = digest("foreign")
            elif field == "token":
                n["steps"][0]["token"] += 1
            elif field == "order":
                test["requests"].reverse()
            elif field == "first":
                t["first_token"] += 1
            elif field == "finish":
                t["finish"] = "length"
            elif field == "sample":
                test["sample_sha256"] = ctrl["sample_sha256"]
            elif field == "clock":
                n["steps"][0]["end_ns"] = n["first_ns"]
            elif field == "overlap":
                t["first_ns"] = n["first_ns"]
            elif field == "draft":
                t["rounds"][0]["draft_end_ns"] = t["first_ns"]
            elif field == "bool":
                t["first_ns"] = True
            elif field == "missing":
                t["rounds"].pop()
            else:
                t["rounds"].append(deepcopy(t["rounds"][-1]))
            self.rebind(case, bad)
            with self.subTest(field=field), self.assertRaises(ValueError):
                audit.verify(case, bad)

    def test_cross_workload_reuse_and_pair_order(self):
        case, trace = self.small(loads=2)
        runs = [p["runs"] for p in trace["packets"]]
        runs[1][1]["treatment"]["sample_sha256"] = runs[0][2]["native"]["sample_sha256"]
        self.rebind(case, trace, 1)
        with self.assertRaisesRegex(ValueError, "reused"):
            audit.verify(case, trace)
        case, trace = self.small()
        runs = trace["packets"][0]["runs"]
        runs[0], runs[1] = runs[1], runs[0]
        self.rebind(case, trace)
        with self.assertRaisesRegex(ValueError, "order"):
            audit.verify(case, trace)

    def test_recomputed_statistics_and_private_packet_commitment(self):
        case, trace = self.small()
        for field in ("proposed", "native_step_ns", "draft_round_ns", "verify_round_ns"):
            changed = deepcopy(case)
            item = changed["speculation"]["history"][0]
            run = item["payload"]["runs"][0]
            if field == "proposed":
                run["histogram"][0]["proposed"] -= 1
            else:
                run[field] += 1
            fixture._seal(item)
            spec.validate(changed)
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "statistics"):
                audit.verify(changed, trace)
        for altered in (dict(trace, packets=[]), dict(trace, packets=trace["packets"] * 2)):
            with self.assertRaisesRegex(ValueError, "packets"):
                audit.verify(case, altered)
        item = case["speculation"]["history"][0]
        item["payload"]["evidence_sha256"] = digest("wrong archive")
        fixture._seal(item)
        with self.assertRaisesRegex(ValueError, "unbound"):
            audit.verify(case, trace)


if __name__ == "__main__":
    unittest.main()
