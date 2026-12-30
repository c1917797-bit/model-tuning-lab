"""Screen coordinator regression over spawned CPU frontends and rank workers."""

from copy import deepcopy
from hashlib import sha256
import json
import sys
import unittest
from unittest.mock import patch

import switch_ascend_replica_quality_cases as fixture

host, joined, digest = fixture.host, fixture.joined, fixture.digest
with patch.object(sys, "path", [fixture.engines.SCRIPTS, *sys.path]):
    import switch_ascend_replica_screen as screen
    import switch_joint_evidence as evidence
    import switch_joint_contract as contract
    import switch_arrival_capture as arrival
    from switch_traffic import distribution


class Coordinator(unittest.TestCase):
    setUp = fixture.Quality.setUp
    setup_engine = fixture.Quality.setup_engine
    audit = fixture.Quality.audit
    check_clean = fixture.Quality.check_clean

    def start(self, name, settings, chunk):
        self.assertEqual(name, "new_native")
        engine = self.engine = host.Runtime.start(self.controller, name, settings, chunk)
        self.addCleanup(engine.close)
        self.assertIsInstance(engine, screen.ScreenReplicas)
        return engine

    def prepare(self, mixed=False, chunk=None):
        self.setup_engine(name="new_optimized")
        self.meter.active["purpose"] = "screen"
        (self.root / "screen").touch()
        groups = [1, 5, 8, 16]
        self.case = dict(
            target_replicas=True,
            workloads=[dict(batch=b, input_tokens=3, output_tokens=2) for b in groups],
        )
        self.cfg["concurrency"] = 2
        if chunk is not None:
            self.case["chunked_prefill"] = chunk
        if mixed:
            self.case["traffic"] = distribution(self.case)
            self.case["traffic"][0].update(concurrency=2, arrivals_ms=[0, 40])
            groups[0] = 2
        prompts = [[f"{i}{j:02d}" for j in range(b)] for i, b in enumerate(groups)]
        self.refs = [
            [
                dict(
                    id=j,
                    prompt_sha256=sha256(text.encode()).hexdigest(),
                    answer_sha256=digest([1, 2]),
                )
                for j, text in enumerate(group)
            ]
            for group in prompts
        ]
        pins = {
            sha256(text.encode()).hexdigest(): digest(list(text.encode()))
            for group in prompts
            for text in group
        }
        for path in ("config.json", "tokenizer.json", "fixture.safetensors"):
            (self.root / path).touch()
        package = digest("fixture")
        runtime = host.candidate_identity(
            self.image, package, self.cfg, self.case.get("chunked_prefill", True)
        )
        self.case["baseline"] = dict(self.cfg, dp=1, tp=2 * self.cfg["tp"])
        review = dict(
            case_sha256=digest(self.case),
            candidates=[dict(config=self.cfg, runtime_sha256=runtime)],
        )
        self.candidate = digest(self.cfg)
        trial = dict(candidate=self.candidate, control=self.case["baseline"], treatment=self.cfg)
        self.meter.grant.update(review_sha256=digest(review))
        self.meter.pin = digest(self.meter.grant)
        self.meter.request = dict(review_sha256=digest(review), request_sha256=digest(trial))
        self.meter.active.update(
            grant_sha256=self.meter.pin, request_sha256=digest(self.meter.request)
        )
        self.meter.action = "screen_and_reprofile"
        self.controller = host.Runtime.__new__(host.Runtime)
        vars(self.controller).update(
            target_replicas=True,
            inputs=dict(review=review),
            patch_pin=None,
            image=self.image,
            package_sha256=package,
            physical=joined.PHYSICAL,
            visible=joined.VISIBLE,
            roots=dict(target=self.root),
            snapshots=dict(target=host._snapshot(self.root)),
            stops=dict(new_native=[2]),
            start=self.start,
            count=4,
            screen=None,
            case=self.case,
            references=self.refs,
            prompts=prompts,
            screen_inputs=pins,
            screen_inputs_sha256=digest(pins),
            billing=self.meter,
            pins=self.pins,
            audit=self.audit,
            native=digest("native"),
            timeout=20,
        )
        self.controller.bind_trial(trial)

    def activate(self, sid):
        settings = contract.activation_settings(self.case, self.cfg)
        return self.controller._activate(self.candidate, settings, sid)

    def test_separate_lease_and_no_cache_and_capacity_prelaunch(self):
        self.prepare(mixed=True)
        screen.preflight(self.case, self.cfg)
        for invalid in (
            dict(max_model_len=4),
            dict(max_num_seqs=7),
            dict(max_num_batched_tokens=20),
            dict(concurrency=0),
            dict(prefix_cache=1),
            dict(pp=2),
            dict(mtp=1),
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                screen.preflight(self.case, dict(self.cfg, **invalid))
        for invalid in (dict(target_replicas=False), dict(arrival_steps="rank windows")):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                screen.preflight(dict(self.case, **invalid), self.cfg)
        self.case["traffic"][1]["cache_hit_rate"] = 0.2
        with self.assertRaises(ValueError):
            screen.preflight(self.case, self.cfg)
        self.meter.active["purpose"] = "quality"
        with self.assertRaisesRegex(ValueError, "screen lease"):
            screen.ScreenReplicas(self.meter, dict(stops=[2]), 10).launch()

    def batch(self, i, sid):
        return evidence._batch(
            lambda *args: host.Runtime.stream(self.controller, i, *args),
            sid,
            self.refs[i],
            self.case["workloads"][i],
            10,
        )

    def test_repeated_fresh_fixed_batch_tp_and_idle(self):
        self.prepare()
        seen = set()
        for i, width in enumerate((1, 5, 8, 16)):
            with self.subTest(width=width):
                sid = digest(["fixed", i])
                with self.activate(sid) as proof:
                    self.assertNotIn("chunked_prefill", proof["activation"])
                    self.assertEqual(len(proof["rank_proofs"]), 4)
                    self.assertFalse(seen.intersection(proof["rank_proofs"].values()))
                    seen.update(proof["rank_proofs"].values())
                    self.assertEqual(len(self.batch(i, sid)), width)
                self.assertTrue(proof["released"])
                self.check_clean()
                record = next(
                    r for r in self.data.values() if r.get("sample") == sid and "routes" in r
                )
                self.assertEqual(
                    [r["replica"] for r in record["routes"]], [i % 2 for i in range(width)]
                )
                self.assertEqual(proof["screen_cache"]["archive_sha256"], digest(record))
                self.assertEqual([r["cached_tokens"] for r in record["routes"]], [0] * width)
                self.assertEqual([w["physical"] for w in record["workers"]], joined.RESOURCES)
                self.assertEqual([w["rank"] for w in record["workers"]], list(range(4)))
                self.assertEqual(len({w["local"]["pid"] for w in record["workers"]}), 4)

    def test_mixed_arrivals_across_late_steps(self):
        self.prepare(mixed=True, chunk=False)
        sid = digest("arrival")
        with self.activate(sid) as proof:
            self.assertIs(proof["activation"]["chunked_prefill"], False)
            rows = arrival.capture(
                self.case, self.cfg, sid, self.refs, self.controller.screen.stream, 12
            )
        self.assertTrue(proof["released"])
        self.check_clean()
        self.assertEqual(list(map(len, rows)), [2, 5, 8, 16])
        self.assertGreaterEqual(rows[0][1]["dispatch_ms"], 40)
        record = next(r for r in self.data.values() if "routes" in r)
        self.assertEqual(len(record["routes"]), 31)
        self.assertGreater(record["routes"][-1]["step"], 0)
        batch = dict(proof, arm=self.candidate, requests=rows)
        receipt = dict(cells=[dict(pairs=[[batch]], reference=self.refs)])
        self.controller.audit_root = self.root
        self.meter.audit_pins = [digest(proof)]
        for pin, original in self.data.items():
            (self.root / (pin + ".json")).write_text(json.dumps(original))
        with patch.object(self.meter, "settle_screen", create=True) as settle:
            self.controller.settle_screen({}, receipt)
            settle.assert_called_once_with({}, receipt)
            mutated = deepcopy(batch["screen_cache"])
            slots = mutated["slots"]
            slots[0]["replica"] = 1
            batch["screen_cache"] = screen.screening._cache(
                self.candidate, proof, digest(record), record["steps"], slots
            )
            with self.assertRaisesRegex(ValueError, "cache route"):
                self.controller.settle_screen({}, receipt)
            batch["screen_cache"] = proof["screen_cache"]
            with self.assertRaisesRegex(ValueError, "cache observation"):
                rows[1][2]["cached_tokens"] = 1
                self.controller.settle_screen({}, receipt)
            rows[1][2]["cached_tokens"] = 0
            self.meter.audit_pins = [digest("other")]
            with self.assertRaisesRegex(ValueError, "activation receipts"):
                self.controller.settle_screen({}, receipt)
            self.meter.audit_pins = [digest(proof)]
            (self.root / (digest(record) + ".json")).write_text("{}")
            with self.assertRaisesRegex(ValueError, "changed screening archive"):
                self.controller.settle_screen({}, receipt)
            self.assertEqual(settle.call_count, 1)

    def test_incomplete_arrival_cannot_emit_release(self):
        self.prepare(mixed=True)
        sid = digest("partial")
        with self.assertRaisesRegex(ValueError, "incomplete"):
            with self.activate(sid) as proof:
                pass
        self.assertFalse(proof.get("released"))
        self.assertIsNone(self.controller.screen)
        self.check_clean()

    def test_foreign_trial_and_lease_rejected_before_release(self):
        self.prepare()
        sid = digest("foreign")
        with (
            self.assertRaisesRegex(ValueError, "wrong screening arm"),
            self.controller._activate("control", self.cfg, sid),
        ):
            self.fail("unexpected control activation")
        self.assertIsNone(self.engine)
        with self.assertRaisesRegex(ValueError, "different replica screen lease"):
            with self.activate(sid) as proof:
                self.batch(1, sid)
                self.meter.active["nonce"] = "new lease"
        self.assertFalse(proof.get("released"))
        self.assertFalse(any("exits" in row for row in self.data.values()))
        self.check_clean()
