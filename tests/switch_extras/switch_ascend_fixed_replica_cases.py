"""Fixed replicas must preserve physical identity through collection and replay."""

from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import switch_ascend_replica_probe_cases as joined
import switch_rewrite_engine_cases as adapters
import switch_rank_runtime_cases as memory

with patch.object(sys, "path", [joined.engines.SCRIPTS, *sys.path]):
    import switch_large_cycle as cycle
    import switch_ascend_settlement as billing
    import switch_ascend_lease as lease

digest = cycle.digest
host = joined.host


class FixedReplicas(unittest.TestCase):
    def setUp(self):
        setup = patch.object(sys, "path", [joined.engines.SCRIPTS, *sys.path])
        setup.start()
        self.addCleanup(setup.stop)
        self.fx = adapters.EngineAdapter()
        self.fx.setUp()
        self.addCleanup(self.fx.doCleanups)
        self.plan = self.fx.plan
        self.profiles = self.plan["preflight"]["profiles"]
        self.profiles["old"]["coordinated_dp"] = True

    def test_no_single_frontend_fallback_if_coordinator_expected(self):
        with self.assertRaisesRegex(ValueError, "replica"):
            self.fx.exercise(names=("old_best",))
        self.assertNotIn("generate", self.fx.handles[0].log)
        self.assertIn("release", self.fx.handles[0].log)

    def test_unrelated_replica_activations_cannot_replay_as_an_ordinary_arm(self):
        arm = self.fx.exercise(names=("new_native",))
        event = self.fx.logs[0]
        self.profiles["new"]["coordinated_dp"] = True
        receipt = dict(batches=[dict(batch=5, rounds=[[arm]])])
        event["replica_binding"] = {}
        with self.assertRaisesRegex(ValueError, "replica"):
            cycle._activations(self.plan, receipt, [event], event["task_sha256"], set())

    def _prepare(self, replicas):
        self.replicas = replicas
        self.profiles["old"]["coordinated_dp"] = "old_best" in replicas
        if "new_optimized" in replicas:
            self.profiles["new"].update(target_replicas=True, model=dict(architecture="qwen3_5"))
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        hardware = digest("test hardware")
        for name, arm in self.plan["arms"].items():
            arm.update(devices=4, hardware_sha256=hardware)
            cfg = self.profiles["configs"][name]
            if name in replicas:
                cfg.update(
                    joined.fx.CFG,
                    dp=2,
                    batch=16,
                    max_num_seqs=16,
                    max_num_batched_tokens=512,
                    kv_cache_gib=1,
                    graph=0,
                )
            else:
                cfg["tp"] = 4
            self.plan["preflight"]["settings_sha256"][name] = adapters.engine.settings(cfg, True)
        self.profiles["old"]["model"] = dict(architecture="qwen3_5")
        self.texts = {digest(i): "independent 05-%02d" % i for i in range(5)}
        self.plan["prompts"] = {k: sha256(v.encode()).hexdigest() for k, v in self.texts.items()}
        for token in self.plan["preflight"]["tokens"].values():
            token["requests"] = {
                k: dict(input_tokens=len(v), input_ids_sha256=digest(list(v.encode())))
                for k, v in self.texts.items()
            }
        review = dict(old=self.profiles["old"], old_best=dict(evidence_sha256=digest("old best")))
        job = dict(
            source="cpu-a",
            target="cpu-b",
            case={},
            catalog={},
            review=review,
            review_sha256=digest(review),
            tuning=dict(receipts=[{}]),
        )
        grant = dict(
            schema="switch-ascend-grant/v1",
            scope="ascend",
            resources=joined.RESOURCES,
            expires_unix_ns=time.time_ns() + 120 * 10**9,
            limit_ns=480 * 10**9,
            hardware_sha256=hardware,
            allocation_sha256=digest("CPU test allocation"),
            review_sha256=digest(review),
        )
        self.meter = billing.Settlement(
            self.root, grant=grant, grant_sha256=digest(grant), approve=digest
        )
        manifest = dict(
            allocation_sha256=grant["allocation_sha256"],
            plan_sha256=digest(self.plan),
            decision_sha256=digest({}),
            hardware_sha256=hardware,
            limit_ns=grant["limit_ns"],
            leases=[dict(purpose="screen")],
            ledger_sha256=None,
        )
        initial = dict(
            task_manifest=manifest, task_sha256=digest(manifest), screen_ledger={"fixture": True}
        )
        self.meter.state["initial"] = deepcopy(initial)
        self.meter._save()
        self.controller = NS(
            plan=self.plan,
            start=self._launch,
            replica_evidence={},
            audit=self.meter.observe,
            count=4,
            timeout=30,
            patch=None,
            pins=dict(
                worker=joined.fx.rank._file(joined.Worker),
                runner=joined.fx.rank._file(joined.fx.Runner),
            ),
        )
        return dict(
            job=job,
            initial=initial,
            factory=joined.runtime.make_factory(self._open),
            authorize=self.meter.authorize,
            audit=self.meter.observe,
            settle=self.meter.settle,
        )

    def _launch(self, name, settings, chunk):
        self.assertIn(name, self.replicas)
        root = self.root / str(len(self.controller.replica_evidence))
        root.mkdir()
        pin = sha256(Path(joined.engines.__file__).read_bytes()).hexdigest()
        image = dict(
            test=True,
            versions=dict(python=sys.version.split()[0], vllm_ascend="0.30.0"),
            sources=dict(engine=pin, args=pin),
        )
        return host._launch(
            self.meter,
            root=root,
            options=host.launch.engine_args(root, settings, chunk, 4),
            image=image,
            physical=joined.PHYSICAL,
            visible=joined.VISIBLE,
            stops=[2],
            timeout=30,
            coordinated_dp=True,
        )

    def _open(self, name, sid):
        if name in self.replicas:
            owner = host.FixedSession(self.controller, name, sid)
        else:
            owner = memory.Session(name, sid, None, 0)
            owner.members = [memory.Worker(owner, i) for i in range(4)]
            owner.arm = self.plan["arms"][name]
            owner.cfg["tp"] = 4
        return self.meter.session(owner, name, sid)

    def _account(self, plan, *_, receipts=(), **kw):
        n = len(receipts)
        if "_admission" in kw:
            kw["_admission"]["not_before_ns"] = 0
        return dict(
            eligible_for_review=n < 4,
            completed_sections=n,
            task=dict(n=n),
            separation=dict(unbound_benchmark_releases=0),
            reasons=[],
            next_section=list(cycle.budget.STEPS[n]) if n < 4 else None,
            plan_sha256=digest(plan),
            decision_sha256=digest({}),
        )

    def _groups(self, plan, activate, **inputs):
        names = ["old_best" if inputs.get("prior") else "new_native", "new_optimized"]
        rows = [
            adapters.capture._arm(
                plan, name, [list(self.texts)], self.texts, activate, set(), 30 * 10**9
            )
            for name in names
        ]
        return dict(section=inputs["section"], batches=[dict(batch=5, rounds=[rows])])

    def _exercise(self, *replicas):
        # Local process doubles only. The workload and funding are reduced.
        # Preserve the real grant guard, section journal, session wrapper,
        # collector, worker RPCs, activation hash chain and lease settlement.
        with (
            patch.object(lease, "_clock", return_value=joined.fx.CLOCK),
            patch.object(
                sys, "path", [joined.engines.SCRIPTS, str(Path(__file__).parent), *sys.path]
            ),
            patch.object(host.launch, "sys", NS(platform="linux")),
            patch.object(host.launch, "_child", joined._child),
            patch.object(time, "perf_counter_ns", joined.fx._process_clock),
            patch.object(billing, "_now", joined.fx._process_clock),
            patch.object(host.probe, "clock_domain", return_value=joined.fx.CLOCK),
            patch.dict(
                os.environ,
                ASCEND_VISIBLE_DEVICES=joined.PHYSICAL,
                ASCEND_RT_VISIBLE_DEVICES=joined.VISIBLE,
                VLLM_DP_SIZE="1",
                VLLM_DP_RANK="0",
                VLLM_DP_RANK_LOCAL="0",
            ),
            patch.object(
                cycle.dispatch,
                "replay",
                return_value=dict(plan=self.plan, price={}, limit_ns=12345, decision={}),
            ),
            patch.object(cycle.budget, "account", side_effect=self._account),
            patch.object(cycle.budget.workload, "collect", side_effect=self._groups),
            patch.object(
                cycle.evidence.metrics,
                "assess",
                return_value=dict(passed=False, status="needs_old_best", veto=False),
            ),
        ):
            kw = self._prepare(replicas)
            folder = self.root / "cycle"
            prefix = cycle.run(folder, **kw, max_sections=3)
            self.assertEqual(prefix["completed_sections"], 3, prefix["status"])
            if "new_optimized" in replicas:
                self.assertEqual(len(prefix["evidence"].get("replica_activations", [])), 2)
                cycle.evidence.verify_replicas(self.plan, prefix["evidence"])
            else:
                self.assertNotIn("replica_activations", prefix["evidence"])
            result = cycle.run(
                folder, **kw, expected_sha256=prefix["progress_sha256"], max_sections=1
            )
            self.assertEqual(result["completed_sections"], 4, result["status"])
            replay = cycle.run(
                folder, **kw, expected_sha256=result["progress_sha256"], max_sections=0
            )
            self.assertEqual(replay, result)
            self.assertEqual(self.meter.assert_released()["settlements"], 4)
        doc = json.loads(json.dumps(result["evidence"]))
        self.assertEqual(len(doc["replica_activations"]), 4 if "new_optimized" in replicas else 2)
        cycle.evidence.verify_replicas(self.plan, doc)
        for section in doc["replica_activations"]:
            for event in section:
                self.assertEqual("replica_binding" in event, event["name"] in replicas)
        return doc

    def test_target_dp_with_single_frontend_incumbent(self):
        doc = self._exercise("new_optimized")
        self.profiles["new"].pop("target_replicas")
        with self.assertRaisesRegex(ValueError, "replica"):
            cycle.evidence.verify_replicas(self.plan, doc)

    def test_target_dp_permitted_but_single_frontend_selected(self):
        self.profiles["old"]["coordinated_dp"] = False
        self.profiles["new"]["target_replicas"] = True
        self.fx.exercise(names=("new_native", "new_optimized"))
        self.assertFalse(any("replica_binding" in e for e in self.fx.logs))

    def test_both_replica_arms_charge_one_lease_per_section(self):
        doc = self._exercise("new_optimized", "old_best")
        first = doc["replica_activations"][0]
        initial = self.meter.state["initial"]["task_manifest"]
        event = first[1]
        with self.assertRaisesRegex(ValueError, "replica approval"):
            host.replica_probe.verify_fixed(
                event["replica_binding"], event["start"], initial, "old_best"
            )
        # Check assignment separately, before the receipt digest would reject this edit.
        bad = deepcopy(doc["receipts"][0])
        row = bad["batches"][0]["rounds"][0][1]
        row["groups"][0]["execution"]["ranks"][0]["steps"][0]["slots"][0][0] = 1
        with self.assertRaisesRegex(ValueError, "external replica assignment"):
            cycle._activations(self.plan, bad, first, digest(initial), set(), manifest=initial)
        for field in ("missing", "foreign", "release", "grant", "section", "owner"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                altered = deepcopy(doc)
                sections = altered["replica_activations"]
                proof = sections[0][1]["replica_binding"]
                if field == "missing":
                    sections[2][1].pop("replica_binding")
                elif field == "foreign":
                    sections[2][1]["replica_binding"] = sections[2][0]["replica_binding"]
                elif field == "owner":
                    sections[2][1]["replica_binding"]["owner"]["nonce"] = "different owner"
                elif field == "release":
                    sections[0][1]["end"]["ranks"][0]["release_sha256"] = digest("different")
                elif field == "grant":
                    proof["grant"]["resources"].reverse()
                else:
                    proof["request"]["section"][0] = "comparison"
                    proof["owner"]["request_sha256"] = digest(proof["request"])
                cycle.evidence.verify_replicas(self.plan, altered)

    def test_two_coordinated_sections_require_the_original_lease_on_resume_and_export(self):
        doc = self._exercise("old_best")
        for field in (
            "missing",
            "grant",
            "worker",
            "sample",
            "exit",
            "wrong_rank",
            "receipt",
            "duplicate",
            "owner",
            "foreign",
        ):
            with self.subTest(field=field), self.assertRaises((ValueError, KeyError)):
                altered = deepcopy(doc)
                sections = altered["replica_activations"]
                event = sections[0][0]
                proof = event["replica_binding"]
                if field == "missing":
                    altered.pop("replica_activations")
                elif field == "grant":
                    proof["grant"]["resources"].reverse()
                elif field == "worker":
                    proof["record"]["probes"][1]["metadata"][0]["base"]["pid"] += 1
                elif field == "sample":
                    proof["record"]["sample_sha256"] = digest("another")
                elif field == "exit":
                    event["end"]["ranks"][-1]["release_sha256"] = digest("other release")
                elif field == "wrong_rank":
                    altered["receipts"][2]["batches"][0]["rounds"][0][0]["groups"][0]["execution"][
                        "ranks"
                    ][0]["lane"] = 1
                elif field == "receipt":
                    altered["receipts"][2]["section"] = "coverage"
                elif field == "duplicate":
                    sections[1] = sections[0]
                elif field == "owner":
                    proof["owner"]["nonce"] = "replacement"
                else:
                    sections[0][1]["replica_binding"] = proof
                cycle.evidence.verify_replicas(self.plan, altered)
