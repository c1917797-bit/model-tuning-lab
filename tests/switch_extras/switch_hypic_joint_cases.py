"""Synthetic local activation and time fixtures exercise the real joint planner."""

from contextlib import contextmanager
from copy import deepcopy
import sys
import time
import unittest
from unittest.mock import patch

import switch_joint_cases as fixtures
from switch_joint_cases import digest, evidence, rank, switch_space


class ReplayJoint(unittest.TestCase):
    def setUp(self):
        paths = patch.object(sys, "path", [str(fixtures.ROOT / "scripts"), *sys.path])
        paths.start()
        self.addCleanup(paths.stop)
        self.fx = fixtures.Decisions()
        self.fx.setUp()
        self.addCleanup(self.fx.doCleanups)
        self.case, self.policy = self.fx.case, self.fx.policy
        self.case["hypic_replay"] = dict(
            schema="switch-hypic-replay/v1",
            implementation_sha256=digest("local example"),
            workloads=[
                dict(workload_sha256=digest(w), shared_prefix_tokens=p, seam_sink_tokens=8)
                for w, p in zip(self.case["workloads"], (1024, 128))
            ],
        )
        self.case["space"] = {k: [v] for k, v in self.case["baseline"].items()}
        self.case["space"]["max_num_batched_tokens"] = [2048, 3079, 3080, 4096, 5120, 6144, 7168]
        self.policy.update(adaptive_gp=True, full_lookahead=True)
        self.refresh()

    def refresh(self):
        self.fx.space = switch_space.enumerate_space(self.case)
        self.policy["case_sha256"] = digest(self.case)

    def attach(self, batch, index):
        import switch_hypic as h

        spec = self.case["hypic_replay"]["workloads"][index]
        work = self.case["workloads"][index]
        events = [
            dict(
                id=i,
                step=0,
                restored_tokens=restored,
                physical_tokens=work["input_tokens"] - restored,
            )
            for i in range(work["batch"])
            for restored in [spec["shared_prefix_tokens"] - spec["seam_sink_tokens"]]
        ]
        hits = {}
        for k in batch["rank_proofs"]:
            rec = dict(replica=0, events=deepcopy(events))
            rec["trace_sha256"] = h.rank_pin(batch, k, digest(work), rec)
            hits[k] = rec
        batch["hypic_hits"] = hits

    def observation(self, request):
        rec = self.fx.simulate(request, (1.1, 1.2))
        for index, cell in enumerate(rec["cells"]):
            for j, pair in enumerate(cell["pairs"]):
                for batch in pair:
                    batch["activation"] = evidence.jc.activation_settings(
                        self.case, batch["activation"]
                    )
                    if j:
                        self.attach(batch, index)
                    batch["hypic_observation_sha256"] = evidence.mix.seal(
                        batch, digest(request), cell["workload_sha256"], j
                    )
        return rec

    def test_one_token_changes_the_number_of_scheduler_steps(self):
        self.case["hypic_replay"]["workloads"][0]["shared_prefix_tokens"] = 4000
        # Three requests, each consuming 512 - 128 + 8 = 392 tokens on replay.
        for width, steps in ((1175, 2), (1176, 1)):
            cfg = dict(self.case["baseline"], max_num_batched_tokens=width)
            self.assertTrue(switch_space.estimate(self.case, cfg)["feasible"])
            features = rank.encode(self.case, cfg, self.fx.profile)
            self.assertAlmostEqual(features[-9], (0.4**0.5) * steps / 3)

    def test_budget_and_full_gp_lookahead_exclude_dead_replay_paths(self):
        self.case["price"] = dict(prefill_tps=1000, decode_tps=100, setup_s=1, card_seconds=10000)
        self.refresh()
        self.assertEqual(self.fx.space["hypic_replay"]["pruned"], {"replay_budget": 2})
        obs = []
        for _ in range(2):
            req = self.fx.plan(obs)["decision"]["request"]
            self.assertEqual(req["hypic_replay_sha256"], digest(self.case["hypic_replay"]))
            self.assertGreaterEqual(req["treatment"]["max_num_batched_tokens"], 3080)
            obs.append(self.observation(req))
        decision = self.fx.plan(obs)["decision"]
        self.assertEqual(decision["method"], "two")
        self.assertEqual(decision["lookahead_graph"]["directed_edges"], 6)
        self.assertEqual(decision["lookahead_graph"]["candidates"], 3)
        self.assertTrue(
            all(i["settings"]["max_num_batched_tokens"] >= 3080 for i in decision["ranking"])
        )
        self.case["price"]["card_seconds"] = 1
        self.refresh()
        self.assertEqual(self.fx.plan()["decision"]["action"], "budget_review")

    def test_offline_only_not_an_ordinary_memory_identity(self):
        service = dict(self.policy, scope="service")
        with self.assertRaisesRegex(ValueError, "offline"):
            rank.prepare(self.case, self.fx.space, self.fx.profile, service, root=self.fx.root)

        def target():
            return evidence.memory_target(
                self.case, self.policy, self.fx.profile, self.case["baseline"]
            )

        original = target()
        self.case["hypic_replay"]["implementation_sha256"] = digest("different")
        self.assertNotEqual(original, target())
        self.case.pop("hypic_replay")
        self.assertNotEqual(original, target())

    def test_space_substitution_before_ranking(self):
        self.fx.space["candidates"][0]["max_num_batched_tokens"] = 3079
        with self.assertRaisesRegex(ValueError, "search space"):
            self.fx.plan()

    def test_trace_binds_timed_request_rank_activation_and_reprofile(self):
        import switch_reprofile_incident as incidents

        req = self.fx.plan()["decision"]["request"]
        rec = self.observation(req)
        summary = self.fx.plan([rec])["observations"][0]
        self.assertEqual(
            summary["profile_treatment_sha256"],
            digest(evidence.jc.activation_settings(req, req["treatment"])),
        )
        incident = incidents.build(
            request=req,
            receipt=rec,
            run_id="offline_1",
            phase="decode",
            stage="activation",
            error_type="RuntimeError",
            released=False,
            collector=None,
        )
        incidents.verify(incident, digest(req), rec)
        for edit in (
            lambda b: b.pop("hypic_hits"),
            lambda b: b["hypic_hits"].pop("2"),
            lambda b: b["hypic_hits"]["0"]["events"].pop(),
            lambda b: b["activation"].pop("hypic_replay_sha256"),
            lambda b: b.update(hypic_hits=rec["cells"][0]["pairs"][2][1]["hypic_hits"]),
        ):
            for arm in (0, 1):
                bad = deepcopy(rec)
                edit(bad["cells"][0]["pairs"][1][arm])
                with self.assertRaisesRegex(ValueError, "HYPIC|activation"):
                    self.fx.plan([bad])

    def test_missing_hot_path_stops_collection_after_first_timed_arm(self):
        self.collect(False)
        self.collect(True)

    def collect(self, complete, on_release=None):
        req = self.fx.plan()["decision"]["request"]
        released = []

        @contextmanager
        def activate(arm, cfg, sid):
            proof = dict(
                activation=cfg,
                sample_id=sid,
                runtime_sha256=self.policy["runtime_sha256"],
                rank_proofs={str(i): digest([sid, i]) for i in range(4)},
            )
            try:
                yield proof
            finally:
                index, offset = divmod(len(released), 8)
                if on_release:
                    on_release(proof, index, offset)
                elif complete and offset >= 2:
                    self.attach(proof, index)
                proof["released"] = True
                released.append(arm)

        def stream(i, key, sid, deadline, stop):
            yield dict(token_id=1)
            time.sleep(0.001)
            yield dict(token_id=2)
            yield dict(
                id=key,
                sample_id=sid,
                finish="stop",
                input_tokens=self.case["workloads"][i]["input_tokens"],
                prompt_sha256=self.fx.ref[i][key]["prompt_sha256"],
            )

        def call():
            return evidence.collect(
                self.case,
                self.policy,
                req,
                self.fx.ref,
                activate,
                stream,
                profile=self.fx.profile,
                root=self.fx.root,
            )

        if complete:
            rec = call()
            self.assertEqual(len(released), 16)
            self.assertEqual(len(self.fx.plan([rec])["observations"]), 1)
            return rec
        else:
            with self.assertRaisesRegex(ValueError, "HYPIC"):
                call()
            self.assertEqual(len(released), 3)

    def test_per_replica_step_capacity_and_recomputed_rank_bindings(self):
        import switch_hypic as h

        work = self.case["workloads"][1]
        cfg = dict(
            self.case["baseline"], batch=2, tp=2, dp=2, max_num_seqs=2, max_num_batched_tokens=784
        )
        b = dict(
            sample_id=digest("s"),
            runtime_sha256=self.policy["runtime_sha256"],
            activation=cfg,
            rank_proofs={str(k): digest(k) for k in range(4)},
            requests=[dict(id=i) for i in range(3)],
        )
        self.attach(b, 1)
        hits = b["hypic_hits"]

        def verify():
            for worker, row in hits.items():
                row["trace_sha256"] = h.rank_pin(b, worker, digest(work), row)
            h.verify_hits(self.case, b, cfg, 1, False)

        for k, r in hits.items():
            r["replica"] = int(k) // 2
            if r["replica"]:
                r["events"] = []
        with self.assertRaisesRegex(ValueError, "sequence budget"):
            verify()
        for k in ("0", "1"):
            hits[str(int(k) + 2)]["events"].append(hits[k]["events"].pop())
        verify()
        cfg["max_num_batched_tokens"] = 783
        with self.assertRaisesRegex(ValueError, "token budget"):
            verify()
        hits["0"]["events"][1]["step"] = 1
        with self.assertRaisesRegex(ValueError, "disagreement"):
            verify()
        hits["1"]["events"][1]["step"] = 1
        verify()
        for k in ("2", "3"):
            hits[k]["events"][0]["id"] = "held-out"
        b["requests"][2]["id"] = "held-out"
        verify()
        for k in ("2", "3"):
            hits[k]["events"][0]["restored_tokens"] = 0
        with self.assertRaisesRegex(ValueError, "missing or inconsistent"):
            verify()
