"""Replay a synthetic arrival clock through the real offline joint collector and planner."""

from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import switch_joint_cases as base

SCRIPTS = str(Path(__file__).resolve().parents[2] / "scripts")
with patch.object(sys, "path", [SCRIPTS, *sys.path]):
    import switch_arrival_steps as steps
    import switch_joint_evidence as evidence
    import switch_space
    from switch_trial import digest


class ArrivalPipeline(unittest.TestCase):
    def setUp(self):
        # The planner loads its follow-up diagnosis only after the first receipt.
        path = patch.object(sys, "path", [SCRIPTS, *sys.path])
        path.start()
        self.addCleanup(path.stop)
        f = self.f = base.Decisions()
        f.setUp()
        self.addCleanup(f.doCleanups)
        f.case.update(arrival_steps=steps.SCHEMA, chunked_prefill=True)
        f.case["traffic"] = [
            dict(
                workload_sha256=digest(w),
                concurrency=len(times),
                arrivals_ms=times,
                cache_hit_rate=0.5,
            )
            for w, times in zip(f.case["workloads"], ([0, 24], [0, 8, 16]))
        ]
        f.ref[0].append(dict(id=1, prompt_sha256=digest([0, 1]), answer_sha256=digest([1, 2])))
        # Keep the physical layout and chunk size fixed while the real solver
        # chooses among graph, GDN and their combination.
        f.case["baseline"]["prefix_cache"] = 1
        f.case["space"] = {k: [v] for k, v in f.case["baseline"].items()}
        f.case["space"].update(graph=[0, 1], gdn=[0, 1])
        f.space = switch_space.enumerate_space(f.case)
        f.policy.update(references=list(map(digest, f.ref)), case_sha256=digest(f.case))
        self.assertEqual(f.policy["scope"], "offline")
        self.request = f.plan()["decision"]["request"]
        self.proofs = []
        self.fault = None

    @contextmanager
    def activate(self, arm, cfg, sid):
        proof = dict(
            activation=cfg,
            sample_id=sid,
            runtime_sha256=self.f.policy["runtime_sha256"],
            rank_proofs={str(k): digest([sid, k]) for k in range(4)},
        )
        self.proofs.append(proof)
        try:
            yield proof
        finally:
            proof["released"] = True
            if self.fault:
                self.fault(len(self.proofs), proof)

    def capture(self, case, cfg, sid, refs, stream, timeout_s):
        proof = self.proofs[-1]
        self.assertEqual(proof["sample_id"], sid)
        self.assertNotIn("released", proof)
        # Warmups deliberately have a slower first token. They still require
        # the same trace contract and must not enter any scored round.
        shift = 0.5 if len(self.proofs) <= 2 else 0
        requests = []
        for i, (work, traffic, group) in enumerate(zip(case["workloads"], case["traffic"], refs)):
            requests.append(
                [
                    dict(
                        ref,
                        arrival_ms=t,
                        dispatch_ms=t + 0.125,
                        input_tokens=work["input_tokens"],
                        cached_tokens=work["input_tokens"] // 2,
                        first_ms=2 - i + shift,
                        last_ms=3 - i + shift,
                        end_ms=3.5 - i + shift,
                        tokens=2,
                        finish="stop",
                    )
                    for t, ref in zip(traffic["arrivals_ms"], group)
                ]
            )
        # Global order is long, short, short, short, long. The second step
        # mixes chunk two of slot 0 with decode of the first short arrival.
        schedule = [
            (0, [[0, 1024, 0, 0], [1, 256, 0, 1]]),
            (1, [[0, 1024, 0, 1], [1, 0, 0, 1]]),
            (2, [[0, 0, 0, 1]]),
            (8, [[2, 256, 0, 1]]),
            (9, [[2, 0, 0, 1]]),
            (16, [[3, 256, 0, 1]]),
            (17, [[3, 0, 0, 1]]),
            (24, [[4, 1024, 0, 0]]),
            (25, [[4, 1024, 0, 1]]),
            (26, [[4, 0, 0, 1]]),
        ]
        ranks = []
        for lane in range(cfg["tp"]):
            events = []
            for ms, slots in schedule:
                start = round((ms + shift + 0.25) * 1e6) + lane * 100
                events.append(dict(start_ns=start, end_ns=start + 200000, slots=deepcopy(slots)))
            ranks.append(
                dict(
                    rank=lane,
                    replica=0,
                    stage=0,
                    lane=lane,
                    inputs_sha256=steps.inputs(requests, range(5)),
                    steps=events,
                )
            )
        proof["arrival_steps"] = dict(schema=steps.SCHEMA, ranks=ranks)
        return requests

    def collect(self):
        f = self.f
        with patch.object(evidence.arrival, "capture", self.capture):
            return evidence.collect(
                f.case,
                f.policy,
                self.request,
                f.ref,
                self.activate,
                None,
                profile=f.profile,
                root=f.root,
            )

    def test_collection_seals_every_arm_and_replays_only_scored_rounds(self):
        f = self.f
        receipt = self.collect()
        pairs = receipt["cells"][0]["pairs"]
        self.assertEqual(len(pairs), f.policy["repeats"] + 1)
        batches = [b for pair in pairs for b in pair]
        self.assertEqual(len(self.proofs), len(batches))
        seals = set()
        for proof, batch in zip(self.proofs, batches):
            self.assertTrue(proof["released"])
            self.assertNotIn("trace_sha256", proof["arrival_steps"])
            seal = batch["arrival_steps"]["trace_sha256"]
            self.assertEqual(seal, steps.seal(batch))
            seals.add(seal)
        self.assertEqual(len(seals), len(batches))
        self.assertEqual(pairs[0][0]["requests"][0][0]["first_ms"], 2.5)
        # Release-side objects no longer own the evidence.
        self.proofs[0]["arrival_steps"]["ranks"].clear()
        row = evidence.verify(f.case, f.policy, self.request, receipt, set())
        self.assertEqual(row["hard_failures"], [])
        self.assertTrue(row["arrival_tail"]["traced"])
        for i, cell in enumerate(row["cells"]):
            for scored in cell["trace"].values():
                self.assertEqual([r["ttft_ms"] for r in scored], [2 - i] * f.policy["repeats"])
        result = f.plan([receipt])
        self.assertEqual(result["requests"], [self.request])
        self.assertEqual(result["observations"][0]["arrival_tail"], row["arrival_tail"])
        self.assertFalse(result["deployment_permitted"])
        self.assertEqual(result["decision"]["action"], "screen")
        self.assertNotEqual(result["decision"]["request"]["candidate"], self.request["candidate"])

    def test_warmup_and_scored_traces_cannot_be_substituted_or_shortened(self):
        receipt = self.collect()
        for index in (0, 1):
            for mode in ("dropped", "modified", "resealed"):
                altered = deepcopy(receipt)
                batch = altered["cells"][0]["pairs"][index][0]
                if mode == "dropped":
                    del batch["arrival_steps"]
                elif mode == "modified":
                    batch["arrival_steps"]["ranks"][0]["steps"][0]["start_ns"] += 1
                else:
                    for rank in batch["arrival_steps"]["ranks"]:
                        rank["steps"].pop()
                    batch["arrival_steps"]["trace_sha256"] = steps.seal(batch)
                with self.subTest(index=index, mode=mode), self.assertRaises(ValueError):
                    self.f.plan([altered])

    def test_stop_at_first_missing_or_invalid_proof_including_warmup(self):
        for position, mode, reason in (
            (1, "drop", "missing arrival steps"),
            (2, "stale", "stale arrival trace"),
            (3, "missing", "rank scheduler disagreement"),
        ):

            def damage(i, proof):
                if i == position:
                    if mode == "drop":
                        del proof["arrival_steps"]
                    elif mode == "stale":
                        proof["arrival_steps"]["trace_sha256"] = digest("another run")
                    else:
                        proof["arrival_steps"]["ranks"][2]["steps"].pop()

            self.proofs.clear()
            self.fault = damage
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, reason):
                self.collect()
            self.assertEqual(len(self.proofs), position)
            self.assertTrue(all(b["released"] for b in self.proofs))


if __name__ == "__main__":
    unittest.main()
