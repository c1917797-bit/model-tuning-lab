"""Synthetic, arm-relative clocks only. No worker, network, or performance claims."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_arrival_capture as capture
    import switch_arrival_steps as steps
    from switch_trial import digest


def example(chunked=True, mtp=0):
    # Arrival tie at 10ms, a delayed second request on class 0, and an idle DP.
    loads = [dict(batch=1, input_tokens=n, output_tokens=3) for n in (6, 4)]
    mix, requests, refs = [], [], []
    for i, times in enumerate(([10, 20], [10])):
        mix.append(
            dict(
                workload_sha256=digest(loads[i]),
                concurrency=len(times),
                cache_hit_rate=0 if i else 0.5,
                arrivals_ms=times,
            )
        )
        refs.append(
            [
                dict(id=j, prompt_sha256=digest([i, j]), answer_sha256=digest(j))
                for j in range(len(times))
            ]
        )
        requests.append(
            [
                dict(
                    refs[i][j],
                    input_tokens=loads[i]["input_tokens"],
                    cached_tokens=0 if i else 3,
                    tokens=3,
                    finish="stop",
                    arrival_ms=t,
                    dispatch_ms=t + 0.125,
                    first_ms=3 if i else 1,
                    last_ms=5,
                    end_ms=5.1,
                )
                for j, t in enumerate(times)
            ]
        )
    case = dict(workloads=loads, traffic=mix, chunked_prefill=chunked)
    cfg = dict(
        dp=3,
        tp=2,
        pp=1 if mtp else 2,
        batch=2,
        concurrency=3,
        max_num_seqs=2,
        max_num_batched_tokens=6,
        max_model_len=11,
        prefill_chunk=3,
        prefix_cache=1,
        mtp=mtp,
    )
    activation = dict(cfg, chunked_prefill=chunked)
    capture.measure(case, activation, requests, refs, warmup=False, tolerance=0)
    work = [
        [
            [[0, 3, 0, 1]],
            [[0, 0, 0, 1], [1, 2, 0, 0]],
            [[0, 0, 0, 1], [1, 2, 0, 1]],
            [[1, 0, 0, 1]],
            [[1, 0, 0, 1]],
        ],
        [[[2, 3, 0, 1]], [[2, 0, 0, 1]], [[2, 0, 0, 1]]],
        [],
    ]
    if not chunked:
        work[0][1][1] = [1, 4, 0, 1]
        work[0][2].pop()
    if mtp:
        work[1][1:] = [[[2, 0, 2, 2]]]
    ranks = []
    for dp, schedule in enumerate(work):
        used = {slot[0] for row in schedule for slot in row}
        for stage in range(cfg["pp"]):
            for lane in range(cfg["tp"]):
                origin = (20 if dp else 10) * 10**6 + 200000 + 400000 * stage + 50000 * lane
                ranks.append(
                    dict(
                        rank=len(ranks),
                        replica=dp,
                        stage=stage,
                        lane=lane,
                        inputs_sha256=steps.inputs(requests, used),
                        steps=[
                            dict(
                                start_ns=origin + i * 10**6,
                                end_ns=origin + i * 10**6 + 100000,
                                slots=deepcopy(slots),
                            )
                            for i, slots in enumerate(schedule)
                        ],
                    )
                )
    batch = dict(
        sample_id=digest("arm"),
        runtime_sha256=digest("runtime"),
        activation=activation,
        requests=requests,
        rank_proofs={str(i): digest(["rank", i]) for i in range(len(ranks))},
        arrival_steps=dict(schema=steps.SCHEMA, ranks=ranks),
    )
    batch["arrival_steps"]["trace_sha256"] = steps.seal(batch)
    return case, cfg, batch


class ArrivalSteps(unittest.TestCase):
    def test_dynamic_mixed_chunks_partial_cache_and_pipeline_bubbles(self):
        case, cfg, batch = example()
        original = deepcopy(batch)
        rows = steps.verify(case, cfg, batch)
        self.assertEqual([r["replica"] for r in rows], [0, 0, 1])
        self.assertEqual(rows[0]["prefill"], [(10200000, 10350000), (10600000, 10750000)])
        self.assertEqual(rows[0]["decode"], rows[1]["prefill"])
        self.assertEqual(rows[1]["decode"][-1], (14600000, 14750000))
        self.assertEqual(rows[2]["prefill"][0], (20200000, 20350000))
        self.assertEqual(batch, original)
        self.assertEqual(steps.verify(case, batch["activation"], batch), rows)

    def test_no_chunk_and_mtp_partial_acceptance(self):
        for chunked in (True, False):
            case, cfg, batch = example(chunked, mtp=2)
            rows = steps.verify(case, cfg, batch)
            self.assertEqual(len(rows[1]["prefill"]), 2 if chunked else 1)
            self.assertEqual(rows[2]["decode"], [(21200000, 21350000)])
            for rank in batch["arrival_steps"]["ranks"]:
                if rank["replica"] == 1:
                    rank["steps"][1]["slots"][0][2] = 3
            self.reject(case, cfg, batch, "speculative")

    def reject(self, case, cfg, batch, message):
        batch["arrival_steps"]["trace_sha256"] = steps.seal(batch)
        with self.assertRaisesRegex(ValueError, message):
            steps.verify(case, cfg, batch)

    def test_receipt_identity_and_rank_coverage(self):
        for key in (
            "sample_id",
            "runtime_sha256",
            "activation",
            "requests",
            "rank_proofs",
            "ranks",
        ):
            case, cfg, batch = example()
            where = batch["arrival_steps"] if key == "ranks" else batch
            where[key] = (
                type(where[key])()
                if key not in ("sample_id", "runtime_sha256")
                else digest("other")
            )
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "stale"):
                steps.verify(case, cfg, batch)
        for mutator, msg in (
            (lambda r: r.pop(), "incomplete"),
            (lambda r: r[1].update(lane=0), "unordered"),
            (lambda r: r[0]["steps"].pop(), "disagreement"),
            (lambda r: r[-1].update(inputs_sha256=digest(1)), "inputs"),
            (lambda r: r[1]["steps"][1].update(start_ns=11300000), "disjoint TP"),
            (lambda r: r[3]["steps"][2]["slots"].pop(), "disagreement"),
        ):
            case, cfg, batch = example()
            mutator(batch["arrival_steps"]["ranks"])
            self.reject(case, cfg, batch, msg)
        case, cfg, batch = example()
        batch["rank_proofs"]["2"] = batch["rank_proofs"]["0"]
        self.reject(case, cfg, batch, "rank proof")

    def test_derivation_defaults_and_paused_residency(self):
        case, cfg, batch = example()
        del case["chunked_prefill"]
        del batch["activation"]["chunked_prefill"]
        batch["arrival_steps"]["trace_sha256"] = steps.seal(batch)
        steps.verify(case, cfg, batch)
        for rank in batch["arrival_steps"]["ranks"][8:]:
            rank.update(steps=batch["arrival_steps"]["ranks"][rank["rank"] - 4]["steps"])
        self.reject(case, cfg, batch, "repeated DP")
        # Two requests, never in the same step. The first is paused during
        # the second's prefill, so their resident sequence lifetimes overlap.
        case, cfg, batch = example(chunked=False)
        for rank in batch["arrival_steps"]["ranks"][:4]:
            work = rank["steps"]
            work[1]["slots"].pop(0)
            extra = dict(work[2], slots=[[0, 0, 0, 1]])
            for k in ("start_ns", "end_ns"):
                extra[k] += 10**6
                for step in work[3:]:
                    step[k] += 10**6
            work.insert(3, extra)
        batch["requests"][1][0].update(last_ms=6, end_ms=6.1)
        cfg["batch"] = batch["activation"]["batch"] = 1
        batch["arrival_steps"]["trace_sha256"] = steps.seal(batch)
        steps.verify(case, cfg, batch)
        cfg["max_num_seqs"] = batch["activation"]["max_num_seqs"] = 1
        self.reject(case, cfg, batch, "resident")

    def test_clock_causality_and_rounding(self):
        case, cfg, batch = example()
        row = batch["requests"][0][0]
        row.update(dispatch_ms=10.2000000001, first_ms=0.74999999999, last_ms=2.75)
        batch["requests"][1][0]["dispatch_ms"] = 10.25
        batch["arrival_steps"]["trace_sha256"] = steps.seal(batch)
        steps.verify(case, cfg, batch)
        for key, value in (
            ("dispatch_ms", 10.200001),
            ("first_ms", 0.749999),
            ("last_ms", 2.749999),
        ):
            changed = deepcopy(batch)
            changed["requests"][0][0][key] = value
            self.reject(case, cfg, changed, "clock|visibility")
        for stage, index, offset, message in (
            (1, 2, -500000, "pipeline causal"),
            (0, 1, -500000, "decode dependency"),
        ):
            case, cfg, batch = example()
            for rank in batch["arrival_steps"]["ranks"][:4]:
                if rank["stage"] == stage:
                    slot = rank["steps"][index]
                    slot["start_ns"] += offset
                    slot["end_ns"] += offset
            self.reject(case, cfg, batch, message)

    def test_missing_requests_and_unaccounted_work(self):
        for mutation, msg in (
            (lambda work: work[1]["slots"][1].__setitem__(1, 4), "prefill chunk"),
            (lambda work: work[0]["slots"][0].__setitem__(3, 0), "first token"),
            (lambda work: work[1]["slots"].append([1, 2, 0, 0]), "duplicate slot"),
            (lambda work: work.pop(), "missing input or decode"),
        ):
            case, cfg, batch = example()
            for rank in batch["arrival_steps"]["ranks"][:4]:
                mutation(rank["steps"])
            self.reject(case, cfg, batch, msg)
        case, cfg, batch = example()
        for rank in batch["arrival_steps"]["ranks"][4:8]:
            rank.update(steps=[], inputs_sha256=digest([]))
        self.reject(case, cfg, batch, "missing DP")
        case, cfg, batch = example()
        cfg["max_num_batched_tokens"] = batch["activation"]["max_num_batched_tokens"] = 2
        self.reject(case, cfg, batch, "token budget")
        case, cfg, batch = example()
        batch["requests"][0][0]["cached_tokens"] = 6
        for rank in batch["arrival_steps"]["ranks"][:4]:
            rank["inputs_sha256"] = steps.inputs(batch["requests"], [0, 1])
        self.reject(case, cfg, batch, "full cache")


if __name__ == "__main__":
    unittest.main()
