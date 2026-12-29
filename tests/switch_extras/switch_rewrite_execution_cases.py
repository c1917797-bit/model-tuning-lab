"""Paired scheduler evidence, checked independently of aggregate token timing."""

from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import patch

import switch_rewrite_metrics_cases as samples
import switch_rewrite_capture_cases as callbacks

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_rewrite_execution as engine
    import switch_rewrite_capture as capture
    import switch_rewrite_metrics as metrics
    from switch_trial import digest


SAMPLE = digest("sample")
ACTIVATION = digest("deployment")
CONFIG = dict(
    dp=2,
    tp=2,
    pp=2,
    prefill_chunk=4,
    mtp=2,
    batch=16,
    max_num_seqs=16,
    max_num_batched_tokens=10,
    prefix_cache=0,
)


def trace(rows, layouts, *, cfg=CONFIG, sample=SAMPLE, activation=ACTIVATION, index=0, start=100):
    ranks = []
    for dp, work in enumerate(layouts):
        assigned = [s[0] for s in work[0]] if work else []
        fingerprint = digest(
            [[i, rows[i]["request_sha256"], rows[i]["input_ids_sha256"]] for i in assigned]
        )
        for stage in range(cfg["pp"]):
            for lane in range(cfg["tp"]):
                steps = [
                    dict(
                        start_ns=start + 20 * i + stage * 4 + lane,
                        end_ns=start + 20 * i + 5 + stage * 4 + lane,
                        slots=deepcopy(slots),
                    )
                    for i, slots in enumerate(work)
                ]
                ranks.append(
                    dict(
                        rank=len(ranks),
                        replica=dp,
                        stage=stage,
                        lane=lane,
                        steps=steps,
                        inputs_sha256=fingerprint,
                    )
                )
    return dict(
        schema=engine.SCHEMA,
        sample_sha256=sample,
        activation_sha256=activation,
        group_index=index,
        ranks=ranks,
    )


def example():
    # 5 slots in one call. DP0 has variable prefill lengths, mixed work and
    # a speculative step. DP1 retires slot 4 immediately after prefill.
    rows = [
        dict(
            request_sha256=digest(["row", i]),
            input_ids_sha256=digest(list(range(n))),
            input_tokens=n,
            tokens=k,
            first_ns=first,
            visible_ns=[first] + [last] * (k - 1),
            last_ns=last,
            end_ns=last + 4,
        )
        for i, (n, k, first, last) in enumerate(
            [
                (4, 4, 112, 132),
                (8, 2, 132, 152),
                (2, 3, 112, 152),
                (1, 3, 112, 132),
                (2, 1, 112, 112),
            ]
        )
    ]
    a = [
        [[0, 4, 0, 1], [1, 4, 0, 0], [2, 2, 0, 1]],
        [[0, 0, 2, 3], [1, 4, 0, 1], [2, 0, 0, 1]],
        [[1, 0, 0, 1], [2, 0, 0, 1]],
    ]
    b = [[[3, 1, 0, 1], [4, 2, 0, 1]], [[3, 0, 1, 2]]]
    return dict(start_ns=90, requests=rows, execution=trace(rows, [a, b]))


def verify(group, cfg=CONFIG, chunked=True):
    return engine.verify(group, cfg, chunked=chunked, sample=SAMPLE, activation=ACTIVATION, index=0)


class Execution(unittest.TestCase):
    def test_multi_rank_timeline_mixed_chunks_and_early_eos(self):
        group = example()
        before = deepcopy(group)
        self.assertEqual(len(verify(group)), 8)
        self.assertEqual(group, before)
        with self.assertRaisesRegex(ValueError, "input chunk"):
            verify(group, chunked=False)
        with self.assertRaisesRegex(ValueError, "scheduler token"):
            verify(group, dict(CONFIG, max_num_batched_tokens=9))
        # A step above the pure first-prefill budget is possible with a draft.
        with self.assertRaisesRegex(ValueError, "speculative"):
            verify(group, dict(CONFIG, mtp=1))

    def test_buffered_tokens_cannot_hide_serial_dp_windows(self):
        group = example()
        for rank in group["execution"]["ranks"][4:]:
            for step in rank["steps"]:
                step["start_ns"] += 60
                step["end_ns"] += 60
        for row in group["requests"]:
            for k in ("first_ns", "last_ns", "end_ns"):
                row[k] += 100
            row["visible_ns"] = [n + 100 for n in row["visible_ns"]]
        with self.assertRaisesRegex(ValueError, "disjoint replica"):
            verify(group)

    def test_pipeline_bubbles_are_not_work_and_midstream_token_clock_is_checked(self):
        group = example()
        group["execution"]["ranks"][1]["steps"][1].update(start_ns=125, end_ns=126)
        with self.assertRaisesRegex(ValueError, "disjoint TP"):
            verify(group)
        group = example()
        group["requests"][2]["visible_ns"][1] = 125
        with self.assertRaisesRegex(ValueError, "token precedes"):
            verify(group)
        cfg = dict(CONFIG, pp=2, tp=1)
        rows = [
            dict(
                request_sha256=digest(["row", i]),
                input_ids_sha256=digest([i]),
                input_tokens=1,
                tokens=1,
                visible_ns=[200],
                first_ns=200,
                last_ns=200,
                end_ns=201,
            )
            for i in range(5)
        ]
        work = [[[[i, 1, 0, 1] for i in slots]] for slots in ((0, 1, 2), (3, 4))]
        event = trace(rows, work, cfg=cfg)
        for rank, when in zip(event["ranks"], (110, 170, 130, 150)):
            rank["steps"][0].update(start_ns=when, end_ns=when + 5)
        with self.assertRaisesRegex(ValueError, "disjoint replica"):
            verify(dict(start_ns=90, requests=rows, execution=event), cfg=cfg)

    def test_idle_replica_must_still_report_its_topology(self):
        rows = example()["requests"][-1:]
        valid = dict(start_ns=90, requests=rows, execution=trace(rows, [[[[0, 2, 0, 1]]], []]))
        self.assertEqual(len(verify(valid)), 8)
        valid["execution"]["ranks"].pop()
        with self.assertRaisesRegex(ValueError, "incomplete rank"):
            verify(valid)

    def test_changed_slot_sequence_cannot_pass_even_if_all_ranks_agree(self):
        for change in (
            "split",
            "move",
            "omit",
            "resurrect",
            "duplicate",
            "truncated",
            "excess",
            "bad_draft",
            "out_of_order",
            "float",
            "after",
            "rechunk",
        ):
            group = example()
            for rank in group["execution"]["ranks"][:4]:
                steps = rank["steps"]
                a, b, c = [s["slots"] for s in steps]
                if change == "split":
                    a.pop()
                if change == "move":
                    b[-1][0] = 4
                if change == "omit":
                    b.pop()
                if change == "resurrect":
                    c.insert(0, [0, 0, 0, 1])
                if change == "duplicate":
                    a[0][0] = 1
                if change == "truncated":
                    steps.pop()
                if change == "excess":
                    c[0][2:] = [1, 2]
                if change == "bad_draft":
                    b[0][2] = 1
                if change == "out_of_order":
                    b.reverse()
                if change == "float":
                    b[0][2] = 2.0
                if change == "after":
                    steps[2]["end_ns"] = 180
                if change == "rechunk":
                    a[1][1] = 3
            with self.subTest(change=change), self.assertRaises(ValueError):
                verify(group)

    def test_clock_input_topology_or_identity_drift(self):
        for change in (
            "first",
            "last",
            "overlap",
            "late",
            "pipeline",
            "mapping",
            "rank",
            "input",
            "pin",
            "sample",
            "ordinal",
            "alter",
            "missing",
        ):
            group = example()
            event = group["execution"]
            r = event["ranks"]
            if change == "first":
                group["requests"][0]["first_ns"] = 109
            if change == "last":
                group["requests"][0]["last_ns"] = 129
            if change == "overlap":
                r[0]["steps"][1]["start_ns"] = 101
            if change == "late":
                for rank in r[4:]:
                    for step in rank["steps"]:
                        step["start_ns"] += 15
                        step["end_ns"] += 15
            if change == "pipeline":
                for rank in r[2:4]:
                    rank["steps"][0].update(start_ns=93, end_ns=96)
            if change == "mapping":
                r[1]["lane"] = 0
            if change == "rank":
                r[1]["rank"] = False
            if change == "input":
                r[-1]["inputs_sha256"] = digest("different vocabulary")
            if change == "pin":
                event["activation_sha256"] = digest("other")
            if change == "sample":
                event["sample_sha256"] = digest("other")
            if change == "ordinal":
                event["group_index"] = False
            if change == "alter":
                r[1]["steps"][1]["slots"][0][3] = 2
            if change == "missing":
                del group["execution"]
            with self.subTest(change=change), self.assertRaises(ValueError):
                verify(group)

    def test_original_serial_stream_was_not_proof_of_engine_batching(self):
        plan = samples.sample_plan()
        rec = samples.receipt_for(plan)
        for arm in samples._arms(rec):
            for group in arm["groups"]:
                cursor = group["start_ns"]
                delta = (max(r["end_ns"] for r in group["requests"]) - cursor) // len(
                    group["requests"]
                )
                for row in group["requests"]:
                    row.update(
                        first_ns=cursor + delta // 4,
                        last_ns=cursor + delta // 2,
                        end_ns=cursor + delta,
                    )
                    cursor = row["end_ns"]
        replay = metrics.verify(plan, rec)
        self.assertTrue(replay["front_gate"])
        self.assertFalse(replay["rank_steps_checked"])
        self.assertTrue(replay["diagnostic_only"])
        # Exercise only the arm parser, never create a service measurement.
        plan["scope"] = "offline_engine"
        target = next(a for a in samples._arms(rec) if len(a["groups"][0]["requests"]) == 16)
        with self.assertRaisesRegex(ValueError, "unexpected receipt fields"):
            metrics._run_arm(
                plan,
                plan["batches"][-1],
                target,
                target["name"],
                dict(end=0, seen=set(), inputs={}, outputs={}),
            )

    @patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path])
    def test_actual_callback_collects_ids_and_steps_then_rechecks_on_replay(self):
        plan, raw = callbacks._sample()
        keys = list(raw)[:5]
        for spec in plan["arms"].values():
            spec["execution_schema"] = engine.SCHEMA
        cfg = dict(CONFIG, tp=1, dp=1, pp=1, mtp=0, max_num_batched_tokens=1024, prefill_chunk=1024)
        expected = {
            k: dict(
                input_tokens=len(raw[k].encode()), input_ids_sha256=digest(list(raw[k].encode()))
            )
            for k in keys
        }
        plan["preflight"] = dict(
            profiles=dict(configs=dict(new_native=cfg), new={}),
            settings_sha256=dict(new_native=digest(cfg)),
            tokens=dict(new=dict(requests=expected, vocab_size=256)),
        )
        events = []

        @contextmanager
        def active(name, spec, sid):
            with callbacks.cpu_activate(name, spec, sid) as (proof, generate):

                def stream(texts, opt, deadline):
                    self.assertEqual(opt["request_sha256"], tuple(keys))
                    start = time.perf_counter_ns()
                    rows = [dict(request_sha256=k, **expected[k]) for k in keys]
                    work = [
                        [[j, r["input_tokens"] if i == 0 else 0, 0, 1] for j, r in enumerate(rows)]
                        for i in range(3)
                    ]
                    trace_data = trace(
                        rows,
                        [work],
                        cfg=cfg,
                        sample=sid,
                        activation=proof["activation_sha256"],
                        start=start,
                    )
                    steps = trace_data["ranks"][0]["steps"]
                    for i, event in enumerate(generate(texts, opt, deadline)):
                        if "token_id" in event and event["index"] == 0:
                            step = steps[i // len(texts)]
                            step["start_ns"] = start
                            step["end_ns"] = time.perf_counter_ns()
                            start = step["end_ns"]
                        if "finish" in event:
                            event["input_ids"] = list(texts[event["index"]].encode())
                        yield event
                    events.append(trace_data)

                proof.update(
                    measurement_purpose="benchmark",
                    settings_sha256=digest(cfg),
                    read_execution=lambda index: events[index],
                )
                yield proof, stream

        with self.assertRaisesRegex(ValueError, "wrong measurement purpose"):
            capture._arm(plan, "new_native", [keys], raw, active, set(), 10**9, purpose="msprof")
        arm = capture._arm(plan, "new_native", [keys], raw, active, set(), 10**9)
        events[0]["ranks"].clear()

        def replay():
            return metrics._run_arm(
                plan,
                dict(groups=[keys]),
                arm,
                "new_native",
                dict(end=0, seen=set(), inputs={}, outputs={}),
            )

        out = replay()
        timing = out["execution_timing"]
        self.assertEqual(timing["wall_ns"], out["measured_ns"])
        self.assertEqual(timing["phases"]["prefill"]["prefill_tokens"], out["total_input_tokens"])
        arm["groups"][0]["execution"]["ranks"][0]["steps"][1]["slots"].pop()
        with self.assertRaisesRegex(ValueError, "missing or retired"):
            replay()
