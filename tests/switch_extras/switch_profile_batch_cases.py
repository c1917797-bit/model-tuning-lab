"""Diagnostic selection on local tokenizers and independent scheduler oracles. No devices."""

from copy import deepcopy
from itertools import permutations
import inspect
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import switch_ascend_calibration_cases as fx
import switch_ascend_target_cases as intake

host = fx.calibration.host
batch = host.batch
digest = host.digest


def config(dp, cap):
    return dict(
        dp=dp,
        tp=4 // dp,
        pp=1,
        mtp=0,
        prefix_cache=0,
        max_model_len=4096,
        chunked_prefill=True,
        prefill_chunk=1024,
        max_num_batched_tokens=cap,
        max_num_seqs=4,
    )


def sample(lengths, counts=(1, 1, 1, 1), weights=(1, 1, 1, 1)):
    loads = [
        dict(batch=n, input_tokens=size, output_tokens=16, weight=w)
        for n, size, w in zip(counts, lengths, weights)
    ]
    case = dict(
        workloads=loads, checkpoints=dict(target=dict(tokenizer_bundle_sha256=digest("tok")))
    )
    slots = [
        [
            dict(
                id=f"{i}/{j}",
                prompt_sha256=digest([i, j]),
                input_ids_sha256=digest([i, j, "ids"]),
                input_tokens=w["input_tokens"],
            )
            for j in range(w["batch"])
        ]
        for i, w in enumerate(loads)
    ]
    return case, slots


class Selection(unittest.TestCase):
    def frontend_issues(self, cfg):
        # Exercise the actual constructor mapping and DP partitioner without a launch.
        raw = dict(cfg, batch=4, graph=0, kv_cache_gib=1)
        enabled = raw.pop("chunked_prefill")
        options = host.launch.engine_args("target", raw, enabled, 4)
        job = dict(options=options, physical="0,1,2,3", visible="0,1,2,3", resources=list(range(4)))
        jobs = host.launch.partition_jobs(job) if cfg["dp"] > 1 else [job]
        self.assertEqual(len(jobs), cfg["dp"])
        for child in jobs:
            local = child["options"]
            self.assertEqual(local["data_parallel_size"], 1)
            self.assertEqual(
                local["long_prefill_token_threshold"], cfg["prefill_chunk"] if enabled else 0
            )
        return [host.launch.sync_issues(child["options"]) for child in jobs]

    def test_reject_incompatible_frontends_even_when_every_prompt_would_fit(self):
        case, slots = sample([8, 3, 7, 2])
        for cfg, issue in (
            (dict(config(2, 1000), chunked_prefill=False), "unchunked_context_budget"),
            (dict(config(2, 2048), max_model_len=629), "prefill_threshold_context"),
            (dict(config(2, 8), max_num_seqs=9, prefill_chunk=4), "sequence_budget"),
        ):
            self.assertEqual(self.frontend_issues(cfg), [[issue], [issue]])
            for enabled in (False, True):
                with (
                    self.subTest(issue=issue, enabled=enabled),
                    self.assertRaisesRegex(ValueError, issue),
                ):
                    batch.plan(dict(case, target_replicas=enabled), slots, [config(1, 2048), cfg])

    def test_sync_boundaries_and_inactive_threshold(self):
        case, slots = sample([8, 3, 7, 2])
        configs = [
            dict(config(1, 1024), max_model_len=1024),
            dict(config(2, 512), max_model_len=512, chunked_prefill=False),
            dict(config(2, 16), max_num_seqs=16, prefill_chunk=8),
        ]
        for cfg in configs:
            self.assertEqual(self.frontend_issues(cfg), [[]] * cfg["dp"])
        self.assertEqual(batch.plan(case, slots, configs)["width"], 4)

    def test_one_order_covers_native_multiple_chunks_and_uncut_replicas(self):
        case, slots = sample([900, 100, 900, 100])
        case["target_replicas"] = True
        configs = [
            dict(config(1, 712), prefill_chunk=256),
            dict(config(2, 228), prefill_chunk=128),
            dict(config(2, 1100), chunked_prefill=False, max_model_len=1100),
            dict(config(4, 200), prefill_chunk=200),
        ]
        plan = batch.plan(case, slots, configs)
        self.assertEqual(plan["counts"], [1] * 4)
        self.assertEqual(plan["layouts"][1]["tokens"], [1000, 1000])
        self.assertEqual(plan, batch.plan(case, slots, configs[::-1] + configs[:1]))
        sizes = [item["input_tokens"] for item in plan["selected"]]
        self.assertEqual(sizes, [900, 900, 100, 100])
        ids = [[i] * n for i, n in enumerate(sizes)]
        for cfg in configs:
            self.assertEqual(self.frontend_issues(cfg), [[]] * cfg["dp"])
            host._profile_capacity(ids, cfg, cfg["chunked_prefill"], vocab_size=4, bind_layout=True)
        with self.assertRaises(ValueError):
            host._profile_capacity(ids, configs[0], True, bind_layout=False)
        with self.assertRaisesRegex(ValueError, "replica cannot fit"):
            host._profile_capacity(
                [ids[0], ids[2], ids[1], ids[3]], configs[1], True, bind_layout=True
            )
        self.assertEqual(plan["chunk_planner_sha256"], batch.chunks.code_pin())
        self.assertNotIn(digest(configs[2]), plan["chunk_plans"])
        for cfg, passes in zip(configs, (4, 8, 1, 5)):
            if passes == 1:
                continue
            row = plan["chunk_plans"][digest(cfg)]
            self.assertEqual(row, batch.chunks.build(sizes, cfg))
            self.assertEqual((row["prefill"], row["mixed"]), (1, passes - 1))
            for step in range(passes + 4):
                frame = batch.chunks.frame(sizes, row, row["warmup"] + step)
                for i in range(cfg["dp"]):
                    cost = sum(s[1] for s in frame[i :: cfg["dp"]])
                    self.assertLessEqual(cost, cfg["max_num_batched_tokens"])
        # A non-replica run still requires a single simultaneous prefill.
        with self.assertRaisesRegex(ValueError, "no common"):
            batch.plan(dict(case, target_replicas=False), slots, configs)

    def test_chunk_count_context_and_cold_layout_are_independent_constraints(self):
        case, slots = sample([250, 251, 2, 3])
        case["target_replicas"] = True
        cfg = dict(config(1, 8), prefill_chunk=2)
        plan = batch.plan(case, slots, [cfg])
        self.assertEqual(plan["missing_groups"], [1])
        self.assertEqual(plan["chunk_plans"][digest(cfg)]["passes"], 125)
        self.assertEqual(plan["max_prompt_tokens"], 250)
        for change in (
            dict(max_model_len=378),
            dict(prefill_chunk=9),
            dict(chunked_prefill=False, max_num_batched_tokens=378, max_model_len=378),
        ):
            limited = batch.plan(case, slots, [dict(cfg, **change)])
            self.assertEqual(limited["missing_groups"], [0, 1])
        for change in (dict(pp=2), dict(mtp=1), dict(prefix_cache=1), dict(mtp=False)):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "cold"):
                batch.plan(case, slots, [cfg, dict(config(1, 2048), **change)])

    def test_multistep_selection_matches_independent_per_lane_oracle(self):
        rng = random.Random(104)
        for _ in range(40):
            sizes = [rng.randrange(2, 23) for _ in range(4)]
            case, slots = sample(sizes)
            case["target_replicas"] = True
            configs = [
                dict(config(dp, rng.randrange(8, 30)), prefill_chunk=rng.randrange(2, 10))
                for dp in (1, 2, 2)
            ]

            def feasible(order):
                return all(
                    sum(min(n, cfg["prefill_chunk"]) for n in order[i :: cfg["dp"]])
                    <= cfg["max_num_batched_tokens"]
                    for cfg in configs
                    for i in range(cfg["dp"])
                )

            orders = [
                order
                for width in range(2, 5)
                for order in permutations(sizes, width)
                if feasible(order)
            ]
            if not orders:
                with self.assertRaisesRegex(ValueError, "no common"):
                    batch.plan(case, slots, configs)
                self.assertFalse(batch._possible(sizes, [1] * 4, configs, True, None))
                continue
            self.assertTrue(batch._possible(sizes, [1] * 4, configs, True, None))
            plan = batch.plan(case, slots, configs)
            selected = tuple(x["input_tokens"] for x in plan["selected"])
            self.assertIn(selected, orders)
            self.assertEqual(
                (len(set(selected)), len(selected)), max((len(set(o)), len(o)) for o in orders)
            )

    def test_short_prompts_keep_deterministic_single_step_selection(self):
        case, slots = sample([7, 8, 9, 10], counts=(1, 5, 8, 16))
        configs = [dict(config(1, 113), max_num_seqs=16), config(2, 44)]
        old = batch.plan(case, slots, configs)
        new = batch.plan(dict(case, target_replicas=True), slots, configs)
        self.assertEqual(new["selected"], old["selected"])
        self.assertNotIn("chunk_plans", new)
        self.assertNotIn("chunk_planner_sha256", new)

    def test_fragmented_first_steps_do_not_exhaust_the_placement_budget(self):
        case, slots = sample([901, 888, 777, 666], counts=(1, 5, 8, 16), weights=(1, 4, 5, 5))
        case["target_replicas"] = True
        # 15 * 500 fits in 8 * 999, but each replica can admit just one prompt.
        cfg = dict(config(8, 999), tp=1, prefill_chunk=500)
        plan = batch.plan(case, slots, [cfg])
        self.assertEqual(plan["width"], 8)
        self.assertEqual(plan["layouts"][0]["counts"], [1] * 8)
        with self.assertRaisesRegex(ValueError, "placement budget exhausted"):
            batch._order([900], [2], {2: (1, 900)}, fuel=iter(()))

    def test_multistep_reencoding_and_schedule_are_pinned_to_the_same_inputs(self):
        case, slots = sample([19, 13, 3, 5])
        case["target_replicas"] = True
        configs = [dict(config(1, 24), prefill_chunk=8), dict(config(2, 9), prefill_chunk=4)]
        groups = [[[i] * w["input_tokens"]] for i, w in enumerate(case["workloads"])]
        plan, prompts = batch.resolve(case, slots, groups, configs)
        case[batch.PIN] = digest(plan)
        case[batch.PROMPTS] = digest(batch.manifest(plan))
        replay, actual = batch.resolve(case, slots, groups, configs[::-1], prompts)
        self.assertEqual((replay, actual), (plan, prompts))
        self.assertEqual([digest(p) for p in actual], [r["sha256"] for r in batch.manifest(plan)])
        plan["chunk_plans"][digest(configs[0])]["passes"] += 1
        case[batch.PIN] = digest(plan)
        with self.assertRaisesRegex(ValueError, "differs from approved"):
            batch.resolve(case, slots, groups, configs)

    def test_long_short_grouping_under_multiple_layouts(self):
        lengths = [900, 100, 900, 100]
        case, slots = sample(lengths)
        configs = [config(1, 2048), config(2, 1024), config(4, 1024)]
        rows = [[i] * n for i, n in enumerate(lengths)]
        with self.assertRaisesRegex(ValueError, "replica cannot fit"):
            host._profile_capacity(rows, configs[1], True)
        plan = batch.plan(case, slots, configs)
        self.assertEqual(plan["counts"], [1] * 4)
        self.assertEqual(plan["layouts"][1]["tokens"], [1000, 1000])
        self.assertEqual(plan, batch.plan(case, slots, list(reversed(configs)) + [configs[0]]))
        selected = [rows[row["group"]] for row in plan["selected"]]
        for cfg in configs:
            host._profile_capacity(selected, cfg, True, vocab_size=4)
        self.assertEqual(sorted(len(row) for row in selected), sorted(lengths))

    def test_four_lengths_and_exact_mixture_before_larger_but_biased_batch(self):
        case, slots = sample([2, 3, 7, 9], counts=(1, 5, 8, 16), weights=(1, 2, 2, 3))
        configs = [dict(config(1, 4096), max_num_seqs=16), dict(config(2, 2048), max_num_seqs=8)]
        plan = batch.plan(case, slots, configs)
        self.assertEqual(plan["counts"], [1, 2, 2, 3])
        self.assertEqual(plan["total_variation"], 0)
        self.assertEqual(len({s["input_ids_sha256"] for s in plan["selected"]}), 8)
        self.assertFalse(plan["arrival_replayed"] or plan["cache_hits_replayed"])
        # A traffic shift is part of the approval even when lengths did not change.
        case["traffic"] = batch.distribution(case)
        case["traffic"][0]["cache_hit_rate"] = 0.5
        case["traffic"][1]["arrivals_ms"][-1] = 250
        updated = batch.plan(case, slots, configs)
        self.assertNotEqual(updated["traffic_sha256"], plan["traffic_sha256"])
        self.assertEqual(updated["selected"], plan["selected"])

    def test_context_limit_and_infeasible_replica_count_are_explicit(self):
        case, slots = sample([900, 500, 40, 50])
        cfg = dict(config(2, 1024), max_model_len=629, prefill_chunk=500)
        plan = batch.plan(case, slots, [cfg])
        self.assertEqual(plan["missing_groups"], [0])
        self.assertEqual(plan["max_prompt_tokens"], 500)
        self.assertEqual(plan["total_variation"], 0.25)
        self.assertIn(500, [x["input_tokens"] for x in plan["selected"]])
        with self.assertRaisesRegex(ValueError, "no common"):
            batch.plan(case, slots, [dict(cfg, dp=4)])
        with self.assertRaisesRegex(ValueError, "no common"):
            batch.plan(case, slots, [dict(cfg, max_model_len=130, prefill_chunk=130)])
        limited = dict(config(1, 2048), prefill_chunk=100, max_model_len=2048)
        self.assertEqual(batch.plan(case, slots, [limited])["missing_groups"], [0, 1])
        self.assertFalse(
            batch.plan(case, slots, [dict(limited, chunked_prefill=False)])["missing_groups"]
        )

    def test_backtracking_matches_exhaustive_joint_feasibility(self):
        rng = random.Random(310)
        for _ in range(50):
            sizes = [rng.randrange(2, 14) for _ in range(4)]
            counts = [1, 1, rng.choice([1, 2]), rng.choice([1, 2])]
            caps = {1: (6, 60), 2: (3, rng.randrange(12, 33)), 3: (2, rng.randrange(8, 28))}
            values = tuple(n for n, v in zip(sizes, counts) for _ in range(v))

            def feasible(order):
                return all(
                    sum(order[i::dp]) <= limit for dp, (_, limit) in caps.items() for i in range(dp)
                )

            expected = any(feasible(order) for order in permutations(values))
            got = batch._order(sizes, counts, caps)
            self.assertEqual(got is not None, expected)
            if got:
                self.assertTrue(feasible([sizes[i] for i in got]))

    def test_reject_duplicate_and_unverified_lengths(self):
        case, slots = sample([8, 3, 7, 2])
        for key in ("input_tokens", "prompt_sha256", "input_ids_sha256"):
            changed = deepcopy(slots)
            changed[0][0][key] = slots[1][0][key]
            with self.subTest(key=key), self.assertRaises(ValueError):
                batch.plan(case, changed, [config(1, 2048)])


class Shortlist(unittest.TestCase):
    def prepare(self, lengths, multi=False):
        self.case, slots = sample(lengths, (1, 5, 8, 16))
        base = dict(
            config(1, 65536),
            max_num_seqs=16,
            prefill_chunk=4096,
            max_model_len=8192,
            batch=16,
            graph=0,
            kv_cache_gib=1,
        )
        base.pop("chunked_prefill")
        self.case.update(baseline=base, model=dict(name="target"), target_replicas=multi)
        self.native = dict(
            name="new_native",
            config=base,
            chunked_prefill=True,
            slots=slots,
            arm=dict(devices=4, tokenizer_sha256=digest("tok")),
            case_sha256=digest(self.case),
        )

    def row(self, **changes):
        cfg = dict(self.case["baseline"], **changes)
        args = intake.handoff.bundle_api.control.pick.options(self.case, cfg)
        return dict(config=cfg, engine_sha256=digest(args))

    def test_short_business_output_does_not_consume_the_only_diagnostic_place(self):
        self.prepare([4096] * 4)
        short, exact = self.row(max_model_len=4112), self.row(max_model_len=4225)
        slots = self.native["slots"]
        pick = intake.handoff.bundle_api.control.pick
        self.assertTrue(pick.screening.fits(short["config"], True, slots, [16] * 4))
        with self.assertRaisesRegex(ValueError, "no common"):
            batch.plan(self.case, slots, [dict(short["config"], chunked_prefill=True)])
        rows = [short, exact, self.row(max_model_len=5000)]
        before = digest(rows)
        kept, deferred = batch.shortlist(self.case, self.native, rows, 1)
        self.assertEqual(kept, [exact])
        self.assertEqual(digest(rows), before)
        reason = dict(config_sha256=digest(short["config"]), reasons=["no_common_profile_batch"])
        self.assertEqual(deferred, [reason])
        self.assertEqual(batch.shortlist(self.case, self.native, [short], 1), ([], [reason]))

    def test_joint_order_needs_enough_short_slots_for_every_replica(self):
        self.prepare([4096, 4200, 4200, 4200], multi=True)
        first, second = self.row(max_model_len=4225), self.row(dp=2, tp=2)
        last = self.row(max_model_len=4226)
        self.assertEqual(batch.shortlist(self.case, self.native, [second], 1), ([second], []))
        kept, deferred = batch.shortlist(self.case, self.native, [first, second, last], 2)
        self.assertEqual(kept, [first, last])
        self.assertEqual(deferred[0]["config_sha256"], digest(second["config"]))
        arms = [dict(self.native, name="new_optimized", config=r["config"]) for r in kept]
        self.assertEqual(batch.from_contracts(self.case, [self.native, *arms])["width"], 1)

    def test_bad_identity_invalid_scheduler_and_exhaustion_cannot_skip_a_candidate(self):
        self.prepare([4096] * 4, multi=True)
        good = self.row(dp=2, tp=2)
        short = self.row(max_model_len=4112)
        for error, native, row in (
            ("native", dict(self.native, case_sha256=digest("another")), short),
            ("engine", self.native, dict(short, engine_sha256=good["engine_sha256"])),
            ("sequence_budget", self.native, self.row(max_num_batched_tokens=10)),
        ):
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                batch.shortlist(self.case, native, [row, good], 1)
        with patch.object(batch, "_PLACEMENTS", 0), self.assertRaisesRegex(ValueError, "exhausted"):
            batch.shortlist(self.case, self.native, [short, good], 1)
        self.native["slots"][0][0]["input_tokens"] += 1
        with self.assertRaisesRegex(ValueError, "changed length"):
            batch.shortlist(self.case, self.native, [short], 1)


class Native(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import switch_large_tokens as tokens

        class Pair(fx.Calibration):
            _class_cleanups = []

        cls.addClassCleanup(Pair.doClassCleanups)
        Pair.setUpClass()
        cls.src = Pair.root / "new"
        cls.meta = tokens.inspect(cls.src, fx.calibration.refs.dataset.corpus())
        p = Pair()
        cls.cohort = Pair.bundle
        raw = [p.prepare(), p.prepare("new_optimized", config=Pair.config)]
        cls.configs = [dict(c["config"], chunked_prefill=c["chunked_prefill"]) for c in raw]
        cls.plan = batch.from_contracts(cls.cohort["case"], raw)

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        case = dict(self.cohort["case"], profile_batch_sha256=digest(self.plan))
        case[batch.PROMPTS] = digest(batch.manifest(self.plan))
        refs = [
            [
                dict(id=s["id"], prompt_sha256=s["prompt_sha256"], answer_sha256=digest(i))
                for i, s in enumerate(row)
            ]
            for row in self.cohort["slots"]
        ]
        self.h = SimpleNamespace(
            profiles=None,
            case=case,
            target_replicas=False,
            roots={"target": self.src},
            references=refs,
            prompts=deepcopy(self.cohort["prompts"]),
            profile_plan=None,
            audit_root=Path(temp.name),
        )

    def resolve(self):
        host.Runtime._prepare_profiles(self.h, self.configs, self.meta)

    def test_host_reencodes_originals_and_pins_exact_calibration_order(self):
        self.assertIsNone(inspect.signature(host.run).parameters["profiles"].default)
        self.resolve()
        h = self.h
        self.assertEqual(h.profile_plan, self.plan)
        self.assertEqual(
            [digest(p) for p in h.profiles], [x["input_ids_sha256"] for x in self.plan["selected"]]
        )
        self.assertEqual(len(h.screen_inputs), 30)
        self.assertEqual(digest(h.profiles), h.profile_inputs_sha256)
        record = h.audit_root / (digest(self.plan) + ".json")
        self.assertEqual(json.loads(record.read_bytes()), self.plan)
        self.resolve()
        record.write_text("{}")
        with self.assertRaisesRegex(ValueError, "changed private"):
            self.resolve()

    def test_unselected_slots_and_selected_order_are_both_bound(self):
        self.resolve()
        self.h.profiles.reverse()
        with self.assertRaisesRegex(ValueError, "manual profile"):
            self.resolve()
        self.h.profiles = None
        self.h.references[-1][-1]["id"] = "new-id"
        with self.assertRaisesRegex(ValueError, "differs from approved"):
            self.resolve()

    def test_wrong_vocab_and_candidate_change_rejected_even_when_lengths_fit(self):
        self.h.case.pop(batch.PIN)
        self.h.case.pop(batch.PROMPTS)
        self.h.profiles = [[999999999, 99]]
        with self.assertRaisesRegex(ValueError, "profile inputs"):
            self.resolve()
        self.h.case[batch.PIN] = digest(self.plan)
        self.h.case[batch.PROMPTS] = digest(batch.manifest(self.plan))
        self.h.profiles = None
        self.configs = [*self.configs, dict(self.configs[-1], graph=1 - self.configs[-1]["graph"])]
        with self.assertRaisesRegex(ValueError, "differs from approved"):
            self.resolve()


class Handoff(unittest.TestCase):
    def test_equal_length_rank_substitution_stops_before_screen_admission(self):
        import switch_profile_cycle_cases as cycle

        f = cycle.Funded()
        f.setUp()
        self.addCleanup(f.doCleanups)
        f.prompts[0]["sha256"] = digest("different sequence of the same length")
        with self.assertRaisesRegex(ValueError, "native rank inputs differ"):
            f.invoke(max_trials=1, max_sections=0)
        self.assertEqual(f.calls, ["baseline"])
        self.assertFalse(f.meter.report()["pending"])

    def test_plan_protected_before_target_calibration(self):
        class Intake(intake.Target):
            _class_cleanups = []

        self.addCleanup(Intake.doClassCleanups)
        Intake.setUpClass()
        p = deepcopy(Intake.packet)
        self.assertEqual([d["dp"] for d in p["profile_plan"]["layouts"]], [1, 2])
        self.assertFalse(p["profile_plan"]["device_requested"])
        p["profile_plan"]["selected"].reverse()
        with self.assertRaisesRegex(ValueError, "changed handoff"):
            intake.handoff.assess(p, expected_sha256=digest(p), results=[], result_pins=[])
