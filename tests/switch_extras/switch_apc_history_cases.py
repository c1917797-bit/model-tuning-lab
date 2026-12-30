"""Synthetic ordinal cohorts with overlapping spans. No historical program is executed."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_apc_history as apc


def proof(base, scope, rows):
    return dict(
        verified=True,
        scope=scope,
        rows=rows,
        serving_pids_by_rank={str(i): base + i for i in range(4)},
    )


def arm(wall, identity):
    data = dict(requests=40, output_tokens=40960)
    receipt = dict(data, rows_sha256=identity, all_apc_3072=True, all_sse_completed=True)
    stats = dict(
        data,
        wall_s=wall,
        output_tokens_per_second=40960 / wall,
        mean_ttft_ms=220,
        mean_tpot_ms=2,
        mean_e2e_ms=2600,
        p95_e2e_ms=3000,
    )
    arrival = dict(
        rows_sha256=identity,
        first_request_ttft_ms=120,
        cohorts=[
            dict(
                ordinals=[lo, hi],
                count=hi - lo + 1,
                first_submit_relative_s=start,
                last_done_relative_s=end,
                mean_ttft_ms=ttft,
                mean_tpot_ms=2,
                mean_e2e_ms=2600,
            )
            for lo, hi, start, end, ttft in (
                (0, 15, 0, 6, 100),
                (16, 31, 3, 8, 200),
                (32, 39, 6, wall, 500),
            )
        ],
    )
    return receipt, stats, arrival


def fixture():
    cards = list(range(4))
    offsets = list(range(3264, 5761, 64))
    qualification = dict(
        proof(1, "provided_runtime_receipts", 4096),
        physical_npus=cards,
        layers=64,
        source_sha256="b" * 64,
        model_config_sha256="c" * 64,
        directory="prior",
        receipt_sha256="d" * 64,
        requests=list(range(16)),
    )
    pairs = []
    arrivals = []
    for i, (native, candidate) in enumerate(((10, 20), (20, 10), (30, 15))):
        pair = dict(
            pair=i,
            manifest_sha256="a" * 64,
            arms={},
            hot={},
            prior_byte_proof=deepcopy(qualification),
            timing_route_proof=proof(
                10, "actual_timing_hit_routes_after_separate_byte_qualification", 160
            ),
        )
        arrival = dict(
            pair=i, candidate_positions=offsets.copy(), candidate_position_count=40, arms={}
        )
        for j, (key, wall) in enumerate((("native", native), ("candidate", candidate))):
            pair["arms"][key], pair["hot"][key], arrival["arms"][key] = arm(
                wall, str(2 * i + j) * 64
            )
        pairs.append(pair)
        arrivals.append(arrival)
    stage = dict(
        schema="hypic-curated-stage/v1",
        exit_code=0,
        requests=240,
        scope="three matched 40request/C16/32768input/fixed1024 pairs; native prefix cache3072 both arms",
        decision="inconsistent_gain_fullquality_deferred",
        quality_gate="deferred_pending_repeatable_target_benefit",
        candidate_rank_hit_routes=480,
        layers=64,
        instrumented=False,
        all_three_pairs_positive=False,
        no_negative_pair_discarded=True,
        historical_36pct_reproduced=False,
        source_sha256="b" * 64,
        model_config_sha256="c" * 64,
        post_run_independent_audit_sha256="e" * 64,
        physical_npus=cards,
        pairs=pairs,
        throughput_gain_pct_by_pair=[-50, 100, 100],
        mean_pair_gain_pct=50,
        pooled_wall_gain_pct=100 / 3,
    )
    diagnostic = dict(
        raw_analysis_sha256="f" * 64,
        no_first_pair_discarded=True,
        scope="post-run arrival/shape structure, not compiler or kernel root-cause proof",
        prior_position_coverage_audit=dict(
            prior_qualification="prior",
            target_offsets=offsets,
            prior_offsets=offsets[:16],
            prior_equals_first16=True,
            later24_missing_byte_coverage=True,
        ),
        next_qualification_coverage=dict(
            requests=40,
            concurrency=16,
            input_tokens=32768,
            output_tokens=64,
            required_four_rank64_layer_receipts=10240,
        ),
        analysis=dict(
            scope="post-run_request_timing_structure_not_kernel_root_cause", pairs=arrivals
        ),
    )
    return stage, diagnostic


class APCHistory(unittest.TestCase):
    def test_audit_binds_only_the_named_stage_and_redacts_operational_fields(self):
        stage, diag = fixture()
        stage["directory"] = "private-directory"
        experiment = dict(
            id="exp-20261209-hypic-independent-tp4",
            evidence_index=apc.INDEX,
            model=dict(
                name="Qwen3.6 BF16 27B",
                layers=64,
                gdn_layers=48,
                fa_layers=16,
                config_sha256=stage["model_config_sha256"],
            ),
            hardware=dict(
                tensor_parallel=4,
                device="Ascend 910B4 32GiB",
                host="private-host",
                physical_npus=list(stage["physical_npus"]),
            ),
            source=dict(core_sha256=stage["source_sha256"], image_config_sha256="7" * 64),
            protocol=dict(
                manifest_sha256=stage["pairs"][0]["manifest_sha256"],
                final_target=dict(
                    input_tokens=32768, output_tokens=1024, requests=40, concurrency=16, pairs=3
                ),
            ),
            next_qualification_coverage=dict(
                requests=40, concurrency=16, output_tokens=64, receipt_rows=10240
            ),
        )
        target = dict(
            name="C16 40-request fixed1024 three pairs",
            curated_summary="TARGET_1024_STAGE.json",
            directory=stage["directory"],
            source_sha256=stage["source_sha256"],
            decision=stage["decision"],
            exit_code=0,
            requests=40,
            concurrency=16,
            output_tokens=1024,
            pairs=3,
            native_prefix_cache=True,
            native_apc_tokens=3072,
            batch_token_budget=30000,
            gpu_memory_utilization=0.9,
            graph_mode="eager",
            actual_sse_completed=240,
            actual_rank_routes=480,
            all_pairs_retained=True,
            no_final_quality_launched=True,
            no_result_claim=False,
            throughput_gain_pct_by_pair=[-50, 100, 100],
            mean_pair_gain_pct=50,
            pooled_wall_gain_pct=100 / 3,
        )
        review = dict(
            name="C16 40-request fixed1024 final independent audit",
            summary="TARGET_1024_STAGE.json",
            directory=stage["directory"],
            decision=stage["decision"],
            all_three_pairs_retained=True,
            audit_sha256=stage["post_run_independent_audit_sha256"],
        )
        arrival = dict(
            name="target1024 request timing structure",
            summary="TARGET_1024_ARRIVAL_DIAGNOSTIC.json",
            actual_positions=40,
            prior_qualification_requests=16,
            next_qualification_requests=40,
            not_a_kernel_root_cause_claim=True,
        )
        index = dict(
            schema="hypic-stage-evidence/v1",
            core_sha256=stage["source_sha256"],
            stages=[dict(name="different panel", mean_pair_gain_pct=90), target, review, arrival],
        )
        blobs = {apc.STAGE: stage, apc.ARRIVAL: diag, apc.EXPERIMENT: experiment, apc.INDEX: index}
        with patch.object(apc, "_blob", side_effect=lambda root, key: blobs[key]):
            result = apc.audit()
            self.assertEqual(result["mean_pair_gain_pct"], 50)
            self.assertEqual(result["identity"]["batch_token_budget"], 30000)
            self.assertNotIn("private-", json.dumps(result))
            self.assertNotIn("physical_npus", json.dumps(result))
            for record, key, value in (
                (experiment["model"], "config_sha256", "0" * 64),
                (experiment["hardware"], "physical_npus", [0, 1, 2, 4]),
                (experiment["protocol"], "manifest_sha256", "0" * 64),
                (index, "core_sha256", "0" * 64),
                (target, "mean_pair_gain_pct", 90),
                (target, "graph_mode", "graph"),
                (review, "audit_sha256", "0" * 64),
                (arrival, "prior_qualification_requests", 40),
                (index, "stages", index["stages"] + [target]),
            ):
                with patch.dict(record, {key: value}), self.assertRaises(ValueError):
                    apc.audit()

    def test_keep_first_loss_weighted_cohorts_and_distinct_pooled_rate(self):
        stage, diag = fixture()
        r = apc._summarize(stage, diag)
        self.assertEqual(r, json.loads(json.dumps(r, allow_nan=False)))
        self.assertEqual(r["timed_card_seconds"], 420)
        self.assertEqual(r["mean_pair_gain_pct"], 50)
        self.assertAlmostEqual(r["pooled_wall_gain_pct"], 100 / 3)
        self.assertEqual(r["pairs"][0]["delta_pct"]["output_tokens_per_second"], -50)
        self.assertEqual(r["coverage"]["prior_layer_receipts"], 4096)
        self.assertEqual(r["coverage"]["missing_positions"], 24)
        self.assertFalse(r["coverage"]["full_byte_coverage"])
        self.assertTrue(r["quality_deferred"])
        self.assertFalse(r["service_training"] or r["p95_recomputed"] or r["performance_evidence"])
        self.assertNotIn("serving_pids", json.dumps(r))

    def test_reject_stale_identity_false_qualification_or_reused_rows(self):
        for edit in (
            lambda p: p["arms"]["candidate"].update(all_apc_3072=False),
            lambda p: p["prior_byte_proof"].update(rows=10240),
            lambda p: p["timing_route_proof"].update(rows=40),
            lambda p: p["timing_route_proof"].update(
                serving_pids_by_rank=p["prior_byte_proof"]["serving_pids_by_rank"]
            ),
            lambda p: p["arms"]["native"].update(rows_sha256="d" * 64),
            lambda p: p.update(manifest_sha256="e" * 64),
            lambda p: p["hot"]["native"].update(p95_e2e_ms=True),
            lambda p: p["hot"]["native"].update(wall_s=11),
        ):
            stage, diag = fixture()
            edit(stage["pairs"][1])
            with self.assertRaises(ValueError):
                apc._summarize(stage, diag)
        stage, diag = fixture()
        stage["pairs"][1]["arms"]["native"]["rows_sha256"] = "0" * 64
        diag["analysis"]["pairs"][1]["arms"]["native"]["rows_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            apc._summarize(stage, diag)

    def test_reject_dropped_or_misweighted_cohort_and_position_drift(self):
        for edit in (
            lambda c: c.pop(),
            lambda c: c[1].update(count=15),
            lambda c: c[0].update(ordinals=[1, 16]),
            lambda c: c[1].update(mean_ttft_ms=201),
            lambda c: c[1].update(mean_tpot_ms=1.99),
            lambda c: c[2].update(last_done_relative_s=9.9),
            lambda c: c[2].update(mean_e2e_ms=2450),
        ):
            stage, diag = fixture()
            edit(diag["analysis"]["pairs"][0]["arms"]["native"]["cohorts"])
            with self.assertRaises(ValueError):
                apc._summarize(stage, diag)
        stage, diag = fixture()
        diag["analysis"]["pairs"][1]["candidate_positions"].reverse()
        with self.assertRaises(ValueError):
            apc._summarize(stage, diag)

    def test_no_fetch_or_substituted_object(self):
        response = subprocess.CompletedProcess([], 128, b"")
        with patch.object(apc.subprocess, "run", return_value=response) as run:
            with self.assertRaises(apc.HistoryUnavailable):
                apc.audit()
            self.assertIn("--no-lazy-fetch", run.call_args.args[0])
            self.assertEqual(run.call_args.kwargs["env"]["GIT_ALLOW_PROTOCOL"], "")
            self.assertEqual(run.call_args.args[0][-1], apc.COMMIT + ":" + apc.STAGE)
            response.returncode = 0
            with self.assertRaisesRegex(ValueError, "inconsistent"):
                apc.audit()

    def test_local_objects_when_available(self):
        try:
            r = apc.audit()
        except apc.HistoryUnavailable as exc:
            self.assertIn(apc.COMMIT, str(exc))
            return
        self.assertAlmostEqual(r["timed_card_seconds"], 20042.334890764207)
        self.assertAlmostEqual(r["mean_pair_gain_pct"], 4.333540305484514)
        self.assertAlmostEqual(r["pooled_wall_gain_pct"], 3.7327064189903947)
        self.assertEqual(r["coverage"]["candidate_rank_hit_routes"], 480)
        self.assertEqual(r["model"], "Qwen3.6-27B")
        self.assertEqual(r["soc"], "Ascend910B4")
        self.assertEqual(r["tp"], 4)
        self.assertEqual(r["identity"]["graph_mode"], "eager")
        self.assertIsNone(r["identity"]["framework_version"])
        self.assertEqual(r["throughput"]["losses"], [0])
        self.assertEqual(r["throughput"]["worst_pair"], 0)
        self.assertAlmostEqual(r["throughput"]["pooled_ratio"], 1.037327064189904)


if __name__ == "__main__":
    unittest.main()
