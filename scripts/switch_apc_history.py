"""Cross-check archived native-APC pair and arrival summaries offline.

The three timing pairs share a distinct, earlier byte qualification. Route
counts do not extend it to new positions. Cohorts are submit ordinals and
may overlap. The original request trace is absent, so P95 is reported only.
"""

import hashlib
import json
import math
import os
import re
from statistics import mean
import subprocess
import sys

from switch_hypic_history import COMMIT, ROOT, HistoryUnavailable
from switch_pair_risk import compare


PREFIX = "projects/hypic-paper-ascend-20261209/TARGET_1024_"
STAGE = PREFIX + "STAGE.json"
ARRIVAL = PREFIX + "ARRIVAL_DIAGNOSTIC.json"
EXPERIMENT = ".agents/experiments/exp-20261209-hypic-independent-tp4.yaml"
INDEX = "projects/hypic-paper-ascend-20261209/EVIDENCE_INDEX.json"
PINS = {
    STAGE: "ebd444acf1f51da5bc8ed44201dadff80661bb372a0e43b131fd3caf71dce870",
    ARRIVAL: "62b988b2af636f99dbf0fea11e901f02910ab1773642c9532bfea92740f17a92",
    EXPERIMENT: "7355af5e65eebe29ba101707dd73055b4db8f6c4795e5ca2cb949a69b28e033d",
    INDEX: "a9ac4a3b6b85e1d4639abd6f7832f92338f8486b1bab7f31d19d007bc227cb98",
}
MEANS = ("mean_ttft_ms", "mean_tpot_ms", "mean_e2e_ms")
METRICS = ("wall_s", "output_tokens_per_second", *MEANS, "p95_e2e_ms")
ARMS = ("native", "candidate")


def _check(ok):
    if not ok:
        raise ValueError("inconsistent native APC history")


def _blob(root, path):
    _check(path in PINS)
    result = subprocess.run(
        ["git", "--no-lazy-fetch", "--no-replace-objects", "cat-file", "blob", COMMIT + ":" + path],
        cwd=root,
        env=dict(
            os.environ,
            GIT_NO_LAZY_FETCH="1",
            GIT_ALLOW_PROTOCOL="",
            GIT_TERMINAL_PROMPT="0",
            GIT_OPTIONAL_LOCKS="0",
        ),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if result.returncode:
        raise HistoryUnavailable(
            f"Missing local APC history at {COMMIT} or unsupported offline Git. No fetch attempted."
        )
    _check(hashlib.sha256(result.stdout).hexdigest() == PINS[path])
    return json.loads(result.stdout)


def _same(row, **expected):
    for k, v in expected.items():
        _check(type(row[k]) is type(v) and row[k] == v)


def _sha(value):
    _check(type(value) is str and re.fullmatch("[a-f0-9]{64}", value))
    return value


def _number(value):
    _check(type(value) in (float, int) and math.isfinite(value))
    return value


def _close(value, expected):
    _check(abs(_number(value) - expected) <= max(1e-10, 8 * math.ulp(expected)))


def _ranks(proof):
    pids = proof["serving_pids_by_rank"]
    _check(
        set(pids) == {"0", "1", "2", "3"}
        and len(set(pids.values())) == 4
        and all(type(pid) is int and pid > 0 for pid in pids.values())
    )
    return set(pids.values())


def _coverage(stage, diag):
    positions = diag["prior_position_coverage_audit"]
    target = list(range(3264, 5761, 64))
    _same(
        positions,
        prior_offsets=target[:16],
        target_offsets=target,
        prior_equals_first16=True,
        later24_missing_byte_coverage=True,
    )
    _same(
        diag["next_qualification_coverage"],
        requests=40,
        concurrency=16,
        input_tokens=32768,
        output_tokens=64,
        required_four_rank64_layer_receipts=10240,
    )
    prior = stage["pairs"][0]["prior_byte_proof"]
    _same(
        prior,
        scope="provided_runtime_receipts",
        verified=True,
        source_sha256=stage["source_sha256"],
        model_config_sha256=stage["model_config_sha256"],
        physical_npus=stage["physical_npus"],
        directory=positions["prior_qualification"],
        layers=64,
        rows=16 * 64 * 4,
    )
    _check(len(set(prior["requests"])) == len(prior["requests"]) == 16)
    owners = _ranks(prior)
    for pair in stage["pairs"]:
        _check(pair["prior_byte_proof"] == prior)
        timing = pair["timing_route_proof"]
        _same(
            timing,
            scope="actual_timing_hit_routes_after_separate_byte_qualification",
            verified=True,
            rows=40 * 4,
        )
        _check(owners.isdisjoint(_ranks(timing)))
    return dict(
        candidate_rank_hit_routes=stage["candidate_rank_hit_routes"],
        prior_receipt_sha256=_sha(prior["receipt_sha256"]),
        prior_layer_receipts=prior["rows"],
        prior_positions=16,
        target_positions=40,
        missing_positions=24,
        full_byte_coverage=False,
        proposed_layer_receipts=10240,
        qualification_completed_for_all_positions=False,
    )


def _arm(pair, row, name, seen):
    summary = pair["arms"][name]
    _same(summary, requests=40, output_tokens=40960, all_apc_3072=True, all_sse_completed=True)
    identity = _sha(summary["rows_sha256"])
    data = row["arms"][name]
    _check(identity == data["rows_sha256"] and identity not in seen)
    seen.add(identity)
    hot = pair["hot"][name]
    _same(hot, requests=40, output_tokens=40960)
    _check(all(_number(hot[k]) > 0 for k in METRICS))
    wall = hot["wall_s"]
    _close(wall * hot["output_tokens_per_second"], 40960)
    _check(hot["p95_e2e_ms"] <= wall * 1000)
    cohorts = data["cohorts"]
    _check(len(cohorts) == 3)
    first = _number(data["first_request_ttft_ms"])
    sanitized = []
    previous = -1
    for c, (start, stop) in zip(cohorts, ((0, 15), (16, 31), (32, 39))):
        _same(c, ordinals=[start, stop], count=stop - start + 1)
        submit = _number(c["first_submit_relative_s"])
        done = _number(c["last_done_relative_s"])
        _check(previous < submit < done <= wall and (submit == 0) == (start == 0))
        previous = submit
        _check(
            all(_number(c[k]) > 0 for k in MEANS)
            and c["mean_ttft_ms"] + 1023 * c["mean_tpot_ms"]
            <= c["mean_e2e_ms"]
            <= 1000 * (done - submit)
        )
        sanitized.append(
            {
                k: c[k]
                for k in (
                    "ordinals",
                    "count",
                    *MEANS,
                    "first_submit_relative_s",
                    "last_done_relative_s",
                )
            }
        )
    _check(0 < first <= 1000 * cohorts[0]["last_done_relative_s"])
    _close(max(c["last_done_relative_s"] for c in cohorts), wall)
    for k in MEANS:
        _close(sum(c["count"] * c[k] for c in cohorts) / 40, hot[k])
    return dict(
        requests=40,
        output_tokens=40960,
        **{k: hot[k] for k in METRICS},
        first_request_ttft_ms=first,
        cohorts=sanitized,
        rows_sha256=identity,
    )


def _summarize(stage, diag):
    _same(
        stage,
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
    )
    _same(
        diag,
        no_first_pair_discarded=True,
        scope="post-run arrival/shape structure, not compiler or kernel root-cause proof",
    )
    _same(diag["analysis"], scope="post-run_request_timing_structure_not_kernel_root_cause")
    cards = stage["physical_npus"]
    _check(len(cards) == len(set(cards)) == 4 and all(type(x) is int and x >= 0 for x in cards))
    arrivals = diag["analysis"]["pairs"]
    _check(len(stage["pairs"]) == len(arrivals) == len(stage["throughput_gain_pct_by_pair"]) == 3)
    coverage = _coverage(stage, diag)
    manifest = _sha(stage["pairs"][0]["manifest_sha256"])
    seen, pairs = set(), []
    for i, (pair, row) in enumerate(zip(stage["pairs"], arrivals)):
        _same(pair, pair=i, manifest_sha256=manifest)
        _same(
            row,
            pair=i,
            candidate_position_count=40,
            candidate_positions=diag["prior_position_coverage_audit"]["target_offsets"],
        )
        _check(set(pair["arms"]) == set(pair["hot"]) == set(row["arms"]) == set(ARMS))
        a, b = (_arm(pair, row, name, seen) for name in ARMS)
        delta = {k: 100 * (b[k] / a[k] - 1) for k in METRICS}
        _close(stage["throughput_gain_pct_by_pair"][i], delta["output_tokens_per_second"])
        pairs.append(
            dict(
                pair=i,
                native=a,
                candidate=b,
                delta_pct=delta,
                timed_card_seconds=4 * (a["wall_s"] + b["wall_s"]),
            )
        )
    gains = [p["delta_pct"]["output_tokens_per_second"] for p in pairs]
    _check(gains[0] < 0 < min(gains[1:]))
    sums = {arm: math.fsum(p[arm]["wall_s"] for p in pairs) for arm in ARMS}
    pooled = 100 * (sums["native"] / sums["candidate"] - 1)
    _close(stage["mean_pair_gain_pct"], mean(gains))
    _close(stage["pooled_wall_gain_pct"], pooled)
    risk, _ = compare(
        *([(p[arm]["output_tokens"], p[arm]["wall_s"]) for p in pairs] for arm in ARMS)
    )
    _close(pooled, 100 * (risk["pooled_ratio"] - 1))
    return dict(
        schema="switch-apc-history/v1",
        throughput=risk,
        pairs=pairs,
        coverage=coverage,
        manifest_sha256=manifest,
        source_sha256=_sha(stage["source_sha256"]),
        model_config_sha256=_sha(stage["model_config_sha256"]),
        audit_sha256=_sha(stage["post_run_independent_audit_sha256"]),
        arrival_sha256=_sha(diag["raw_analysis_sha256"]),
        workload=dict(
            input_tokens=32768,
            output_tokens=1024,
            requests_per_arm_per_pair=40,
            concurrency=16,
            native_apc_tokens_per_request=3072,
            cards=4,
        ),
        mean_pair_gain_pct=mean(gains),
        pooled_wall_gain_pct=pooled,
        timed_card_seconds=math.fsum(p["timed_card_seconds"] for p in pairs),
        cost_scope="hot_windows_only",
        all_three_pairs_positive=False,
        quality_deferred=True,
        historical_summary_only=True,
        per_request_verified=False,
        p95_recomputed=False,
        kernel_attribution=False,
        performance_evidence=False,
        service_training=False,
        query_rewrite_measured=False,
        deployment_permitted=False,
        device_requested=False,
    )


def _identity(stage, experiment, index):
    """Bind the target stage only. Other campaigns in the same file have different clocks."""
    _same(experiment, id="exp-20261209-hypic-independent-tp4", evidence_index=INDEX)
    _same(
        experiment["model"],
        name="Qwen3.6 BF16 27B",
        layers=64,
        gdn_layers=48,
        fa_layers=16,
        config_sha256=_sha(stage["model_config_sha256"]),
    )
    _same(
        experiment["hardware"],
        tensor_parallel=4,
        device="Ascend 910B4 32GiB",
        physical_npus=stage["physical_npus"],
    )
    _same(experiment["source"], core_sha256=_sha(stage["source_sha256"]))
    _same(experiment["protocol"], manifest_sha256=stage["pairs"][0]["manifest_sha256"])
    _same(
        experiment["protocol"]["final_target"],
        input_tokens=32768,
        output_tokens=1024,
        requests=40,
        concurrency=16,
        pairs=3,
    )
    _same(
        experiment["next_qualification_coverage"],
        requests=40,
        concurrency=16,
        output_tokens=64,
        receipt_rows=10240,
    )
    _same(index, schema="hypic-stage-evidence/v1", core_sha256=stage["source_sha256"])

    def find(name):
        hits = [item for item in index["stages"] if item.get("name") == name]
        _check(len(hits) == 1)
        return hits[0]

    target = find("C16 40-request fixed1024 three pairs")
    _same(
        target,
        curated_summary="TARGET_1024_STAGE.json",
        source_sha256=stage["source_sha256"],
        directory=stage["directory"],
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
        all_pairs_retained=True,
        no_final_quality_launched=True,
        no_result_claim=False,
        actual_sse_completed=stage["requests"],
        actual_rank_routes=stage["candidate_rank_hit_routes"],
        throughput_gain_pct_by_pair=stage["throughput_gain_pct_by_pair"],
        mean_pair_gain_pct=stage["mean_pair_gain_pct"],
        pooled_wall_gain_pct=stage["pooled_wall_gain_pct"],
    )
    _same(
        find("C16 40-request fixed1024 final independent audit"),
        summary="TARGET_1024_STAGE.json",
        directory=stage["directory"],
        decision=stage["decision"],
        all_three_pairs_retained=True,
        audit_sha256=stage["post_run_independent_audit_sha256"],
    )
    _same(
        find("target1024 request timing structure"),
        summary="TARGET_1024_ARRIVAL_DIAGNOSTIC.json",
        actual_positions=40,
        prior_qualification_requests=16,
        next_qualification_requests=40,
        not_a_kernel_root_cause_claim=True,
    )
    return dict(
        layers=64,
        gdn_layers=48,
        fa_layers=16,
        device_gib=32,
        image_config_sha256=_sha(experiment["source"]["image_config_sha256"]),
        framework_version=None,
        stage=target["name"],
        batch_token_budget=30000,
        gpu_memory_utilization=0.9,
        graph_mode="eager",
        native_prefix_cache=True,
    )


def audit(root=ROOT):
    """Read four fixed data blobs, never execute a historical program."""
    try:
        stage = _blob(root, STAGE)
        report = _summarize(stage, _blob(root, ARRIVAL))
        identity = _identity(stage, _blob(root, EXPERIMENT), _blob(root, INDEX))
        return dict(
            report,
            model="Qwen3.6-27B",
            dtype="BF16",
            soc="Ascend910B4",
            tp=4,
            identity=identity,
            commit=COMMIT,
            blob_sha256=PINS.copy(),
        )
    except (TypeError, KeyError, IndexError, ArithmeticError) as exc:
        raise ValueError("incomplete native APC history") from exc


if __name__ == "__main__":
    try:
        json.dump(audit(), sys.stdout, sort_keys=True, allow_nan=False, indent=2)
        print()
    except HistoryUnavailable as exc:
        raise SystemExit(str(exc)) from None
    except (OSError, ValueError):
        raise SystemExit("Cannot verify pinned APC summaries offline.") from None
