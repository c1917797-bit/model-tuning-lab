"""Observe real 3->4 and 15->16 native graph inputs on admitted 64-layer TP4.

No HYPIC tags, warm capsules or hot paths are sent. This establishes native
padding ABI and actual replay, not HYPIC state handoff or E2E performance.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
from threading import Barrier
from types import SimpleNamespace


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def audit(worker_root, batch_root, expected_source, expected_observer):
    from vllm_hypic_plugin import NATIVE_GRAPH_SHA256

    needed = {(3, 4), (15, 16)}
    evidence, pids = [], set()
    for rank in range(4):
        worker = json.loads((worker_root / f"worker-{rank}.json").read_bytes())
        if (worker["rank"] != rank or worker["physical_npu"] != rank + 2
                or worker["source_sha256"] != expected_source
                or len(worker["gdn_layers"]) != 48 or len(worker["fa_layers"]) != 16):
            raise RuntimeError("native diagnostic did not load the expected complete TP4 worker")
        if worker["serving_pid"] in pids:
            raise RuntimeError("native diagnostic ranks do not belong to four distinct worker PIDs")
        pids.add(worker["serving_pid"])
        batches = read_lines(batch_root / f"batch-{rank}.jsonl")
        replays = read_lines(worker_root / f"graph-replays-{rank}.jsonl")
        observed = set()
        for replay in replays:
            shape = replay["actual_rows"], replay["padded_rows"]
            if shape not in needed:
                continue
            if (replay["event"] != "native_aclgraph_replay" or replay["request_role"] != "native"
                    or replay["runtime_mode"] != "FULL" or replay["graph_id"] <= 0
                    or replay["native_graph_sha256"] != NATIVE_GRAPH_SHA256
                    or replay["rank"] != rank or replay["physical_npu"] != rank + 2
                    or replay["serving_pid"] != worker["serving_pid"]
                    or replay["source_sha256"] != expected_source
                    or replay["entry_output_ptr"] == 0
                    or replay["entry_output_ptr"] != replay["returned_output_ptr"]):
                raise RuntimeError("native replay provenance or returned graph storage differs")
            ids = set(replay["request_ids"])
            if len(ids) != shape[0] or len(ids) != len(replay["request_ids"]):
                raise RuntimeError("native graph replay contains missing or duplicated real requests")
            matches = [row for row in batches if set(row["scheduled_tokens"]) == ids
                       and row["forward_rows"] == shape[1]
                       and all(n == 1 for n in row["scheduled_tokens"].values())
                       and all(value["runner_computed"] >= value["prompt_tokens"]
                               for value in row["resident"].values())]
            if not matches:
                raise RuntimeError("actual graph replay lacks matching real decode metadata")
            row = matches[0]
            if (row["rank"] != rank or row["serving_pid"] != worker["serving_pid"]
                    or row["observer_sha256"] != expected_observer
                    or sorted(value["batch_index"] for value in row["resident"].values())
                    != list(range(shape[0]))):
                raise RuntimeError("native graph metadata real-row identity differs")
            observed.add(shape)
            selected = ("num_actual_tokens", "num_prefills", "num_prefill_tokens", "num_decodes",
                        "num_decode_tokens", "num_spec_decodes", "num_spec_decode_tokens",
                        "query_start_loc", "non_spec_query_start_loc", "non_spec_state_indices_tensor",
                        "seq_lens", "slot_mapping", "spec_sequence_masks")
            evidence.append({"rank": rank, "physical_npu": rank + 2,
                             "serving_pid": worker["serving_pid"], "actual_rows": shape[0],
                             "padded_rows": shape[1], "request_ids": replay["request_ids"],
                             "native_graph_sha256": replay["native_graph_sha256"],
                             "returned_graph_storage_bound": True,
                             "metadata": {name: {key: value for key, value in item.items() if key in selected}
                                          for name, item in row["metadata"].items()}})
        if observed != needed:
            raise RuntimeError(f"rank{rank} missing actual native graph padding shapes: {needed - observed}")
    for pattern in ("hit-*.jsonl", "warm-*.jsonl"):
        if list(worker_root.glob(pattern)):
            raise RuntimeError("native-only diagnostic unexpectedly entered a HYPIC cache path")
    return {"scope": "native_graph_padding_ABI_only_no_HYPIC_handoff_or_E2E_claim",
            "native_replay_and_metadata_join": True, "four_ranks": True,
            "requested_shapes": sorted(needed), "records": evidence,
            "hypic_state_handoff_qualified": False, "task_accuracy_run": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--window", type=Path, required=True)
    args = parser.parse_args()
    window = args.window.resolve(strict=True)
    value = os.environ.get("QWEN_RUN_EVIDENCE")
    if not value:
        parser.error("existing MAIN TP4 owner is required")
    out = Path(value).resolve(strict=True)
    if out == window or not out.is_relative_to(window):
        parser.error("diagnostic evidence must belong to the authorized MAIN window")
    sys.path.insert(0, str(args.source.resolve(strict=True)))
    from run_vllm_hypic_activation import launch, await_ready, client, terminate, new_json
    from vllm_hypic_plugin import source_hash

    if source_hash() != args.source_sha256:
        raise RuntimeError("native diagnostic source differs from the frozen candidate")
    observer_sha = hashlib.sha256((args.source / "vllm_batch_probe.py").read_bytes()).hexdigest()
    upstream = {
        "vllm-ascend/vllm_ascend/attention/attention_v1.py":
            "80005aba42bcf61247cc0d91502a0f1338194a4b38dd82bc521f6d3c84958390",
        "vllm-ascend/vllm_ascend/ops/gdn_attn_builder.py":
            "42cc0284b57193112b8a8ad19704aa3401f02294f0c36333c307d748f462fe16",
    }
    framework = args.runtime / "exact-image-bundle/rootfs/vllm-workspace"
    if any(hashlib.sha256((framework / name).read_bytes()).hexdigest() != identity
           for name, identity in upstream.items()):
        raise RuntimeError("native padding builder ABI differs from the inspected frozen source")
    profile = SimpleNamespace(
        runtime=args.runtime.resolve(strict=True), model=(args.runtime / "model").resolve(strict=True),
        worker_concurrency=16, batch_probe=False, batch_worker=True, max_num_batched_tokens=30000,
        max_model_len=34816, gpu_memory_utilization=0.9, native_decode_graphs=True,
        fuse_mixed_fa=False, native_prefix_cache=True, screen_manifest=None,
        max_cached_segment_tokens=16384, max_capsules=1, capsule_cache_mib=1536,
        activation_proof=None, quality_activation_proof=None, observe_batches=True, phase_profile=False,
    )
    workers = out / "workers"
    workers.mkdir()
    new_json(out / "native-probe-identity.json", {
        "scope": "native_only_no_HYPIC_request_tags", "source_sha256": source_hash(),
        "probe_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "observer_sha256": observer_sha, "native_padding_builders_sha256": upstream,
        "requested_shapes": [[3, 4], [15, 16]], "output_tokens_per_request": 32,
        "async_scheduling": False, "fused_mixed_fa": False,
    })

    def stop(signum, _frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    server, url = launch(profile, out, workers)
    try:
        await_ready(server, url, 450)
        for count in (3, 15):
            ready = Barrier(count)

            def request(index):
                ready.wait(timeout=30)
                # Deliberately distinct native prompts; no vllm_xargs or
                # HYPIC capsules. Fixed output length exposes pure decode.
                ids = [1000 + index + 100 * count] * 256
                return client(url, ids, f"native-graph-shape-{count}-{index}",
                              output=32, ignore_eos=True)

            with ThreadPoolExecutor(max_workers=count) as pool:
                responses = list(pool.map(request, range(count)))
            if any(len(row["token_ids"]) != 32 for row in responses):
                raise RuntimeError("native metadata diagnostic did not finish its fixed-length completions")
            new_json(out / f"native-phase-{count}-completion-counts.json",
                     {"requests": count, "output_tokens": sum(len(row["token_ids"]) for row in responses)})
        report = audit(workers, out / "batch-contract", args.source_sha256, observer_sha)
        new_json(out / "native-graph-padding-observation.json", report)
        print(json.dumps({key: value for key, value in report.items() if key != "records"}), flush=True)
    finally:
        terminate(server)


if __name__ == "__main__":
    main()
