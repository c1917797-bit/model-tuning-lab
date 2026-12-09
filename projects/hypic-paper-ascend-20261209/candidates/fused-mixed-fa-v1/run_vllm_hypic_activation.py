"""Own a short TP4 server run and independently verify shifted cache activation."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request

from ascend_prefill_plan import segment_digest
from vllm_hypic_plugin import source_hash


MODEL_NAME = "qwen36-27b"
UPSTREAM = {
    "runner": "94d75dbeb5d23ab5b383cdc69114167392b967994bb21342cf748b733ba9a968",
    "worker": "c392da56095b255d47fe5ad7ffdfbedd269fe69851690e89a8d2ed44c073f6c3",
    "gdn": "d6ec29919268178f5bf6e70e689c1d273d04b1cb1d84dc94efa7bbbc35490816",
}


def new_json(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, indent=2)


def runtime_profile(args):
    return {
        "worker_concurrency": 4 if args.batch_probe else args.worker_concurrency if args.batch_worker else 1,
        "batch_worker": args.batch_worker,
        "max_num_batched_tokens": args.max_num_batched_tokens or (
            29400 if args.batch_probe or (args.batch_worker and args.screen_manifest) else args.max_model_len),
        "max_model_len": args.max_model_len, "gpu_memory_utilization": args.gpu_memory_utilization,
        "native_decode_graphs": args.native_decode_graphs,
        "fuse_mixed_fa": getattr(args, "fuse_mixed_fa", False),
        "native_prefix_cache": bool(args.screen_manifest) if args.native_prefix_cache is None else args.native_prefix_cache,
        "max_cached_segment_tokens": args.max_cached_segment_tokens, "max_capsules": args.max_capsules,
        "capsule_cache_bytes": args.capsule_cache_mib * 1024**2,
    }


def qualified_task_source(args, directory):
    from validate_tp4_hypic import verify_activation

    previous = json.loads((directory / "screen-activation.json").read_bytes())
    summary = json.loads((directory / "screen-comparison.json").read_bytes())
    worker = json.loads((directory / "worker_config.json").read_bytes())
    if (directory / "exit_code").read_text().strip() != "0":
        raise RuntimeError("task source qualification did not finish successfully")
    if previous.get("source_sha256") != source_hash():
        raise RuntimeError("task source differs from its byte qualification")
    if any(summary["protocol"].get(key) != value for key, value in runtime_profile(args).items()):
        raise RuntimeError("task runtime differs from its byte qualification")
    expected = {"physical_npus": [2, 3, 4, 5], "upstream": UPSTREAM, "qualify": True,
                "model_revision": "c53c4820996523bb6413f1002e24c5dfb0bad548",
                "model_config_sha256": sha256((args.model / "config.json").read_bytes()).hexdigest(),
                "tokenizer_sha256": sha256((args.model / "tokenizer.json").read_bytes()).hexdigest(),
                "image_sha256": sha256((args.runtime / "image-config.json").read_bytes()).hexdigest()}
    if any(worker.get(key) != value for key, value in expected.items()):
        raise RuntimeError("task model, tokenizer, runtime image or native source differs from qualification")
    proof = verify_activation(previous, directory / "screen-receipts.jsonl", args.model / "config.json")
    if not proof["verified"] or proof.get("layers") != 64:
        raise RuntimeError("task source lacks complete four-rank64-layer byte qualification")
    if args.native_decode_graphs:
        from validate_tp4_hypic import verify_native_graph_replays

        graph = verify_native_graph_replays(directory / "workers", source_hash(), require_native=True)
        if not graph["verified"]:
            raise RuntimeError("task graph mode lacks a qualified real native replay")
    return {"directory": str(directory), **proof}


def verify_task_activation(args, activation, merged, config, worker_root):
    from validate_tp4_hypic import verify_activation, verify_hit_routes

    raw_config = config.read_bytes()
    text_config = json.loads(raw_config).get("text_config", json.loads(raw_config))
    kinds = ["gdn" if kind == "linear_attention" else "fa" for kind in text_config["layer_types"]]
    if (activation.get("source_sha256") != source_hash()
            or activation.get("model_config_sha256") != sha256(raw_config).hexdigest()
            or len(kinds) != 64 or activation.get("layer_kinds") != kinds):
        return {"verified": False, "reason": "task activation differs from the actual source or64-layer checkpoint"}
    if args.quality_activation_proof:
        proof = verify_hit_routes(activation, worker_root)
    else:
        proof = verify_activation(activation, merged, config)
    if proof["verified"]:
        workers = [json.loads((worker_root / f"worker-{rank}.json").read_bytes()) for rank in range(4)]
        actual = {rank: row["serving_pid"] for rank, row in enumerate(workers)}
        if (proof["serving_pids_by_rank"] != actual
                or any(row["rank"] != rank or row["physical_npu"] != rank + 2
                       or row["source_sha256"] != source_hash() for rank, row in enumerate(workers))):
            return {"verified": False, "reason": "task routes do not belong to the current four workers"}
        if args.quality_activation_proof:
            proof["scope"] = "all_scored_requests_real_four_rank64_layer_hits_after_same_runtime_byte_qualification"
            proof["byte_qualification"] = args.correctness_proof
    return proof


def client(url, ids, probe, extra=None, output=8, require_tokens=True, ignore_eos=False):
    body = {"model": MODEL_NAME, "prompt": ids, "temperature": 0.0, "max_tokens": output,
            "return_token_ids": True, "stream": False, "ignore_eos": ignore_eos}
    if extra is not None:
        body["vllm_xargs"] = {**extra, "hypic_probe_id": probe}
    request = urllib.request.Request(url + "/v1/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json", "X-Request-Id": probe})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            result = json.load(response)
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"request {probe} failed: {error.read().decode()}") from error
    response = result["choices"][0]
    if ((require_tokens and not response["token_ids"]) or result["usage"]["prompt_tokens"] != len(ids)
            or response["finish_reason"] not in ("stop", "length")):
        raise RuntimeError(f"incomplete token-ID completion for {probe}")
    details = result["usage"].get("prompt_tokens_details")
    response["cached_prompt_tokens"] = details.get("cached_tokens") if isinstance(details, dict) else None
    return response


def launch(args, out, worker_root):
    src = Path(__file__).resolve().parent
    profile = runtime_profile(args)
    dist = out / "plugin" / "hypic_paper_ascend-0.1.dist-info"
    dist.mkdir(mode=0o700, parents=True)
    (dist / "entry_points.txt").write_text(
        "[vllm.general_plugins]\nhypic_paper_ascend = vllm_hypic_plugin:register\n"
        + ("hypic_batch_probe = vllm_batch_probe:register\n" if args.batch_probe or args.observe_batches else "")
        + ("hypic_phase_profile = vllm_phase_profile:register\n" if args.phase_profile else ""), encoding="utf-8")
    (dist / "METADATA").write_text("Name: hypic-paper-ascend\nVersion: 0.1\n", encoding="utf-8")
    config = out / "worker_config.json"
    new_json(config, {
        "physical_npus": [2, 3, 4, 5], "receipt_root": str(worker_root), "upstream": UPSTREAM,
        "model_revision": "c53c4820996523bb6413f1002e24c5dfb0bad548",
        "model_config_sha256": sha256((args.model / "config.json").read_bytes()).hexdigest(),
        "tokenizer_sha256": sha256((args.model / "tokenizer.json").read_bytes()).hexdigest(),
        "image_sha256": sha256((args.runtime / "image-config.json").read_bytes()).hexdigest(),
        "qualify": args.activation_proof is None and args.quality_activation_proof is None,
        "max_segment_tokens": args.max_cached_segment_tokens,
        "allow_native_prefix": profile["native_prefix_cache"],
        "enable_batch": args.batch_worker,
        "native_decode_graphs": args.native_decode_graphs,
        "fuse_mixed_fa": args.fuse_mixed_fa,
        "max_capsules": args.max_capsules, "capsule_cache_bytes": profile["capsule_cache_bytes"],
    })
    with socket.socket() as reserve:
        reserve.bind(("127.0.0.1", 0))
        port = reserve.getsockname()[1]
    env = dict(os.environ, HCCL_DETERMINISTIC="true", VLLM_WORKER_MULTIPROC_METHOD="spawn",
               TORCH_DEVICE_BACKEND_AUTOLOAD="0", VLLM_USE_V2_MODEL_RUNNER="0", HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", VLLM_DISABLE_REQUEST_ID_RANDOMIZATION="1",
               VLLM_PLUGINS="ascend,ascend_kv_connector,ascend_model_loader,ascend_service_profiling,ascend_model,hypic_paper_ascend",
               HYPIC_WORKER_CONFIG=str(config), PYTHONPATH=os.pathsep.join((str(src), str(dist.parent))))
    if profile["native_prefix_cache"]:
        env["VLLM_SERVER_DEV_MODE"] = "1"  # loopback only, fresh cache between the two arms
    if args.batch_probe or args.observe_batches:
        env["HYPIC_BATCH_PROBE_ROOT"] = str(out / "batch-contract")
        env["VLLM_PLUGINS"] += ",hypic_batch_probe"
    if args.phase_profile:
        env["HYPIC_PHASE_PROFILE_ROOT"] = str(out / "phase-profile")
        env["VLLM_PLUGINS"] += ",hypic_phase_profile"
    args.effective_batch_tokens = profile["max_num_batched_tokens"]
    command = [
        str(args.runtime / "exact-image-python-canonical-v1"), "-m", "vllm.entrypoints.openai.api_server",
        "--host", "127.0.0.1", "--port", str(port), "--model", str(args.model),
        "--served-model-name", MODEL_NAME, "--dtype", "bfloat16", "--tensor-parallel-size", "4",
        "--max-model-len", str(args.max_model_len), "--max-num-batched-tokens",
        str(args.effective_batch_tokens),
        "--max-num-seqs", str(profile["worker_concurrency"]),
        "--gpu-memory-utilization", str(args.gpu_memory_utilization), "--enforce-eager", "--no-async-scheduling",
        "--mamba-ssm-cache-dtype", "float32",
        "--limit-mm-per-prompt", '{"image":0,"video":0}', "--seed", "0", "--generation-config", "auto",
    ]
    if args.native_decode_graphs:
        command.remove("--enforce-eager")
        command += ["--compilation-config", json.dumps({
            "mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [n for n in (1, 2, 4, 8, 16) if n <= profile["worker_concurrency"]],
            "pass_config": {"enable_sp": False},
        })]
    # The pinned shared Ascend pools require K-page bytes == SSM-state bytes.
    # Its FP32 SSM implies 1536 tokens; retain native tail prefill scheduling.
    command += (["--enable-prefix-caching", "--mamba-cache-mode", "align", "--block-size", "1536",
                 "--enable-chunked-prefill", "--enable-prompt-tokens-details"] if profile["native_prefix_cache"]
                else ["--no-enable-prefix-caching", "--mamba-cache-mode", "none"])
    new_json(out / "activation_launch.json", {"argv": command, "source_sha256": source_hash(),
                                             "launcher_sha256": sha256(Path(__file__).read_bytes()).hexdigest()})
    with ((out / "server.stdout").open("xb") as stdout,
          (out / "server.stderr").open("xb") as stderr):
        server = subprocess.Popen(command, env=env, stdout=stdout, stderr=stderr, start_new_session=True)
    return server, f"http://127.0.0.1:{port}"


def await_ready(server, url, seconds):
    finish = time.monotonic() + seconds
    while server.poll() is None and time.monotonic() < finish:
        try:
            with urllib.request.urlopen(url + "/health", timeout=1) as response:
                if response.status == 200:
                    return
        except (OSError, urllib.error.URLError):
            time.sleep(1)
    raise RuntimeError(f"native TP4 server did not become ready, exit={server.poll()}")


def terminate(server):
    try:
        os.killpg(server.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        server.wait(timeout=20)
    except subprocess.TimeoutExpired:
        os.killpg(server.pid, signal.SIGKILL)
        server.wait(timeout=10)


def short_fixture(model, concurrent):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    encode = lambda x: tokenizer.encode(x, add_special_tokens=False)
    document = encode("The Atlas warehouse stores cedar crates in room seven. " * 16)
    query = encode("Question: Which room stores cedar crates? Answer with the room number only.\nAnswer:")
    prefixes = [
        encode("Use the warehouse inventory to answer.\n"),
        encode("Inventory audit protocol. Read the following record and answer from it.\n"),
    ]
    if concurrent:
        extra = encode("Additional inventory audit context.\n")
        if not extra:
            raise RuntimeError("empty placement extension")
        base = prefixes[-1]
        prefixes += [base + extra * n for n in (1, 2)]
    if len({len(lead) for lead in prefixes}) != len(prefixes) or not 8 < len(document) <= 1024:
        raise RuntimeError("invalid short qualification offsets or segment length")
    return {"document": document, "query": query, "prefixes": prefixes}


def exercise(model, out, worker_root, url, *, concurrent=False, fixture=None):
    fixture = fixture or short_fixture(model, concurrent)
    document, query, prefixes = fixture["document"], fixture["query"], fixture["prefixes"]
    warm = client(url, document, "hypic-isolated-warm",
                  {"hypic_mode": "warm", "hypic_segment_start": 0, "hypic_segment_length": len(document)}, 1)
    new_json(out / "warm-response.json", warm)
    warm_paths = list(worker_root.glob("warm-*.jsonl"))
    if len(warm_paths) != 4 or any(not path.read_text().strip() for path in warm_paths):
        raise RuntimeError("isolated HTTP prefill failed to materialize all four native capsules")
    requests, comparisons = [], []
    if len({len(lead) for lead in prefixes}) != len(prefixes):
        raise RuntimeError("shifted probes need distinct logical positions")
    def request(index, candidate):
        lead = prefixes[index]
        ids = lead + document + query
        extra = {"hypic_mode": "hit", "hypic_segment_start": len(lead), "hypic_segment_length": len(document)}
        return client(url, ids, f"hypic-shift-{index}" if candidate else f"native-shift-{index}",
                      extra if candidate else None, output=8, ignore_eos=concurrent)

    if concurrent:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=4) as pool:
            baselines = list(pool.map(lambda index: request(index, False), range(len(prefixes))))
            candidates = list(pool.map(lambda index: request(index, True), range(len(prefixes))))
    else:
        baselines, candidates = [], []
        for index in range(len(prefixes)):
            baselines.append(request(index, False))
            candidates.append(request(index, True))
    for index, lead in enumerate(prefixes):
        if not lead:
            raise RuntimeError("shifted probes need distinct logical positions")
        probe = f"hypic-shift-{index}"
        ids = lead + document + query
        baseline, candidate = baselines[index], candidates[index]
        requests.append({"request_id": probe, "segment_sha256": segment_digest(document),
                         "segment_start": len(lead), "segment_length": len(document), "seam_width": 8,
                         "prompt_tokens": len(ids),
                         "native_prefix_tokens": candidate["cached_prompt_tokens"]
                         if candidate["cached_prompt_tokens"] is not None else 0})
        comparisons.append({"request_id": probe, "native": baseline, "candidate": candidate,
                            "exact_stream": baseline["token_ids"] == candidate["token_ids"]})

    model_config = model / "config.json"
    topology = json.loads(model_config.read_bytes())["text_config"]["layer_types"]
    manifest = out / "activation.json"
    new_json(out / "completion-comparisons.json", comparisons)
    if concurrent:
        hit_rows = [json.loads(line) for path in worker_root.glob("hit-*.jsonl")
                    for line in path.read_text().splitlines()]
        if any(not any(row["rank"] == rank and row.get("input_batch_requests", 0) > 1 for row in hit_rows)
               for rank in range(4)):
            raise RuntimeError("concurrent qualification did not actually exercise a mixed compact batch on every rank")
    new_json(manifest, {"schema": "hypic-activation/v1", "source_sha256": source_hash(),
                        "physical_npus": [2, 3, 4, 5], "model_config_sha256": sha256(model_config.read_bytes()).hexdigest(),
                        "layer_kinds": ["gdn" if kind == "linear_attention" else "fa" for kind in topology],
                        "requests": requests})
    merged = out / "receipts.jsonl"
    with merged.open("x", encoding="utf-8") as target:
        for path in sorted(worker_root.glob("rank-*.jsonl")):
            target.write(path.read_text(encoding="utf-8"))
    return manifest, merged, model_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--startup-seconds", type=int, default=300)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--quality-manifest", type=Path)
    parser.add_argument("--screen-manifest", type=Path, help="first 32K matched hot pair, with native prefix caching")
    parser.add_argument("--activation-proof", type=Path,
                        help="qualified screen directory for a same-source timing run without full cache hashing")
    parser.add_argument("--quality-activation-proof", type=Path,
                        help="same-core and same-runtime byte qualification for complete task scoring with real hit receipts")
    parser.add_argument("--screen-repeats", type=int, default=1)
    parser.add_argument("--batch-probe", action="store_true", help="observe four real concurrent requests; no speed claim")
    parser.add_argument("--batch-worker", action="store_true", help="enable actual compact mixed-batch worker")
    parser.add_argument("--worker-concurrency", type=int, default=4)
    parser.add_argument("--max-num-batched-tokens", type=int)
    parser.add_argument("--screen-concurrency", type=int, default=1)
    parser.add_argument("--screen-requests", type=int, default=2)
    parser.add_argument("--screen-output-tokens", type=int, default=64)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    parser.add_argument("--observe-batches", action="store_true", help="record prepared metadata in a correctness run")
    parser.add_argument("--phase-profile", action="store_true", help="instrument CPU phases; not an uninstrumented timing run")
    parser.add_argument("--native-decode-graphs", action="store_true", help="native decode-only graphs; prefill remains eager")
    parser.add_argument("--fuse-mixed-fa", action="store_true", help="one native FIA call for all compact frame query spans")
    parser.add_argument("--native-prefix-cache", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--max-cached-segment-tokens", type=int, default=16384)
    parser.add_argument("--max-capsules", type=int, default=1)
    parser.add_argument("--capsule-cache-mib", type=int, default=1536)
    parser.add_argument("--quality-concurrency", type=int, default=1)
    args = parser.parse_args()
    if not 1 <= args.worker_concurrency <= 16:
        parser.error("worker concurrency must be between one and sixteen")
    if not 0.5 <= args.gpu_memory_utilization <= 0.9:
        parser.error("this bounded launcher supports memory utilization from 0.5 to 0.9")
    if (not 1 <= args.screen_concurrency <= 16 or not 2 <= args.screen_requests <= 40
            or not 2 <= args.screen_output_tokens <= 1024
            or args.screen_concurrency > (args.worker_concurrency if args.batch_worker else 1)):
        parser.error("screen protocol requires 2-40 requests, 2-1024 outputs and supported worker concurrency")
    if not 1 <= args.screen_repeats <= 3 or (args.screen_repeats > 1 and not args.activation_proof):
        parser.error("repeat one to three timing pairs after same-source qualification")
    if args.batch_probe and (not args.activation_proof or args.screen_repeats != 1):
        parser.error("mixed-batch observation requires the qualified screen source")
    if args.observe_batches and args.activation_proof:
        parser.error("metadata observations are outside the pure-timing protocol")
    if args.phase_profile and (not args.activation_proof or not args.batch_worker or args.observe_batches):
        parser.error("phase profiling needs the separately qualified mixed worker")
    if args.native_decode_graphs and (not args.batch_worker or args.worker_concurrency not in (1, 2, 4, 8, 16)):
        parser.error("native decode graphs require the actual batch worker and power-of-two maximum concurrency")
    if args.fuse_mixed_fa and not args.batch_worker:
        parser.error("fused mixed FA requires the actual compact batch worker")
    if (not 1 <= args.max_capsules <= 16 or not 1 <= args.capsule_cache_mib <= 1536
            or not 9 <= args.max_cached_segment_tokens <= 32768
            or args.max_capsules > 1 and not args.batch_worker
            or not 1 <= args.quality_concurrency <= (args.worker_concurrency if args.batch_worker else 1)
            or args.quality_concurrency > args.max_capsules):
        parser.error("invalid bounded public-cache capacity or task concurrency")
    if args.screen_manifest and (args.native_prefix_cache is False or args.quality_manifest):
        parser.error("the prefix-cache performance screen requires native APC and a separate task run")
    if args.quality_activation_proof and (
            not args.quality_manifest or args.screen_manifest or args.activation_proof
            or args.observe_batches or args.phase_profile or args.batch_probe):
        parser.error("a task activation proof requires a separate uninstrumented quality run")
    if args.screen_manifest:
        from benchmark_http import load_manifest

        payload = args.screen_manifest.read_bytes()
        args.screen_source = json.loads(payload)
        _, _, _, args.screen_cases = load_manifest(payload)
        if (len(args.screen_cases) < args.screen_requests + 1
                or any(len(case.prompt) + args.screen_output_tokens > args.max_model_len
                       for case in args.screen_cases[1:args.screen_requests + 1])):
            raise ValueError("frozen screen request count or output cap exceeds the launch profile")
    if args.activation_proof:
        if not args.screen_manifest:
            parser.error("a timing run needs the same frozen screen manifest")
        from validate_tp4_hypic import verify_activation

        previous = json.loads((args.activation_proof / "screen-activation.json").read_bytes())
        previous_summary = json.loads((args.activation_proof / "screen-comparison.json").read_bytes())
        proof = verify_activation(previous, args.activation_proof / "screen-receipts.jsonl", args.model / "config.json")
        if (not proof["verified"] or previous["source_sha256"] != source_hash()
                or previous_summary["screen_manifest_sha256"] != sha256(payload).hexdigest()):
            raise RuntimeError("timing run lacks a qualified identical worker and frozen workload")
        prior_protocol = previous_summary["protocol"]
        if any(prior_protocol.get(key) != value for key, value in runtime_profile(args).items()):
            raise RuntimeError("timing runtime profile differs from its qualification")
        if args.native_decode_graphs:
            from validate_tp4_hypic import verify_native_graph_replays

            graph_proof = verify_native_graph_replays(args.activation_proof / "workers", source_hash(), require_native=True)
            if not graph_proof["verified"]:
                raise RuntimeError(f"prior graph qualification is invalid: {graph_proof['reason']}")
        args.correctness_proof = {"directory": str(args.activation_proof), **proof}
    if args.quality_activation_proof:
        args.correctness_proof = qualified_task_source(args, args.quality_activation_proof)
    evidence = os.environ.get("QWEN_RUN_EVIDENCE")
    if not evidence:
        parser.error("invoke the four-card qualification under the active MAIN owner")
    out = Path(evidence)
    worker_root = out / "workers"
    if not args.screen_manifest:
        args.short_fixture = short_fixture(args.model, args.batch_worker)
        if any(len(lead) + len(args.short_fixture["document"]) + len(args.short_fixture["query"]) + 8
               > args.max_model_len for lead in args.short_fixture["prefixes"]):
            raise ValueError("short qualification fixture exceeds model context")
        new_json(out / "short-fixture.json", args.short_fixture)
    if args.quality_manifest:
        from validate_tp4_hypic import read_quality

        prepared, _ = read_quality(args.quality_manifest)
        if prepared["model"] != MODEL_NAME:
            raise ValueError("prepared task served model name differs from this endpoint")
        if any(prepared[key] != "c53c4820996523bb6413f1002e24c5dfb0bad548"
               for key in ("model_revision", "tokenizer_revision")):
            raise ValueError("prepared task tokenizer or model revision differs from this checkpoint")
        for name, dataset in prepared["datasets"].items():
            if dataset.get("selected_count") != sum(row["dataset"] == name for row in prepared["cases"]):
                raise ValueError("prepared task count differs from its declared frozen selection")
        if any(len(row["prompt_token_ids"]) + prepared["max_tokens"] > args.max_model_len for row in prepared["cases"]):
            raise ValueError("prepared quality cases exceed the model context")
        if any(row["segment_length"] > args.max_cached_segment_tokens for row in prepared["cases"]):
            raise ValueError("prepared task body exceeds the selected public segment limit")
        available = runtime_profile(args)["max_num_batched_tokens"] - runtime_profile(args)["worker_concurrency"] + 1
        for case in prepared["cases"]:
            first_stage = (len(case["prompt_token_ids"]) if len(case["prompt_token_ids"]) <= available
                           else available // 1536 * 1536)
            if case["segment_start"] + case["segment_length"] >= first_stage:
                raise ValueError("original task body cannot fit the admitted first native prefill; no task was truncated")
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(InterruptedError("MAIN stopped the run")))
    server, url = launch(args, out, worker_root)
    try:
        await_ready(server, url, args.startup_seconds)
        if len(list(worker_root.glob("worker-*.json"))) != 4:
            raise RuntimeError("not all four TP ranks loaded the pinned HYPIC worker")
        if args.screen_manifest:
            if args.batch_probe:
                exercise_batch_probe(args, out, worker_root, url)
            elif args.screen_repeats == 1:
                exercise_performance(args, out, worker_root, url)
            else:
                summaries = []
                for pair in range(args.screen_repeats):
                    args.screen_tag, args.reverse_arms = f"p{pair}-", bool(pair % 2)
                    destination = out / f"pair-{pair}"
                    destination.mkdir()
                    exercise_performance(args, destination, worker_root, url)
                    summaries.append(json.loads((destination / "screen-comparison.json").read_bytes()))
                changes = [100 * (s["hot"]["candidate"]["output_tokens_per_second"]
                                  / s["hot"]["native"]["output_tokens_per_second"] - 1) for s in summaries]
                report = {"scope": (f"{args.screen_repeats} matched 32K/{args.screen_output_tokens}-output pairs, "
                                    f"client concurrency {args.screen_concurrency}, alternating arm order"),
                          "throughput_change_pct_by_pair": changes,
                          "mean_throughput_change_pct": sum(changes) / len(changes),
                          "pairs": summaries}
                new_json(out / "screen-repeated-summary.json", report)
                print(json.dumps(report, indent=2), flush=True)
            graph_run_proof(args, out, worker_root)
            return
        manifest, merged, cfg = exercise(args.model, out, worker_root, url, concurrent=args.batch_worker,
                                         fixture=args.short_fixture)
        verifier = Path(__file__).with_name("validate_tp4_hypic.py")
        if args.quality_activation_proof:
            proof = verify_task_activation(args, json.loads(manifest.read_bytes()), merged, cfg, worker_root)
            if not proof["verified"]:
                raise RuntimeError(f"current short shifted task routes failed: {proof.get('reason')}")
            new_json(out / "activation_independent.json", proof)
        else:
            with (out / "activation_independent.json").open("xb") as independent:
                subprocess.run([os.sys.executable, str(verifier), "activation", str(manifest), str(merged),
                                "--model-config", str(cfg)], stdout=independent, check=True, timeout=30)
        print((out / "activation_independent.json").read_text(), flush=True)
        if args.quality_manifest:
            exercise_quality(args, out, worker_root, url, manifest)
        graph_run_proof(args, out, worker_root)
    finally:
        terminate(server)


def graph_run_proof(args, out, worker_root):
    if not args.native_decode_graphs:
        return
    from validate_tp4_hypic import verify_native_graph_replays

    proof = verify_native_graph_replays(worker_root, source_hash(), require_native=bool(args.screen_manifest))
    new_json(out / "native-graph-replay-proof.json", proof)
    if not proof["verified"]:
        raise RuntimeError(f"served native graph replay is unproven: {proof['reason']}")


def reset_native_prefix(url):
    request = urllib.request.Request(url + "/reset_prefix_cache", data=b"", method="POST")
    with urllib.request.urlopen(request, timeout=30) as response:
        if response.status != 200:
            raise RuntimeError("native prefix reset failed")


def public_cache_records(worker_root):
    records = []
    expected_source = source_hash()
    for rank in range(4):
        path = worker_root / f"warm-{rank}.jsonl"
        if not path.is_file() or not path.stat().st_size:
            return []
        with path.open("rb") as file:
            file.seek(max(0, path.stat().st_size - 8192))
            last = file.read().splitlines()[-1]
        row = json.loads(last)
        info = json.loads((worker_root / f"worker-{rank}.json").read_bytes())
        digests = row.get("cached_digests")
        if (row.get("rank") != rank or row.get("physical_npu") != rank + 2
                or row.get("serving_pid") != info["serving_pid"]
                or row.get("source_sha256") != expected_source
                or info["source_sha256"] != expected_source
                or not isinstance(digests, list) or len(set(digests)) != len(digests)
                or any(not isinstance(key, str) or len(key) != 64 for key in digests)
                or len(digests) > row.get("cache_max_entries", 0)
                or not 0 <= row.get("cache_bytes", -1) <= row.get("cache_max_bytes", -1)):
            raise RuntimeError("public cache observation differs from its actual worker")
        records.append(row)
    return records


def public_cache_digests(worker_root):
    records = public_cache_records(worker_root)
    return set.intersection(*(set(row["cached_digests"]) for row in records)) if records else set()


def warm_public_capsule(url, body, probe, worker_root, *, force=False):
    digest = segment_digest(body)
    if not force and digest in public_cache_digests(worker_root):
        return
    client(url, body, probe,
           {"hypic_mode": "warm", "hypic_segment_start": 0, "hypic_segment_length": len(body)},
           output=1, require_tokens=False)
    deadline = time.monotonic() + 2
    while True:
        records = public_cache_records(worker_root)
        if records and all(row.get("request_id") == probe for row in records):
            if any(row.get("admitted") is not True or row.get("segment_sha256") != digest
                   or row.get("gdn_layers") != 48 or row.get("fa_layers") != 16 for row in records):
                raise RuntimeError("isolated body was not admitted by all four public caches")
            return
        if time.monotonic() >= deadline:
            raise RuntimeError("isolated body lacks complete four-rank publication records")
        time.sleep(0.01)


def quality_blocks(cases, concurrency):
    """Keep every case; separate identical cacheable native prefixes."""
    pending = list(cases)
    while pending:
        block, remaining, prefixes = [], [], set()
        for case in pending:
            ids = case["prompt_token_ids"]
            key = tuple(ids[:1536]) if len(ids) >= 1536 else None
            if len(block) < concurrency and (key is None or key not in prefixes):
                block.append(case)
                if key is not None:
                    prefixes.add(key)
            else:
                remaining.append(case)
        yield block
        pending = remaining


def execute_quality_block(block, concurrency, batch_tokens, request):
    """Keep whole prompts; gate the next prefill while existing decodes overlap."""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    gated = sum(len(case["prompt_token_ids"]) for case in block) > batch_tokens - concurrency + 1
    ready = [Event() for _case in block]
    aborted = Event()

    def run(index):
        if gated and index and not ready[index - 1].wait(timeout=600):
            aborted.set()
            raise RuntimeError("previous task prefill did not produce a token before the bounded wait")
        if aborted.is_set():
            raise RuntimeError("an earlier task failed before this request was admitted")
        try:
            return request(block[index], ready[index].set if gated else None)
        except BaseException:
            aborted.set()
            raise
        finally:
            ready[index].set()

    pool = ThreadPoolExecutor(max_workers=concurrency)
    try:
        results = list(pool.map(run, range(len(block))))
        return results, gated
    except BaseException:
        aborted.set()
        for event in ready:
            event.set()
        raise
    finally:
        pool.shutdown(wait=not aborted.is_set(), cancel_futures=True)


def exercise_quality(args, out, worker_root, url, activation_path):
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace
    from validate_tp4_hypic import completion, score_answer, read_quality

    manifest, manifest_hash = read_quality(args.quality_manifest)
    length_limit = manifest["max_tokens"]
    cases = manifest["cases"]
    if any(len(row["prompt_token_ids"]) + length_limit > args.max_model_len for row in cases):
        raise ValueError("the frozen task manifest exceeds the stock model context")
    activation = json.loads(activation_path.read_bytes())
    counts = {name: {"native": 0, "candidate": 0, "cases": 0} for name in manifest["datasets"]}
    repetitions = {name: {} for name in manifest["datasets"]}
    requested_ids, scored_ids = {row["id"] for row in cases}, set()
    scorer_hash = sha256(Path(__file__).with_name("validate_tp4_hypic.py").read_bytes()).hexdigest()
    identity = {"manifest_sha256": manifest_hash, "source_sha256": source_hash(),
                "scorer_sha256": scorer_hash, "runtime": runtime_profile(args),
                "launcher_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
                "scorer_adapter_sha256": sha256(Path(__file__).with_name("hypic_historical_scoring.py").read_bytes()).hexdigest(),
                "worker_identity": json.loads((out / "worker_config.json").read_bytes()),
                "max_tokens": length_limit, "temperature": 0.0, "seed": 0,
                "ignore_eos": False, "thinking": False, "quality_concurrency": args.quality_concurrency,
                "batching": "distinct-cacheable-native-prefixes-with-all-cases-retained",
                "prefill_admission": "first-token-gated-if-prompts-exceed-one-native-token-budget",
                "native_prefix_reset": "before-each-arm-if-enabled",
                "dataset_stop_rules": {name: value.get("stop", []) for name, value in manifest["datasets"].items()},
                "byte_qualification": getattr(args, "correctness_proof", None)}
    identity["worker_identity"].pop("receipt_root")
    protocol_hash = sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    new_json(out / "task-protocol.json", {**identity, "protocol_sha256": protocol_hash})
    if manifest["model"] != MODEL_NAME:
        raise ValueError("task manifest served model name differs from the frozen endpoint")
    with ((out / "scored-task-rows.jsonl").open("x", encoding="utf-8") as rows,
          (out / "task-block-progress.jsonl").open("x", encoding="utf-8") as progress):
        for block_index, block in enumerate(quality_blocks(cases, args.quality_concurrency)):
            responses = {}
            for arm in ("native", "candidate"):
                if arm == "candidate":
                    expected = set()
                    for case in block:
                        start, length = case["segment_start"], case["segment_length"]
                        body = case["prompt_token_ids"][start:start + length]
                        warm_public_capsule(url, body, f"warm-task-{case['id']}", worker_root)
                        expected.add(segment_digest(body))
                    if not expected <= public_cache_digests(worker_root):
                        raise RuntimeError("public cache cannot retain all distinct bodies of this task block")
                if runtime_profile(args)["native_prefix_cache"]:
                    reset_native_prefix(url)
                endpoint = SimpleNamespace(arm=arm, url=url + "/v1/completions", timeout=600)

                def request(case, on_first_token):
                    prefix = "hypic" if arm == "candidate" else "native"
                    return completion(endpoint, manifest, case, f"{prefix}-task-{case['id']}",
                                      on_first_token=on_first_token)

                responses[arm], gated = execute_quality_block(
                    block, args.quality_concurrency, runtime_profile(args)["max_num_batched_tokens"], request)
            for case, native, candidate in zip(block, responses["native"], responses["candidate"]):
                if case["id"] in scored_ids:
                    raise RuntimeError("task batching repeated a frozen case")
                scored_ids.add(case["id"])
                start, length = case["segment_start"], case["segment_length"]
                ids, name = case["prompt_token_ids"], case["dataset"]
                body = ids[start:start + length]
                scorer, expected = manifest["datasets"][name]["scorer"], case["expected"]
                native_score = score_answer(scorer, native["text"], expected)
                candidate_score = score_answer(scorer, candidate["text"], expected)
                if runtime_profile(args)["native_prefix_cache"]:
                    native_cached, candidate_cached = native["cached_prompt_tokens"], candidate["cached_prompt_tokens"]
                    if (type(native_cached) is not int or type(candidate_cached) is not int
                            or native_cached != candidate_cached):
                        raise RuntimeError("task arms lack matching real native prefix usage")
                counts[name]["native"] += native_score
                counts[name]["candidate"] += candidate_score
                counts[name]["cases"] += 1
                rep = str(case.get("repetition", 0))
                rep_counts = repetitions[name].setdefault(rep, {"native": 0, "candidate": 0, "cases": 0})
                rep_counts["native"] += native_score
                rep_counts["candidate"] += candidate_score
                rep_counts["cases"] += 1
                activation["requests"].append({"request_id": f"hypic-task-{case['id']}",
                                               "segment_sha256": segment_digest(body), "segment_start": start,
                                               "segment_length": length, "seam_width": 8, "prompt_tokens": len(ids),
                                               "native_prefix_tokens": candidate["cached_prompt_tokens"]
                                               if candidate["cached_prompt_tokens"] is not None else 0})
                rows.write(json.dumps({"id": case["id"], "dataset": name, "native": native, "candidate": candidate,
                                       "native_correct": native_score, "candidate_correct": candidate_score,
                                       "manifest_sha256": manifest_hash, "protocol_sha256": protocol_hash,
                                       "source_sha256": source_hash(), "scorer_sha256": scorer_hash,
                                       "prompt_token_ids_sha256": sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest(),
                                       "segment_sha256": segment_digest(body), "block": block_index,
                                       "original_sample_id": case.get("original_sample_id", case["id"]),
                                       "repetition": case.get("repetition", 0)}) + "\n")
                rows.flush()
            route_proof = None
            if args.quality_activation_proof:
                route_proof = verify_task_activation(args, activation, None, args.model / "config.json", worker_root)
                if not route_proof["verified"]:
                    raise RuntimeError(f"scored task block lacks four-rank hot execution: {route_proof.get('reason')}")
            progress.write(json.dumps({"block": block_index, "scored_cases": len(scored_ids),
                                       "total_cases": len(cases), "counts": counts,
                                       "first_token_prefill_gate": gated,
                                       "all_completed_cases_real_four_rank_hits": bool(route_proof and route_proof["verified"]),
                                       "protocol_sha256": protocol_hash}) + "\n")
            progress.flush()
    cfg = args.model / "config.json"
    merged = out / "task-receipts.jsonl"
    with merged.open("x", encoding="utf-8") as target:
        for path in sorted(worker_root.glob("rank-*.jsonl")):
            target.write(path.read_text(encoding="utf-8"))
    proof = verify_task_activation(args, activation, merged, cfg, worker_root)
    new_json(out / "activation-with-tasks.json", activation)
    complete = scored_ids == requested_ids and sum(row["cases"] for row in counts.values()) == len(cases)
    accuracy = {name: {"native_percent": 100 * row["native"] / row["cases"],
                       "candidate_percent": 100 * row["candidate"] / row["cases"],
                       "delta_percentage_points": 100 * (row["candidate"] - row["native"]) / row["cases"],
                       "relative_loss_percent": (100 * (row["native"] - row["candidate"]) / row["native"]
                                                 if row["native"] else None)}
                for name, row in counts.items() if row["cases"]}
    new_json(out / "task-comparison.json", {
        "scope": manifest["scope"], "manifest_sha256": manifest_hash, "protocol_sha256": protocol_hash,
        "counts": counts, "counts_by_repetition": repetitions, "accuracy": accuracy,
        "activation": proof, "all_cases_scored": complete,
    })
    if not complete or not proof["verified"]:
        raise RuntimeError("task outputs lack full frozen-case coverage or cache activation proof")


def exercise_batch_probe(args, out, worker_root, url):
    from concurrent.futures import ThreadPoolExecutor
    from dataclasses import asdict
    from benchmark_http import complete

    cases = args.screen_cases[1:5]
    prefix_len = args.screen_source["native_shared_prefix_tokens"]
    client(url, cases[0].prompt[:prefix_len + 1], "batch-prefix", output=1, require_tokens=False)
    segment = cases[0].segment
    client(url, segment, "batch-materialize",
           {"hypic_mode": "warm", "hypic_segment_start": 0, "hypic_segment_length": len(segment)},
           output=1, require_tokens=False)
    endpoint = url + "/v1/completions"

    def request(index):
        case = cases[index]
        return complete(endpoint, MODEL_NAME, case.prompt, 8, f"batch-contract-{index}", 180, case)

    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(request, range(4)))
    new_json(out / "batch-contract-responses.json", {
        "scope": "read-only mixed-batch observation; unsupported HYPIC batches use native fallback",
        "rows": list(map(asdict, rows)), "no_performance_or_mixed_pic_claim": True,
    })
    paths = sorted((out / "batch-contract").glob("batch-*.jsonl"))
    if len(paths) != 4 or any(not path.read_text().strip() for path in paths):
        raise RuntimeError("actual mixed-batch metadata did not reach all four native ranks")
    print(json.dumps({"scope": "native_mixed_batch_contract_observed", "requests": 4,
                      "rank_files": [str(path) for path in paths]}), flush=True)


def exercise_performance(args, out, worker_root, url):
    from concurrent.futures import ThreadPoolExecutor
    from dataclasses import asdict
    from benchmark_http import complete, metrics
    from validate_tp4_hypic import verify_activation

    cases = args.screen_cases[1:args.screen_requests + 1]
    source = args.screen_source
    prefix_len = source["native_shared_prefix_tokens"]
    prefix = cases[0].prompt[:prefix_len]
    segment = cases[0].segment
    if any(len(case.prompt) != 32768 or case.prompt[:prefix_len] != prefix for case in cases):
        raise ValueError("the screen requires a frozen 32K manifest with a shared native prefix")
    endpoint = url + "/v1/completions"
    arms = {}
    cold = {}
    tag = getattr(args, "screen_tag", "")
    arm_order = ("candidate", "native") if getattr(args, "reverse_arms", False) else ("native", "candidate")
    for arm in arm_order:
        reset_native_prefix(url)
        client(url, prefix + [cases[0].prompt[prefix_len]], f"screen-prefix-{arm}-{tag}", output=1, require_tokens=False)
        if arm == "candidate":
            start = time.perf_counter()
            warm_probe = f"screen-hypic-materialize-{tag}"
            warm_public_capsule(url, segment, warm_probe, worker_root, force=True)
            cold["isolated_candidate_build_seconds"] = time.perf_counter() - start
            warm_paths = list(worker_root.glob("warm-*.jsonl"))
            if len(warm_paths) != 4 or any(
                json.loads(path.read_text().splitlines()[-1])["request_id"] != warm_probe for path in warm_paths
            ):
                raise RuntimeError("32K performance screen lacks four-rank cold materialization")
        arms[arm] = []
        with (out / f"screen-{arm}-rows.jsonl").open("x", encoding="utf-8") as file:
            def request(i):
                case = cases[i]
                return complete(endpoint, MODEL_NAME, case.prompt, args.screen_output_tokens,
                                f"screen-{arm}-{tag}{i}", 360, case if arm == "candidate" else None)
            with ThreadPoolExecutor(max_workers=args.screen_concurrency) as pool:
                for row in pool.map(request, range(len(cases))):
                    arms[arm].append(row)
                    file.write(json.dumps(asdict(row)) + "\n")
                    file.flush()
    new_json(out / "screen-raw.json", {"arms": {name: list(map(asdict, rows)) for name, rows in arms.items()},
                                      "cold": cold, "input_tokens": 32768,
                                      "output_tokens": args.screen_output_tokens,
                                      "client_concurrency": args.screen_concurrency})
    model_config = args.model / "config.json"
    topology = json.loads(model_config.read_bytes())["text_config"]["layer_types"]
    activation = {
        "schema": "hypic-activation/v1", "source_sha256": source_hash(), "physical_npus": [2, 3, 4, 5],
        "model_config_sha256": sha256(model_config.read_bytes()).hexdigest(),
        "layer_kinds": ["gdn" if kind == "linear_attention" else "fa" for kind in topology],
        "requests": [{"request_id": row.request_id, "segment_sha256": segment_digest(case.segment),
                      "segment_start": case.start, "segment_length": case.length, "seam_width": 8,
                      "prompt_tokens": len(case.prompt), "native_prefix_tokens": row.cached_prompt_tokens}
                     for row, case in zip(arms["candidate"], cases)],
    }
    merged = out / "screen-receipts.jsonl"
    with merged.open("x", encoding="utf-8") as file:
        for path in sorted(worker_root.glob("rank-*.jsonl")):
            file.write(path.read_text(encoding="utf-8"))
    new_json(out / "screen-activation.json", activation)
    if args.activation_proof:
        from validate_tp4_hypic import verify_hit_routes

        proof = verify_hit_routes(activation, worker_root)
    else:
        proof = verify_activation(activation, merged, model_config)
    native_prefix = {name: [row.cached_prompt_tokens for row in rows] for name, rows in arms.items()}
    comparison = {
        "scope": (f"one ordered pair, {len(cases)} hot requests per arm, client concurrency "
                  f"{args.screen_concurrency}, 32K input and fixed {args.screen_output_tokens} output, "
                  + ("prior-qualified worker, readback disabled" if args.activation_proof else "readback enabled")),
        "protocol": {"hot_requests": len(cases), "client_concurrency": args.screen_concurrency,
                     "input_tokens": 32768, "output_tokens": args.screen_output_tokens,
                     **runtime_profile(args)},
        "instrumented_cpu_profile": args.phase_profile,
        "screen_manifest_sha256": sha256(args.screen_manifest.read_bytes()).hexdigest(),
        "correctness_evidence": getattr(args, "correctness_proof", proof),
        "cold": cold, "native_prefix_tokens": native_prefix, "candidate_activation": proof,
        "hot": {name: metrics(rows) for name, rows in arms.items()},
    }
    new_json(out / "screen-comparison.json", comparison)
    if not proof["verified"] or native_prefix["native"] != native_prefix["candidate"] or not all(native_prefix["native"]):
        raise RuntimeError("performance measurement lacks matched native prefix hits or verified HYPIC activation")
    print(json.dumps(comparison, indent=2), flush=True)


if __name__ == "__main__":
    main()
