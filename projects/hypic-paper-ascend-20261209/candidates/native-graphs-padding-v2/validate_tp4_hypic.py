"""Verify TP4 serving activation and compare matched, EOS-terminated task runs.

The activation command reads a hypic-activation/v1 manifest with source_sha256,
model_config_sha256, four physical_npus ordered by rank, ordered layer_kinds
(gdn/fa), and requests. --model-config supplies the pinned model config to
derive the complete layer list.
Each request has request_id, segment_sha256, segment_start, seam_width and
segment_length. At least one segment must appear at two distinct positions.

Quality capture uses a hypic-quality/v1 manifest. Declare scope as bounded_smoke
or prepared_task_split, model, model_revision, tokenizer_revision, normal_eos
true, thinking false, and max_tokens. Each named dataset declares revision,
split and scorer (longbench-v2-mc or gsm8k-marker). Each case supplies id,
dataset, expected, prompt_token_ids, segment_start, segment_length,
prime_token_ids and prime_segment_start. Both arms prime on the isolated
segment sliced from the prepared prime prompt. The scored request embeds that
segment at its declared position. Capture each arm against a fresh service.
"""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import time
import urllib.request
import uuid

from benchmark_http import compare_profiles, digest, encode, token_ids


SOURCE_REFS = {
    "longbench-v2-mc": "https://github.com/THUDM/LongBench/blob/main/pred.py",
    "gsm8k-marker": "https://github.com/openai/grade-school-math/blob/master/grade_school_math/dataset.py",
    "ais-longbenchv2": "https://github.com/c1917797-bit/model-tuning-lab/blob/ac44722b6d4c18af564728981eaed7629948dcea/.agents/workstreams/WS-20260904-qwen38-dense-paper-to-ascend/hypic_quality_eval.py",
    "ais-gsm8k": "https://github.com/c1917797-bit/model-tuning-lab/blob/ac44722b6d4c18af564728981eaed7629948dcea/.agents/workstreams/WS-20260904-qwen38-dense-paper-to-ascend/hypic_quality_eval.py",
}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def is_hash(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def is_index(value):
    return type(value) is int and value >= 0


def read_document(path, schema):
    raw = path.read_bytes()
    value = json.loads(raw)
    if not isinstance(value, dict) or value.get("schema") != schema:
        raise ValueError(f"{path.name} requires schema {schema}")
    return value, sha256(raw)


def validated_requests(manifest):
    source = manifest.get("source_sha256")
    devices = manifest.get("physical_npus")
    kinds = manifest.get("layer_kinds")
    requests = manifest.get("requests")
    if (not is_hash(source) or not isinstance(devices, list) or len(devices) != 4
            or not all(is_index(device) for device in devices) or len(set(devices)) != 4
            or not isinstance(kinds, list) or set(kinds) != {"gdn", "fa"}
            or not isinstance(requests, list) or len(requests) < 2):
        raise ValueError("activation requires a source hash, four devices, mixed layer kinds, and two requests")
    by_id, offsets = {}, defaultdict(set)
    for row in requests:
        request_id = row["request_id"]
        span, start, seam, length = (row["segment_sha256"], row["segment_start"],
                                     row["seam_width"], row["segment_length"])
        if (not isinstance(request_id, str) or not request_id or request_id in by_id
                or not is_hash(span) or not is_index(start) or not is_index(seam) or not is_index(length)
                or start == 0 or not 0 < seam < length):
            raise ValueError("activation requests must identify a unique interior segment and its seam")
        by_id[request_id] = row
        offsets[span].add(start)
    if not any(len(positions) >= 2 for positions in offsets.values()):
        raise ValueError("at least one segment must be served at two different positions")
    return by_id, devices, kinds


def verify_activation(manifest, receipt_path, config_path):
    expected, devices, kinds = validated_requests(manifest)
    config_raw = config_path.read_bytes()
    if sha256(config_raw) != manifest.get("model_config_sha256"):
        raise ValueError("model config does not match the activation manifest SHA-256")
    config = json.loads(config_raw)
    config = config.get("text_config", config)
    mapping = {"linear_attention": "gdn", "full_attention": "fa"}
    configured = config.get("layer_types")
    if (not isinstance(configured, list) or not all(kind in mapping for kind in configured)
            or len(configured) != config.get("num_hidden_layers") or [mapping[kind] for kind in configured] != kinds):
        raise ValueError("activation must cover the exact checkpoint layer order and count")
    try:
        raw = receipt_path.read_bytes()
        lines = raw.decode("utf-8").splitlines()
    except (OSError, UnicodeError) as error:
        return {"verified": False, "reason": f"receipt input unavailable: {error}"}
    seen = set()
    per_rank_pid = {}
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict) or not isinstance(row.get("request_id"), str):
                raise ValueError("invalid row or request ID")
        except ValueError as error:
            return {"verified": False, "reason": f"malformed receipt at line {line_number}: {error}"}
        request_id = row["request_id"]
        if request_id not in expected:
            continue
        rank, layer = row.get("rank"), row.get("layer")
        if not is_index(rank) or rank >= 4 or not is_index(layer) or layer >= len(kinds):
            return {"verified": False, "reason": f"unexpected rank or layer on line {line_number}"}
        key = (request_id, rank, layer)
        declared = expected[request_id]
        start = declared["segment_start"] + declared["seam_width"]
        count = declared["segment_length"] - declared["seam_width"]
        pid = row.get("serving_pid")
        if (key in seen or not is_index(pid) or pid == 0 or row.get("physical_npu") != devices[rank]
                or per_rank_pid.setdefault(rank, pid) != pid or row.get("kind") != kinds[layer]
                or row.get("source_sha256") != manifest["source_sha256"]
                or row.get("segment_sha256") != declared["segment_sha256"]
                or row.get("local_body_start") != declared["seam_width"] or row.get("global_body_start") != start
                or row.get("body_tokens") != count
                or any(row.get(flag) is not True for flag in ("hit", "written", "decode_handoff"))):
            return {"verified": False, "reason": f"duplicate or mismatched activation receipt {key}"}
        for write, read in (("cache_write_sha256", "cache_write_readback_sha256"),
                            ("decode_handoff_sha256", "decode_readback_sha256")):
            if not is_hash(row.get(write)) or row[write] != row.get(read):
                return {"verified": False, "reason": f"{write} readback mismatch for {key}"}
        positions = row.get("logical_positions")
        if (not isinstance(positions, list) or len(positions) != count
                or any(type(pos) is not int or pos != start + i for i, pos in enumerate(positions))):
            return {"verified": False, "reason": f"relocated logical positions missing for {key}"}
        if kinds[layer] == "fa":
            slots = row.get("physical_slots")
            if (not isinstance(slots, list) or len(slots) != count or not all(is_index(slot) for slot in slots)
                    or len(set(slots)) != count or slots != row.get("decode_physical_slots")):
                return {"verified": False, "reason": f"KV physical slots/readback mismatch for {key}"}
        elif not is_index(row.get("state_slot")) or not is_index(row.get("decode_state_slot")):
            return {"verified": False, "reason": f"GDN state slot missing for {key}"}
        stages = row.get("native_prefill_handoffs", [])
        batched = row.get("handoff_scope") == "batched_native_decode"
        if batched and (not is_index(row.get("native_decode_batch_size")) or row["native_decode_batch_size"] < 1
                        or not is_index(declared.get("prompt_tokens"))):
            return {"verified": False, "reason": f"native decode batch/prompt identity missing for {key}"}
        if not isinstance(stages, list):
            return {"verified": False, "reason": f"invalid native continuation chain for {key}"}
        if stages:
            endpoint = row.get("hypic_prefill_end")
            expected_hash = row["cache_write_sha256"]
            source_slot = row.get("state_slot")
            if not is_index(endpoint) or endpoint <= start + count:
                return {"verified": False, "reason": f"invalid compact prefill endpoint for {key}"}
            for stage in stages:
                if (not isinstance(stage, dict) or stage.get("logical_start") != endpoint
                        or not is_index(stage.get("rows")) or stage["rows"] == 0
                        or stage.get("before_sha256") != expected_hash
                        or not is_hash(stage.get("after_sha256"))):
                    return {"verified": False, "reason": f"broken native continuation hashes/positions for {key}"}
                if batched:
                    if stage.get("kind") == "prompt_tail":
                        if not endpoint < endpoint + stage["rows"] <= declared["prompt_tokens"]:
                            return {"verified": False, "reason": f"invalid batched native prompt tail for {key}"}
                    elif stage.get("kind") == "mixed_decode":
                        if endpoint < declared["prompt_tokens"] or stage["rows"] != 1:
                            return {"verified": False, "reason": f"invalid mixed decode continuation for {key}"}
                    else:
                        return {"verified": False, "reason": f"unknown batch continuation kind for {key}"}
                if kinds[layer] == "gdn":
                    if stage.get("source_state_slot") != source_slot or not is_index(stage.get("target_state_slot")):
                        return {"verified": False, "reason": f"broken native state transfer for {key}"}
                    source_slot = stage["target_state_slot"]
                elif stage["before_sha256"] != stage["after_sha256"]:
                    return {"verified": False, "reason": f"native tail changed reused KV body for {key}"}
                endpoint += stage["rows"]
                expected_hash = stage["after_sha256"]
            correct_endpoint = endpoint >= declared["prompt_tokens"] if batched else endpoint == declared.get("prompt_tokens")
            if (not correct_endpoint or endpoint != row.get("native_decode_position")
                    or expected_hash != row["decode_handoff_sha256"]
                    or (kinds[layer] == "gdn" and source_slot != row["decode_state_slot"])):
                return {"verified": False, "reason": f"native continuation did not reach actual decode for {key}"}
        elif (row["cache_write_sha256"] != row["decode_handoff_sha256"]
              or (kinds[layer] == "gdn" and row["state_slot"] != row["decode_state_slot"])):
            return {"verified": False, "reason": f"direct native handoff mismatch for {key}"}
        elif batched and (row.get("hypic_prefill_end") != declared["prompt_tokens"]
                          or row.get("native_decode_position") != declared["prompt_tokens"]):
            return {"verified": False, "reason": f"direct batched handoff has an invalid decode position for {key}"}
        seen.add(key)
    if len(set(per_rank_pid.values())) != 4:
        return {"verified": False, "reason": "four distinct serving worker PIDs not proved"}
    for request_id in expected:
        for rank in range(4):
            for layer in range(len(kinds)):
                if (request_id, rank, layer) not in seen:
                    return {"verified": False, "reason": f"missing receipt {(request_id, rank, layer)}"}
    return {"verified": True, "receipt_sha256": sha256(raw), "source_sha256": manifest["source_sha256"],
            "model_config_sha256": manifest["model_config_sha256"],
            "requests": sorted(expected), "physical_npus": devices, "layers": len(kinds),
            "serving_pids_by_rank": per_rank_pid, "rows": len(seen), "scope": "provided_runtime_receipts"}


def extract_answer(scorer, text):
    if scorer in ("ais-longbenchv2", "ais-gsm8k"):
        from hypic_historical_scoring import historical_evaluator

        ruler = historical_evaluator()
        clean = ruler.extract_non_reasoning(text)
        return ruler.first_option(clean) if scorer == "ais-longbenchv2" else ruler.gsm8k_prediction(clean)
    if scorer == "longbench-v2-mc":
        text = text.replace("*", "")
        match = re.search(r"The correct answer is \(([A-D])\)", text) or re.search(
            r"The correct answer is ([A-D])", text
        )
        return match.group(1) if match else None
    if scorer == "gsm8k-marker":
        match = re.search(r"#### (-?[0-9.,]+)", text)
        return match.group(1).replace(",", "").strip() if match else None
    raise ValueError(f"unknown scorer {scorer}")


def score_answer(scorer, text, expected):
    if scorer in ("ais-longbenchv2", "ais-gsm8k"):
        from hypic_historical_scoring import score_historical_case

        dataset = "longbenchv2" if scorer == "ais-longbenchv2" else "gsm8k"
        return score_historical_case(dataset, text, expected)[1]
    return extract_answer(scorer, text) == expected


def verify_hit_routes(manifest, worker_root):
    """Timing receipts show real worker routes; byte readback is a prior gate."""
    expected, devices, kinds = validated_requests(manifest)
    seen, pids = set(), {}
    for path in sorted(worker_root.glob("hit-*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            req_id, rank = row.get("request_id"), row.get("rank")
            if req_id not in expected:
                continue
            case = expected[req_id]
            key = req_id, rank
            if (not is_index(rank) or rank >= 4 or key in seen or not is_index(row.get("serving_pid"))
                    or row["serving_pid"] == 0 or pids.setdefault(rank, row["serving_pid"]) != row["serving_pid"]
                    or row.get("physical_npu") != devices[rank]
                    or row.get("source_sha256") != manifest["source_sha256"]
                    or row.get("segment_sha256") != case["segment_sha256"]
                    or row.get("segment_start") != case["segment_start"]
                    or row.get("segment_length") != case["segment_length"]
                    or row.get("skipped_rows") != case["segment_length"] - case["seam_width"]
                    or row.get("native_prefix_tokens") != case.get("native_prefix_tokens")
                    or not is_index(row.get("stage_end"))
                    or not case["segment_start"] + case["segment_length"] < row["stage_end"] <= case["prompt_tokens"]
                    or row.get("gdn_layers") != [i for i, kind in enumerate(kinds) if kind == "gdn"]
                    or row.get("fa_layers") != [i for i, kind in enumerate(kinds) if kind == "fa"]
                    or row.get("readback_enabled") is not False):
                return {"verified": False, "reason": f"mismatched timing hit receipt {key}"}
            seen.add(key)
    if len(seen) != len(expected) * 4 or len(set(pids.values())) != 4:
        return {"verified": False, "reason": "timing requests did not hit on all four actual serving workers"}
    return {"verified": True, "scope": "actual_timing_hit_routes_after_separate_byte_qualification",
            "requests": sorted(expected), "serving_pids_by_rank": pids, "rows": len(seen)}


def verify_native_graph_replays(worker_root, source_sha256, *, require_native=False):
    """Audit served native-wrapper replay receipts, never dummy capture logs."""
    from vllm_hypic_plugin import NATIVE_GRAPH_SHA256

    if not isinstance(source_sha256, str) or re.fullmatch(r"[a-f0-9]{64}", source_sha256) is None:
        return {"verified": False, "reason": "graph replay lacks a source identity"}
    seen = set()
    pids = {}
    for rank in range(4):
        info_path = worker_root / f"worker-{rank}.json"
        path = worker_root / f"graph-replays-{rank}.jsonl"
        if not info_path.is_file() or not path.is_file():
            return {"verified": False, "reason": f"missing served graph replay for rank {rank}"}
        info = json.loads(info_path.read_text())
        if (not is_index(info.get("rank")) or info["rank"] != rank or info.get("physical_npu") != rank + 2
                or info.get("source_sha256") != source_sha256 or not is_index(info.get("serving_pid"))
                or not info["serving_pid"]):
            return {"verified": False, "reason": "graph worker identity differs from activation"}
        pids[rank] = info["serving_pid"]
        for line in path.read_text().splitlines():
            row = json.loads(line)
            actual, padded = row.get("actual_rows"), row.get("padded_rows")
            role = row.get("request_role")
            if (row.get("event") != "native_aclgraph_replay" or row.get("runtime_mode") != "FULL"
                    or not is_index(row.get("rank")) or row["rank"] != rank or row.get("serving_pid") != pids[rank]
                    or row.get("physical_npu") != rank + 2 or row.get("source_sha256") != source_sha256
                    or row.get("native_graph_sha256") != NATIVE_GRAPH_SHA256
                    or role not in ("native", "hypic") or not is_index(actual) or not is_index(padded)
                    or not 0 < actual <= padded <= 16 or not is_index(row.get("graph_id")) or not row["graph_id"]
                    or not is_index(row.get("entry_output_ptr")) or not row["entry_output_ptr"]
                    or row.get("returned_output_ptr") != row["entry_output_ptr"]
                    or not isinstance(row.get("request_ids"), list) or len(row["request_ids"]) != actual
                    or any(not isinstance(rid, str) or not rid for rid in row["request_ids"])
                    or len(set(row["request_ids"])) != actual):
                return {"verified": False, "reason": f"invalid served graph replay on rank {rank}"}
            seen.add((rank, role))
    required = {(rank, role) for rank in range(4) for role in (("hypic", "native") if require_native else ("hypic",))}
    if len(set(pids.values())) != 4 or not required <= seen:
        return {"verified": False, "reason": "actual graph replay lacks four ranks or a required request role"}
    return {"verified": True, "scope": "served_native_aclgraph_replay_after_pinned_wrapper_dispatch",
            "roles_by_rank": sorted(seen), "serving_pids_by_rank": pids,
            "native_graph_sha256": NATIVE_GRAPH_SHA256}


def read_quality(path):
    manifest, manifest_hash = read_document(path, "hypic-quality/v1")
    if (manifest.get("scope") not in ("bounded_smoke", "prepared_task_split")
            or manifest.get("thinking") is not False or manifest.get("normal_eos") is not True
            or not is_index(manifest.get("max_tokens")) or manifest["max_tokens"] < 1
            or not all(isinstance(manifest.get(k), str) and manifest[k]
                       for k in ("model", "model_revision", "tokenizer_revision"))):
        raise ValueError("quality manifest requires an explicit scope, normal EOS, thinking disabled and model identity")
    datasets, cases = manifest.get("datasets"), manifest.get("cases")
    if not isinstance(datasets, dict) or not datasets or not isinstance(cases, list) or not cases:
        raise ValueError("quality manifest requires dataset metadata and prepared cases")
    expected_datasets = set(datasets)
    for dataset in datasets.values():
        if (not isinstance(dataset, dict) or dataset.get("scorer") not in SOURCE_REFS
                or not dataset.get("revision") or not dataset.get("split")):
            raise ValueError("each dataset needs a revision, split and recognized scorer")
        if dataset["scorer"] in ("ais-longbenchv2", "ais-gsm8k"):
            from hypic_historical_scoring import DATASETS, EVALUATOR_SHA256

            name = "longbenchv2" if dataset["scorer"] == "ais-longbenchv2" else "gsm8k"
            if (dataset.get("evaluator_sha256") != EVALUATOR_SHA256
                    or dataset.get("stop") != DATASETS[name]["stop"]
                    or dataset.get("revision") != "sha256:" + DATASETS[name]["source_sha256"]):
                raise ValueError("AIS task source, stopping rule or evaluator differs from the historical ruler")
    seen, visited_datasets = set(), set()
    for case in cases:
        case_id, dataset = case["id"], case["dataset"]
        prompt, prime = case["prompt_token_ids"], case["prime_token_ids"]
        start, length, prime_start = case["segment_start"], case["segment_length"], case["prime_segment_start"]
        if (not isinstance(case_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,60}", case_id)
                or case_id in seen or dataset not in expected_datasets or not isinstance(case["expected"], str)
                or not token_ids(prompt) or not token_ids(prime) or not all(map(is_index, (start, length, prime_start)))
                or min(start, length, prime_start) < 1 or start == prime_start
                or start + length >= len(prompt) or prime_start + length >= len(prime)
                or prompt[start:start + length] != prime[prime_start:prime_start + length]):
            raise ValueError(f"invalid prepared task case {case_id}")
        scorer = datasets[dataset]["scorer"]
        pattern = r"[A-D]" if scorer in ("longbench-v2-mc", "ais-longbenchv2") else r"-?[0-9]+(?:\.[0-9]+)?"
        if not re.fullmatch(pattern, case["expected"]):
            raise ValueError(f"invalid expected answer for {case_id}")
        seen.add(case_id)
        visited_datasets.add(dataset)
    if visited_datasets != expected_datasets:
        raise ValueError("every declared dataset must have a prepared case")
    return manifest, manifest_hash


def completion(args, manifest, case, request_id, prime=False, on_first_token=None):
    length = case["segment_length"]
    prime_start = case["prime_segment_start"]
    prompt = case["prime_token_ids"][prime_start:prime_start + length] if prime else case["prompt_token_ids"]
    limit = 1 if prime else manifest["max_tokens"]
    body = {"model": manifest["model"], "prompt": prompt, "stream": True,
            "stream_options": {"include_usage": True}, "return_token_ids": True,
            "temperature": 0.0, "seed": 0, "max_tokens": limit, "ignore_eos": False}
    stops = manifest["datasets"][case["dataset"]].get("stop", [])
    if stops and not prime:
        body["stop"] = stops
    if args.arm == "candidate":
        body["vllm_xargs"] = {"hypic_case_id": case["id"], "hypic_probe_id": request_id,
                             "hypic_mode": "warm" if prime else "hit",
                             "hypic_segment_start": 0 if prime else case["segment_start"],
                             "hypic_segment_length": length}
    request = urllib.request.Request(args.url, data=encode(body),
                                     headers={"Content-Type": "application/json", "X-Request-Id": request_id})
    text, tokens = [], []
    done, finish, usage, announced = False, None, {}, False
    with urllib.request.urlopen(request, timeout=args.timeout) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                done = True
                break
            chunk = json.loads(payload)
            if chunk.get("error"):
                raise ValueError(f"server error for {request_id}")
            if chunk.get("usage") is not None:
                usage = chunk["usage"]
            for row in chunk.get("choices", []):
                if row.get("index") != 0:
                    raise ValueError(f"unexpected choice for {request_id}")
                text.append(row.get("text", ""))
                chunk_tokens = row.get("token_ids") or []
                if chunk_tokens and not token_ids(chunk_tokens):
                    raise ValueError(f"malformed generated IDs for {request_id}")
                tokens.extend(chunk_tokens)
                if chunk_tokens and not announced:
                    announced = True
                    if on_first_token is not None:
                        on_first_token()
                finish = row.get("finish_reason") or finish
    if (not done or finish not in ("stop", "length") or not isinstance(usage, dict)
            or usage.get("prompt_tokens") != len(prompt) or usage.get("completion_tokens") != len(tokens)
            or len(tokens) > limit or finish == "length" and len(tokens) != limit):
        raise ValueError(f"incomplete SSE or token counts for {request_id}")
    details = usage.get("prompt_tokens_details")
    cached = details.get("cached_tokens") if isinstance(details, dict) else None
    if cached is not None and (not is_index(cached) or cached > len(prompt)):
        raise ValueError(f"invalid native prefix usage for {request_id}")
    return {"request_id": request_id, "text": "".join(text), "generated_ids": tokens,
            "finish_reason": finish, "cached_prompt_tokens": cached}


def launch_profiles(args, manifest):
    profiles = compare_profiles(args)
    if not profiles["matched"] and manifest["scope"] != "bounded_smoke":
        raise ValueError("prepared task comparisons require matched native and candidate launch profiles")
    if profiles["matched"]:
        native, _ = read_document(args.native_profile, "hypic-http-arm/v1")
        if any(native["common"][key] != manifest[key] for key in ("model_revision", "tokenizer_revision")):
            raise ValueError("quality identity differs from launch profile")
        length = max(len(row["prompt_token_ids"]) for row in manifest["cases"])
        if length + manifest["max_tokens"] > profiles["max_model_len"]:
            raise ValueError("task prompts exceed the recorded model context")
    return profiles


def capture_quality(args):
    manifest, manifest_sha = read_quality(args.manifest)
    profiles = launch_profiles(args, manifest)
    scorer_hash = sha256(Path(__file__).read_bytes())
    run_id = "quality-" + uuid.uuid4().hex
    with args.output.open("x", encoding="utf-8") as target:
        started = time.time_ns()
        rows = []
        for case in manifest["cases"]:
            request_id = f"{run_id}-{args.arm}-{case['id']}"
            completion(args, manifest, case, f"{request_id}-prime", prime=True)
            actual = completion(args, manifest, case, request_id)
            rows.append({"case": case["id"], "prompt_sha256": digest(case["prompt_token_ids"]), **actual})
        value = {"schema": "hypic-quality-capture/v1", "arm": args.arm, "pair_id": args.pair_id,
                 "manifest_sha256": manifest_sha, "scorer_sha256": scorer_hash, "launch_profiles": profiles,
                 "started_ns": started, "finished_ns": time.time_ns(), "rows": rows}
        json.dump(value, target, indent=2)
    return {"capture_sha256": sha256(args.output.read_bytes()), "count": len(rows), "scope": manifest["scope"]}


def validate_capture(path, arm, manifest, manifest_hash, profiles):
    value, capture_hash = read_document(path, "hypic-quality-capture/v1")
    rows = value.get("rows")
    if (value.get("arm") != arm or value.get("manifest_sha256") != manifest_hash or value.get("launch_profiles") != profiles
            or value.get("scorer_sha256") != sha256(Path(__file__).read_bytes())
            or not isinstance(rows, list) or len(rows) != len(manifest["cases"])
            or not all(is_index(value.get(k)) for k in ("started_ns", "finished_ns"))
            or value["started_ns"] >= value["finished_ns"]):
        raise ValueError(f"{arm} capture has incompatible identity, timing or task rows")
    for case, row in zip(manifest["cases"], rows):
        generated = row.get("generated_ids")
        if (row.get("case") != case["id"] or row.get("prompt_sha256") != digest(case["prompt_token_ids"])
                or not isinstance(row.get("text"), str) or not isinstance(row.get("request_id"), str)
                or not row["request_id"].endswith(f"-{arm}-{case['id']}")
                or (generated != [] and not token_ids(generated)) or len(generated) > manifest["max_tokens"]
                or row.get("finish_reason") not in ("stop", "length")
                or row["finish_reason"] == "length" and len(generated) != manifest["max_tokens"]):
            raise ValueError(f"{arm} capture has invalid row for {case['id']}")
    return value, capture_hash


def compare_quality(args):
    manifest, manifest_sha = read_quality(args.manifest)
    profiles = launch_profiles(args, manifest)
    native, native_hash = validate_capture(args.native, "native", manifest, manifest_sha, profiles)
    candidate, candidate_hash = validate_capture(args.candidate, "candidate", manifest, manifest_sha, profiles)
    if not native.get("pair_id") or native["pair_id"] != candidate.get("pair_id"):
        raise ValueError("native and candidate captures must share a pair ID")
    if min(native["finished_ns"], candidate["finished_ns"]) > max(native["started_ns"], candidate["started_ns"]):
        raise ValueError("capture windows overlap")
    datasets = defaultdict(list)
    thinking_rows = 0
    for case, left, right in zip(manifest["cases"], native["rows"], candidate["rows"]):
        scorer = manifest["datasets"][case["dataset"]]["scorer"]
        correct = [score_answer(scorer, row["text"], case["expected"]) for row in (left, right)]
        thinking_rows += any("<think>" in row["text"] for row in (left, right))
        datasets[case["dataset"]].append({"case": case["id"], "native_correct": correct[0],
                                        "candidate_correct": correct[1],
                                        "native_finish": left["finish_reason"], "candidate_finish": right["finish_reason"]})
    by_dataset = {}
    for dataset, rows in datasets.items():
        a = 100 * sum(row["native_correct"] for row in rows) / len(rows)
        b = 100 * sum(row["candidate_correct"] for row in rows) / len(rows)
        relative = (b - a) / a * 100 if a else None
        scorer = manifest["datasets"][dataset]["scorer"]
        by_dataset[dataset] = {"cases": len(rows), "native_accuracy_pct": a, "candidate_accuracy_pct": b,
                               "delta_pp": b - a, "relative_delta_pct": relative, "scorer": scorer,
                               "scorer_reference": SOURCE_REFS[scorer], "rows": rows}
    proof = {"verified": False, "reason": "serving receipts unavailable"}
    if args.activation and args.receipts:
        activation, activation_sha = read_document(args.activation, "hypic-activation/v1")
        if profiles["matched"] and activation["source_sha256"] != profiles["candidate_source_sha256"]:
            raise ValueError("runtime receipts use another candidate source")
        declared = {request["request_id"]: request for request in activation["requests"]}
        for case, row in zip(manifest["cases"], candidate["rows"]):
            start = case["segment_start"]
            segment = case["prompt_token_ids"][start:start + case["segment_length"]]
            expected = declared.get(row["request_id"], {})
            if (expected.get("segment_start") != start or expected.get("segment_length") != len(segment)
                    or expected.get("segment_sha256") != digest(segment)):
                raise ValueError(f"activation is unbound to measured task request {row['request_id']}")
        proof = {**verify_activation(activation, args.receipts, args.model_config), "manifest_sha256": activation_sha}
    return {"scope": manifest["scope"], "manifest_sha256": manifest_sha, "scorer_sha256": native["scorer_sha256"],
            "captures_sha256": {"native": native_hash, "candidate": candidate_hash}, "launch_profiles": profiles,
            "datasets": by_dataset, "thinking_marker_rows": thinking_rows, "tp4_activation": proof,
            "formal_acceptance": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    activation = commands.add_parser("activation", help="check published worker receipts before performance")
    activation.add_argument("manifest", type=Path)
    activation.add_argument("receipts", type=Path)
    activation.add_argument("--model-config", type=Path, required=True)
    capture = commands.add_parser("capture", help="run one EOS-terminated task arm")
    capture.add_argument("--arm", choices=("native", "candidate"), required=True)
    capture.add_argument("--url", required=True)
    capture.add_argument("--pair-id", required=True)
    capture.add_argument("--output", type=Path, required=True)
    capture.add_argument("--timeout", type=float, default=600)
    compare = commands.add_parser("compare", help="score sequential native/candidate captures")
    compare.add_argument("--native", type=Path, required=True)
    compare.add_argument("--candidate", type=Path, required=True)
    compare.add_argument("--activation", type=Path)
    compare.add_argument("--receipts", type=Path)
    compare.add_argument("--model-config", type=Path)
    for command in (capture, compare):
        command.add_argument("manifest", type=Path)
        command.add_argument("--native-profile", type=Path)
        command.add_argument("--candidate-profile", type=Path)
        command.set_defaults(tp=4, source_sha256=None)
    args = parser.parse_args()
    if args.command == "activation":
        selected, source = read_document(args.manifest, "hypic-activation/v1")
        result = {**verify_activation(selected, args.receipts, args.model_config), "manifest_sha256": source}
    elif args.command == "capture":
        if not args.pair_id or not 0 < args.timeout < float("inf"):
            parser.error("capture requires a nonempty pair ID and finite positive timeout")
        result = capture_quality(args)
    else:
        proof_options = (args.activation, args.receipts, args.model_config)
        if any(proof_options) and not all(proof_options):
            parser.error("provide --activation, --receipts and --model-config to bind candidate execution")
        result = compare_quality(args)
    print(json.dumps(result, indent=2))
    if args.command == "activation" and not result["verified"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
