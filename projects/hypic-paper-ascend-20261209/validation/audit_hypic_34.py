"""Audit one yyp 34-stream diagnostic against the frozen Qwen3.8 native control.

Use the YYP native and candidate MAIN stage directories, frozen token file,
and the directory holding verify_c32.py and timed_c32_client.py. This program
never imports a model or the plugin. Exit 0 means matching streams with
measured HYPIC full handoffs or exact L0 input reuse, reported separately.
Exit 1 invalid evidence, 2 divergent ID(s), 3 no credited measured activation.
None is a formal performance or quality decision.
"""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import statistics
import sys


INPUT = "d822f49d6d28fd33dc73e0217e925518044a928a898277006b63a4ea68b3ab99"
READER = "50277062bb24a13f3699cbd009d1cadfa802988f5198055fed3a609b7ce14060"
CLIENT = "6fe4e5ff4545d777381b44fe15799a981a3ca88a884ec4de5bf5ea32d14d3528"
MODEL = "191e0af232104ed8b65258cf3fb2b842e288008baca7633c11b82a1ac7203aab"
UPSTREAM = {
    "runner": "7fdd01b9e77c69a93282a7ca8e63bd80f30b3781e85a62369264efd5c312f75e",
    "worker": "9d938de914cb6a8c6366a11ec63b3d3487204bf3d216884e307650e2e2d0c608",
    "gdn": "5e3b0fb0d9fd71bdcf64fdd5f0e182f12041e291b0122b638613ada2f53224ed",
    "builder": "66c1475836292660b6502cfcfc08f8a0dcd3e25f4941dcec11d6db0baa96987a",
}
KEYS = ["warmup-00", "warmup-01"] + [f"request-{i:02}" for i in range(32)]


def require(test, label):
    if not test:
        raise ValueError(label)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(values):
    return sha(json.dumps(values, separators=(",", ":")).encode("ascii"))


def read(path):
    return json.loads(path.read_bytes())


def load_reader(tools):
    source = tools / "verify_c32.py"
    require(sha(source.read_bytes()) == READER, "verify_c32.py pin")
    require(sha((tools / "timed_c32_client.py").read_bytes()) == CLIENT, "transport pin")
    sys.path.insert(0, str(tools.resolve()))
    spec = importlib.util.spec_from_file_location("verify_c32", source)
    reader = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = reader
    spec.loader.exec_module(reader)
    return reader


def freeze(path):
    raw = path.read_bytes()
    require(sha(raw) == INPUT, "unrecognized frozen input")
    packet = json.loads(raw)
    require(len(packet["warmup"]) == 2 and len(packet["requests"]) == 32, "input count")
    rows = packet["warmup"] + packet["requests"]
    require(all(len(r) == 32768 for r in rows), "prompt length")
    return dict(zip(KEYS, rows))


def compare(native, trial):
    require(set(native) == set(trial) == set(KEYS), "missing or extra requests")
    mismatches = []
    for key in KEYS:
        first, second = native[key], trial[key]
        require(first["request_sha256"] == second["request_sha256"], f"request hash {key}")
        require(first["apc"] == second["apc"], f"APC {key}")
        left, right = first["output_token_ids"], second["output_token_ids"]
        require(all(len(ids) == 512 and all(type(t) is int and t >= 0 for t in ids)
                    for ids in (left, right)), f"incomplete ID vector {key}")
        diff = [i for i, (x, y) in enumerate(zip(left, right)) if x != y]
        if diff:
            i = diff[0]
            mismatches.append(dict(key=key, position=i+1, native=left[i], candidate=right[i],
                                   prefix_sha256=digest(left[:i]), differing_positions=len(diff)))
    mismatches.sort(key=lambda row: (row["position"], KEYS.index(row["key"])))
    return dict(stream_matches=34-len(mismatches), full_token_match=not mismatches,
                first_difference=mismatches[0] if mismatches else None, mismatches=mismatches)


def command(argv):
    """Pin shape, scheduling and MTP1. Match the rest byte-for-byte except the port."""
    def value(flag):
        require(argv.count(flag) == 1, flag)
        return argv[argv.index(flag)+1]

    fixed = {"--host": "127.0.0.1", "--served-model-name": "qwen38-27b",
             "--tensor-parallel-size": "4", "--seed": "0", "--max-model-len": "33280",
             "--max-num-batched-tokens": "8064", "--max-num-seqs": "32",
             "--gpu-memory-utilization": "0.94", "--dtype": "bfloat16",
             "--mamba-cache-mode": "align", "--mamba-ssm-cache-dtype": "float32",
             "--kv-cache-dtype": "auto"}
    require(all(value(flag) == val for flag, val in fixed.items()), "native settings")
    for flag in ("--enable-prefix-caching", "--enable-prompt-tokens-details", "--enforce-eager",
                 "--enable-chunked-prefill", "--no-async-scheduling", "--language-model-only"):
        require(argv.count(flag) == 1, flag)
    require(json.loads(value("--speculative-config")) ==
            {"method": "qwen3_5_mtp", "num_speculative_tokens": 1}, "not native MTP1")
    require(0 < int(value("--port")) < 65536, "port")
    normalized = list(argv)
    normalized[argv.index("--port")+1] = "<port>"
    return normalized


def locate(path):
    roots = [p for p in (path, path/"native", path/"candidate")
             if (p/"client"/"CLIENT_RESULT.json").is_file()]
    require(len(roots) == 1, f"need one complete client arm in {path}")
    root = roots[0].resolve()
    stage = root if (root/"exit_code").is_file() else root.parent
    require((stage/"exit_code").read_text().strip() == "0", "unclosed or failed MAIN stage")
    return root


def audit_arm(root, prompts, reader, native, *, plan=None):
    argv = command((read(root/"ENTRY_PLAN.json") if plan is None else plan)["argv"])
    cleanup = read(root/"CLEANUP.json")
    require(not cleanup["members_after"] and cleanup["server_exit_code"] == 0, "server cleanup")
    prefix = read(root/"PREFIX_REUSE.json")
    require(prefix["observed_reuse_tokens"] == 16128 and prefix["verified_positive_reuse"] is True,
            "missing positive APC proof")
    alignment = prefix["cache_alignment"]
    require(alignment["conservative_shared_prefix_floor"] == 16128
            and alignment["group_sizes"] == [[896, 896, 896, 896]]
            and alignment["logged_scheduler_lcm"] == [896]
            and alignment["server_log_receipts"], "APC alignment")
    client = root/"client"
    geometry = read(client/"NATIVE_ITERATION_GEOMETRY.json")
    require(geometry["complete_streams"] == 34 and geometry["peak_actual_generation_width"] == 32
            and 0 < geometry["pure_stock_MTP1_BS32_64_ticks"] <= geometry["observed_bs32_iterations"],
            "no observed 32-request 64-row MTP1 step")
    summary = read(client/"CLIENT_RESULT.json")
    require(len(summary["warmups"]) == 2 and len(summary["measured"]) == 32, "client count")
    rows, responses, raw_sse = {}, set(), {}
    for key, summary_row in zip(KEYS, summary["warmups"] + summary["measured"]):
        verified = reader.exact_request(client, key, prompts[key], "qwen38-27b", summary_row)
        req = client/key
        raw = read(req/"receipt.json")
        raw_sse[key] = sha((req/"response.sse").read_bytes())
        require(raw["sse_sha256"] == raw_sse[key] and raw["key"] == key and raw["http_status"] == 200
                and not raw["error"] and raw["response_id"] == verified["response_id"]
                and raw["finish_reasons"] == ["length"], f"raw receipt {key}")
        require(isinstance(raw["usage"], list) and len(raw["usage"]) == 1, f"final usage {key}")
        usage = raw["usage"][0]
        require(usage["prompt_tokens"] == 32768 and usage["completion_tokens"] == 512, f"usage {key}")
        apc = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        # The second warmup shares additional complete 896-token APC blocks.
        expected_apc = 32256 if key == "warmup-01" else 16128
        require(apc == expected_apc, f"unexpected APC {key}")
        require(re.fullmatch("[0-9a-f]{64}", raw["request_sha256"]), f"request SHA {key}")
        ids = raw["output_token_ids"]
        require(len(ids) == 512 and all(type(t) is int and t >= 0 for t in ids), f"token IDs {key}")
        require(raw["response_id"] and raw["response_id"] not in responses, f"duplicate response {key}")
        responses.add(raw["response_id"])
        rows[key] = {**verified, "apc": apc, "output_token_ids": ids, "request_sha256": raw["request_sha256"]}
    measured = [rows[key] for key in KEYS[2:]]
    require(rows[KEYS[0]]["done_ns"] <= rows[KEYS[1]]["submit_ns"]
            and rows[KEYS[1]]["done_ns"] <= min(r["submit_ns"] for r in measured), "warmup overlap")
    require(reader.peak_inflight(measured) == 32, "client peak below 32")
    require(any(r["apc"] == 16128 for r in measured), "no measured APC observed")
    wall = (max(r["done_ns"] for r in measured) - min(r["submit_ns"] for r in measured)) / 1e9
    latencies = sorted((r["done_ns"] - r["submit_ns"])/1e9 for r in measured)
    metrics = dict(output_tokens_per_second=16384/wall,
                   mean_ttft_ms=statistics.fmean(r["ttft_ns"]/1e6 for r in measured),
                   mean_tpot_ms=statistics.fmean(float(r["tpot_ns"])/1e6 for r in measured))
    result = root/"NATIVE_RAW_ARM_RESULT.json"
    if native or result.exists():
        receipt = read(result)
        require(receipt["complete"] is True, "incomplete raw arm")
        if native:
            require(receipt["candidate_activated"] is False, "contaminated native control")
        require(all(math.isclose(v, receipt["metrics"][k], rel_tol=0, abs_tol=1e-8)
                    for k, v in metrics.items()), "inconsistent timing summary")
    stats = dict(root=root.name, streams=34, measured=32, observed_prefix_tokens=16128,
                 alignment_tokens=896, pure_bs32_ticks=geometry["pure_stock_MTP1_BS32_64_ticks"],
                 apc_usage=dict(Counter(str(row["apc"]) for row in measured)),
                 sse_index_sha256=digest(raw_sse), output_ids_sha256=digest([r["output_token_ids"] for r in rows.values()]),
                 wall_s=wall, mean_e2e_s=statistics.fmean(latencies), p95_e2e_s=latencies[30], **metrics)
    return rows, argv, stats


def handoff(row, hit):
    """Recognize only the full-layer readback format. Other modes need their own reader."""
    start = hit["segment_start"] + 8
    n = hit["skipped_rows"]
    require(row["hit"] is True and row["written"] is True and row["decode_handoff"] is True
            and row["native_decode_position"] == 32768 and row["hypic_prefill_end"] == hit["stage_end"]
            and row["segment_sha256"] == hit["segment_sha256"] and row["body_tokens"] == n
            and row["global_body_start"] == start and row["local_body_start"] == 8
            and row["logical_positions"] == list(range(start, start+n)), "handoff geometry")
    h = row["cache_write_sha256"]
    require(re.fullmatch("[0-9a-f]{64}", h) and h == row["cache_write_readback_sha256"], "cache write")
    pos = hit["stage_end"]
    for step in row["native_prefill_handoffs"]:
        require(step["logical_start"] == pos and step["rows"] > 0 and step["before_sha256"] == h
                and re.fullmatch("[0-9a-f]{64}", step["after_sha256"]), "broken handoff")
        h = step["after_sha256"]
        pos += step["rows"]
    require(pos == 32768 and h == row["decode_handoff_sha256"] == row["decode_readback_sha256"], "decode readback")
    if row["layer"] in hit["fa_layers"]:
        require(row["kind"] == "fa" and row["physical_slots"] == row["decode_physical_slots"]
                and len(row["physical_slots"]) == len(set(row["physical_slots"])) == n, "FA pages")
    else:
        require(row["kind"] == "gdn" and min(row["state_slot"], row["decode_state_slot"]) > 0, "GDN slots")


# Qwen3.8 BF16, TP4. The 256-row document starts after 18 aligned APC blocks.
BEGIN, END = 16128, 16384
WIDTHS = {"input_layernorm": 5120, "in_proj_qkvz": 4096, "in_proj_ba": 24}


def projection_rank(records, ids, prompts, rows, *, timed=False):
    """Require one approved warm before use. Validate every complete prefill frame."""
    document = prompts[KEYS[0]][BEGIN:END]
    require(len(document) == END-BEGIN and all(p[BEGIN:END] == document for p in prompts.values()),
            "unexpected public document")
    segment = digest(document)
    require(records and records[0]["event"] == "warm", "missing projection warm")
    warm = records[0]
    modules = warm["modules"]
    require(warm["request_id"] == "shared-apc-tail" and warm["request_id"] not in ids
            and warm["segment_start"] == 0 and warm["admitted"] is True and warm["finite"] is True
            and warm["chunks"] == 1 and 0 < warm["capsule_bytes"] <= warm["cache_bytes"] <= warm["cache_max_bytes"]
            and sorted(modules) == sorted(WIDTHS),
            "projection warm contract")
    require(all(r["layer"] == 0 and r["segment_sha256"] == segment and r["segment_length"] == len(document)
                for r in records), "different projection layer or document")
    index, route = 1, []
    occupied = {}
    while index < len(records):
        n = records[index]["input_batch_requests"]
        count = records[index]["frame_rows"]
        require(type(n) is int and 1 <= n <= 32 and type(count) is int and 1 <= count <= 8064
                and index+n <= len(records), "invalid projection frame size")
        frame = records[index:index+n]
        # With one 256-row warm chunk, wide GEMMs may be reused only when
        # their exact original row count is retained and no fresh row remains.
        wide = count == len(document) and sum(r["projection_rows_reused"] for r in frame) == count
        expected = sorted(modules) if wide else ["input_layernorm"]
        previous_end, keys = 0, set()
        for hit in frame:
            rid = hit["request_id"]
            require(rid in ids, "unbound HTTP projection request")
            key = ids[rid]
            start, end, packed = hit["logical_start"], hit["logical_end"], hit["packed_start"]
            length = end-start
            require(hit["event"] == "hit" and hit["segment_start"] == BEGIN and key not in keys
                    and hit["input_batch_requests"] == n and hit["frame_rows"] == count
                    and all(type(i) is int for i in (start, end, packed, hit["projection_rows_reused"]))
                    and BEGIN <= start < end <= END and length == hit["projection_rows_reused"]
                    and (rows[key]["apc"] or 0) <= start and previous_end <= packed <= count-length
                    and start >= occupied.get(key, BEGIN), "overlapping or invalid projection span")
            require(hit["wide_reuse"] is wide and isinstance(hit["reused_modules"], list)
                    and sorted(hit["reused_modules"]) == expected, "projection module set")
            if timed:
                require(hit["verified"] is False and hit["exact"] is None
                        and hit["modules"] == hit["reused_modules"], "timed frame contains verification")
            else:
                require(hit["verified"] is True and hit["exact"] is True and isinstance(hit["modules"], dict)
                        and sorted(hit["modules"]) == expected, "projection exactness gate")
                for name in expected:
                    proof = hit["modules"][name]
                    require(proof["shape"] == [count, WIDTHS[name]] and proof["exact"] is True
                            and type(proof["differing_values"]) is int and proof["differing_values"] == 0,
                            f"projection comparison {key} {name}")
            keys.add(key)
            occupied[key], previous_end = end, packed+length
            route.append((key, start, end, packed, count, n, tuple(expected)))
        index += n
    return (warm["request_id"], segment, tuple(sorted(modules)), warm["capsule_bytes"], route)


def projection_summary(route, actual, source):
    warm_id, segment, modules, size, spans = route
    norm, projected, by_module, warmups = Counter(), Counter(), Counter(), set()
    for key, start, end, _, _, _, reused in spans:
        if key.startswith("warmup-"):
            warmups.add(key)
            continue
        # The producer's projection_rows_reused is a span length even when
        # only RMSNorm fires. Credit linear maps only on verified wide frames.
        norm[key] += end-start
        if "in_proj_qkvz" in reused:
            projected[key] += end-start
        for name in reused:
            by_module[name] += end-start
    status = "ZERO_MEASURED_HITS" if not norm else (
        "SOURCE_UNPINNED" if not source else (
            "VERIFIED_L0_NORM_AND_PROJECTIONS" if projected else "VERIFIED_L0_NORM_ONLY"))
    return dict(status=status, source_sha256=actual, runtime_mode="projection", layer=0,
                segment_sha256=segment, warm_request_id=warm_id, warmed_modules=modules, capsule_bytes_per_rank=size,
                measured_requests_hit=len(norm), norm_rows_reused=sum(norm.values()),
                measured_norm_rows_by_key=dict(norm), projection_rows_reused=sum(projected.values()),
                measured_projection_rows_by_key=dict(projected), measured_rows_per_module=dict(by_module),
                warmup_requests_hit=len(warmups), skipped_measured_rows=0, full_prefill_handoff=False,
                state_handoff="native recurrence and KV ownership, no HYPIC state handoff")


def coverage(workers, rows, prompts, source, *, timed=False):
    """Count genuine HYPIC rows once across ranks. APC alone never gives credit."""
    ids = {sha((v["response_id"]+"-0").encode()): k for k, v in rows.items()}
    identities, routes, pids, modes = set(), [], set(), set()
    for rank in range(4):
        w = read(workers/f"worker-{rank}.json")
        require(w["rank"] == rank and w["physical_npu"] == rank+2 and w["adapter"] == "0.30.0"
                and w["mtp"] is True and w["model_config_sha256"] == MODEL and w["upstream"] == UPSTREAM
                and w["serving_pid"] > 0 and re.fullmatch("[0-9a-f]{64}", w["source_sha256"])
                and len(w["gdn_layers"]) == 48 and len(w["fa_layers"]) == 16
                and sorted(w["gdn_layers"]+w["fa_layers"]) == list(range(64)), "worker identity")
        mode = w.get("mode", "v2p2")
        modes.add(mode)
        require(len(modes) == 1 and mode in ("projection", "v2p2"), "TP mode mismatch")
        identities.add(w["source_sha256"])
        pids.add(w["serving_pid"])

        def records(name):
            path = workers/f"{name}-{rank}.jsonl"
            if path.exists():
                with path.open() as stream:
                    for line in stream:
                        row = json.loads(line)
                        require(all(row[k] == w[k] for k in ("physical_npu", "rank", "serving_pid", "source_sha256")),
                                "detached worker receipt")
                        yield row

        if mode == "projection":
            require(0 in w["gdn_layers"] and not any((workers/f"{name}-{rank}.jsonl").exists()
                                                     for name in ("warm", "hit", "rank")), "mixed reuse modes")
            routes.append(projection_rank(list(records("projection")), ids, prompts, rows, timed=timed))
            continue
        require(not timed, "expected layer-zero projection mode")
        require(not (workers/f"projection-{rank}.jsonl").exists(), "unexpected projection receipt")
        warmed = {r["segment_sha256"] for r in records("warm") if r["admitted"] is True
                  and r["cache_bytes"] <= r["cache_max_bytes"]}
        hits, route = {}, {}
        for hit in records("hit"):
            rid = hit["request_id"]
            require(rid in ids and rid not in hits, "unknown or repeated hit")
            key = ids[rid]
            start, width = hit["segment_start"], hit["segment_length"]
            segment = digest(prompts[key][start:start+width])
            prefix = hit["native_prefix_tokens"]
            require(segment == hit["segment_sha256"] and segment in warmed
                    and (rows[key]["apc"] is None or rows[key]["apc"] == prefix)
                    and 0 <= prefix <= hit["prefill_start_tokens"] <= start
                    and start+width < hit["stage_end"] <= 32768 and width > 8
                    and hit["skipped_rows"] == width-8 and hit["input_batch_native_decodes"] == 0
                    and hit["batch_compaction"] and hit["readback_enabled"]
                    and hit["gdn_layers"] == w["gdn_layers"] and hit["fa_layers"] == w["fa_layers"],
                    "unverified reuse")
            hits[rid] = hit
            route[key] = (start, width, hit["stage_end"], prefix)
        observed = set()
        for row in records("rank"):
            rid = row["request_id"]
            pair = (rid, row["layer"])
            require(rid in hits and pair not in observed, "duplicate or unknown handoff")
            handoff(row, hits[rid])
            observed.add(pair)
        require(observed == {(r, i) for r in hits for i in range(64)}, "incomplete handoff")
        routes.append(route)
    require(len(pids) == 4 and len(identities) == 1 and all(r == routes[0] for r in routes), "TP disagreement")
    actual = identities.pop()
    if source:
        require(actual == source, "unexpected plugin source")
    if modes == {"projection"}:
        summary = projection_summary(routes[0], actual, source)
        if timed:
            summary["status"] = summary["status"].replace("VERIFIED_", "OBSERVED_")
            summary["per_value_verified"] = False
        return summary
    measured = {k: v[1]-8 for k, v in routes[0].items() if k.startswith("request-")}
    status = "ZERO_MEASURED_HITS" if not measured else ("SOURCE_UNPINNED" if not source else "VERIFIED_HANDOFF")
    return dict(status=status, source_sha256=actual, mode="v2p2", full_prefill_handoff=bool(measured),
                measured_requests_hit=len(measured),
                skipped_measured_rows=sum(measured.values()), skipped_by_key=measured,
                warmup_requests_hit=len(routes[0])-len(measured))


def verdict(comparison, status):
    if not comparison["full_token_match"]:
        return 2
    return 0 if status in ("VERIFIED_HANDOFF", "VERIFIED_L0_NORM_ONLY", "VERIFIED_L0_NORM_AND_PROJECTIONS") else 3


def audit(args):
    control, trial = locate(args.native), locate(args.candidate)
    require(control != trial and not (control/"client").samefile(trial/"client"), "same arm twice")
    prompts, reader = freeze(args.inputs), load_reader(args.tools)
    reference, command_a, native = audit_arm(control, prompts, reader, True)
    rows, command_b, candidate = audit_arm(trial, prompts, reader, False)
    require(command_a == command_b, "different server argv")
    require(all(reference[k]["submit_ns"] != rows[k]["submit_ns"] for k in KEYS), "reused client timestamps")
    comparison = compare(reference, rows)
    try:
        workers = args.workers
        if not workers:
            folders = [p for p in (trial/"workers", trial.parent/"workers") if p.is_dir()]
            require(len(folders) == 1, "missing or ambiguous workers directory")
            workers = folders[0]
        scope = coverage(workers, rows, prompts, args.source_sha256)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        # Keep the independent stream comparison visible even with an unknown hook.
        scope = dict(status="UNVERIFIED_OR_UNKNOWN_RECEIPTS", reason=str(exc))
    return dict(**comparison, frozen_input_sha256=INPUT, native=native, candidate=candidate,
                hypic=scope, formal_accepted=False, diagnostic_only=True,
                numerical_gate="requires separate native/reference state checks",
                determinism="requires separate repeated arms")


def test_projection():
    doc = list(range(256))
    prompts = dict.fromkeys(KEYS, [0]*BEGIN + doc)
    common = dict(layer=0, segment_sha256=digest(doc), segment_length=len(doc))
    warm = dict(**common, request_id="shared-apc-tail", event="warm", segment_start=0, admitted=True,
                finite=True, chunks=1, capsule_bytes=1024, cache_bytes=1024, cache_max_bytes=2048,
                modules=list(WIDTHS))
    hit = dict(**common, request_id="test", event="hit", segment_start=BEGIN, frame_rows=8064,
               input_batch_requests=1, logical_start=BEGIN, logical_end=END, packed_start=0,
               projection_rows_reused=256, wide_reuse=False, exact=True, verified=True,
               reused_modules=["input_layernorm"],
               modules={"input_layernorm": dict(shape=[8064, 5120], exact=True, differing_values=0)})

    def verify(records):
        route = projection_rank(records, {"test": KEYS[2]}, prompts, {KEYS[2]: {"apc": BEGIN}})
        return projection_summary(route, "pinned", "pinned")

    result = verify([warm, hit])
    require(result["status"] == "VERIFIED_L0_NORM_ONLY" and result["projection_rows_reused"] == 0
            and result["measured_rows_per_module"] == {"input_layernorm": 256}
            and result["norm_rows_reused"] == 256 and not result["measured_projection_rows_by_key"]
            and result["skipped_measured_rows"] == 0 and not result["full_prefill_handoff"], "norm-only scope")
    wide = dict(hit, frame_rows=256, wide_reuse=True, reused_modules=list(WIDTHS),
                modules={k: dict(shape=[256, v], exact=True, differing_values=0) for k, v in WIDTHS.items()})
    result = verify([warm, wide])
    require(result["status"] == "VERIFIED_L0_NORM_AND_PROJECTIONS"
            and result["projection_rows_reused"] == result["norm_rows_reused"] == 256
            and result["measured_rows_per_module"] == dict.fromkeys(WIDTHS, 256)
            and result["skipped_measured_rows"] == 0 and not result["full_prefill_handoff"], "wide L0 scope")
    require(verify([warm])["status"] == "ZERO_MEASURED_HITS", "warm is not a hit")
    for bad in ([warm, hit, hit], [dict(warm, admitted=False), hit], [warm, dict(hit, exact=False)],
                [warm, dict(hit, projection_rows_reused=255)], [warm, dict(hit, request_id="other")],
                [warm, dict(hit, reused_modules=list(WIDTHS))],
                [warm, dict(hit, modules={"input_layernorm": dict(shape=[8064, 5120], exact=True, differing_values=1)})],
                [warm, dict(hit, modules={"input_layernorm": dict(shape=[8064, 24], exact=True, differing_values=0)})],
                [warm, dict(wide, frame_rows=8064)], [warm, dict(wide, reused_modules=["input_layernorm"])]):
        try:
            verify(bad)
        except ValueError:
            continue
        raise AssertionError("accepted invalid L0 receipts")


def self_test():
    test_projection()
    sample = {key: dict(request_sha256=digest(key), apc=16128, output_token_ids=list(range(512)))
              for key in KEYS}
    trial = json.loads(json.dumps(sample))
    require(verdict(compare(sample, trial), "ZERO_MEASURED_HITS") == 3, "no takeover")
    require(verdict(compare(sample, trial), "VERIFIED_HANDOFF") == 0, "matching controls")
    trial["warmup-01"]["output_token_ids"][511] = 1001
    trial["request-15"]["output_token_ids"][21] = 1002
    result = compare(sample, trial)
    require(result["stream_matches"] == 32 and result["first_difference"]["position"] == 22
            and result["first_difference"]["key"] == "request-15"
            and verdict(result, "VERIFIED_HANDOFF") == 2, "wrong first difference")
    for field, value in (("apc", 0), ("request_sha256", "bad"), ("output_token_ids", [1]*511)):
        corrupt = {**trial, "warmup-00": {**trial["warmup-00"], field: value}}
        try:
            compare(sample, corrupt)
        except ValueError:
            continue
        raise AssertionError(f"accepted corrupted {field}")
    print("PASS: synthetic warmup, APC, hash, length, first difference, norm-only, wide projection and zero hits")


def main():
    if sys.argv[1:] == ["--self-test"]:
        self_test()
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("native", "candidate", "inputs", "tools"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=Path)
    parser.add_argument("--source-sha256", help="expected candidate worker source fingerprint, required for hit credit")
    args = parser.parse_args()
    try:
        result = audit(args)
    except (OSError, ValueError, TypeError, KeyError, IndexError, AssertionError, ImportError) as exc:
        print(json.dumps(dict(error=str(exc), formal_accepted=False)), file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return verdict(result, result["hypic"]["status"])


if __name__ == "__main__":
    sys.exit(main())
