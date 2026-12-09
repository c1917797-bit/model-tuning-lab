"""Screen matched cold and cross-position hot vLLM completion requests.

Run against separately launched, comparable services. The first manifest case
populates a fresh cache, subsequent cases reuse the same interior token span.
The benchmark preserves a descriptive result even without serving receipts.

Manifest fields: model, max_tokens, optional warmups (prompt token-ID arrays),
and cases (id, prompt_token_ids, segment_start and segment_length). Each case
must carry the same interior token span. Supply the cold case followed by two
or more hot cases at offsets different from the cold one.

Candidate completions carry hypic_case_id, hypic_probe_id, hypic_segment_start
and hypic_segment_length in vllm_xargs. Serving receipts are JSONL with one row
per measured request/rank: request_id (the hypic_probe_id), rank, source_sha256,
segment_start, segment_length, segment_sha256 (compact token-ID JSON),
and skipped_tokens. Use a fresh cache per arm and a new pair for each order.

For a native prefix-cache comparison record two external arm profiles with
schema hypic-http-arm/v1, arm (native or candidate), prefix_cache_enabled
(true for both), hypic_enabled (candidate only), and identical common
objects. The candidate profile also carries source_sha256. Required common
fields are model_revision, tokenizer_revision, image_digest, runtime,
device_topology, tp, dtype, scheduler, and max_model_len. Include all relevant
runtime knobs in common for exact comparison. Profile assertions describe the
launch; usage counters independently show whether the control returned any
cached prompt tokens.

On one physical TP group, run --capture-arm twice with the same --pair-id,
launching a fresh service for each arm. Give each capture its own --capture-path;
they contain generated token IDs. After both finish, use --reduce-native and
--reduce-candidate to produce one report with no running services. Reduction
requires the original workload and launch profile documents and rejects stale
or overlapping captures.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import time
from typing import Optional
import urllib.request
import uuid


@dataclass(frozen=True)
class Case:
    id: str
    prompt: list
    start: int
    length: int

    @property
    def segment(self):
        return self.prompt[self.start:self.start + self.length]


def encode(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=True).encode()


def digest(value):
    return hashlib.sha256(encode(value)).hexdigest()


def positive_int(value):
    return type(value) is int and value > 0


def token_ids(value):
    return isinstance(value, list) and bool(value) and all(type(token) is int and token >= 0 for token in value)


def load_manifest(data):
    manifest = json.loads(data)
    model = manifest["model"]
    max_tokens = manifest["max_tokens"]
    warmups = manifest.get("warmups", [])
    if not isinstance(model, str) or not model or not positive_int(max_tokens) or max_tokens < 2:
        raise ValueError("manifest must specify the model and max_tokens >= 2")
    if not isinstance(warmups, list) or not all(token_ids(prompt) for prompt in warmups):
        raise ValueError("warmups must be arrays of prompt token IDs")
    cases = []
    for row in manifest["cases"]:
        case = Case(row["id"], row["prompt_token_ids"], row["segment_start"], row["segment_length"])
        if not isinstance(case.id, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", case.id):
            raise ValueError("case IDs must use letters, digits, hyphens or underscores")
        if (not token_ids(case.prompt) or not positive_int(case.start) or not positive_int(case.length)
                or case.start + case.length >= len(case.prompt)):
            raise ValueError(f"{case.id} must contain an interior segment and an uncached query")
        cases.append(case)
    if len(cases) < 3 or len({case.id for case in cases}) != len(cases):
        raise ValueError("supply a unique cold case and at least two unique hot cases")
    segment = cases[0].segment
    if any(case.segment != segment for case in cases):
        raise ValueError("every case must contain the same token IDs at its declared segment span")
    if len({case.start for case in cases[1:]}) < 2 or any(case.start == cases[0].start for case in cases[1:]):
        raise ValueError("supply two distinct hot positions, both different from the cold position")
    if len({tuple(case.prompt) for case in cases}) != len(cases):
        raise ValueError("cases must not repeat whole prompts")
    return model, max_tokens, warmups, cases


@dataclass(frozen=True)
class Completion:
    request_id: str
    start: float
    first_token: float
    last_token: float
    done: float
    tokens: list
    cached_prompt_tokens: Optional[int] = None


def complete(endpoint, model, prompt, max_tokens, request_id, timeout, case=None):
    body = {
        "model": model,
        "prompt": prompt,
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": 0.0,
        "seed": 0,
        "ignore_eos": True,
        "max_tokens": max_tokens,
        "return_token_ids": True,
    }
    if case is not None:
        body["vllm_xargs"] = {
            "hypic_case_id": case.id,
            "hypic_probe_id": request_id,
            "hypic_segment_start": case.start,
            "hypic_segment_length": case.length,
        }
    request = urllib.request.Request(
        endpoint, data=encode(body), headers={"Content-Type": "application/json", "X-Request-Id": request_id}
    )
    starts = time.perf_counter()
    first_token = last_token = done = None
    usage = finish_reason = None
    emitted = []
    with urllib.request.urlopen(request, timeout=timeout) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            now = time.perf_counter()
            payload = line[5:].strip()
            if payload == b"[DONE]":
                done = now
                break
            chunk = json.loads(payload)
            if chunk.get("error"):
                raise ValueError(f"{request_id} returned an SSE error: {chunk['error']}")
            if chunk.get("usage") is not None:
                usage = chunk["usage"]
            for choice in chunk.get("choices", []):
                if choice["index"] != 0:
                    raise ValueError(f"{request_id} returned an unexpected completion index")
                tokens = choice.get("token_ids") or []
                if tokens:
                    if not token_ids(tokens):
                        raise ValueError(f"{request_id} produced malformed generated IDs")
                    if first_token is None:
                        first_token = now
                    last_token = now
                    emitted.extend(tokens)
                if choice.get("finish_reason") is not None:
                    finish_reason = choice["finish_reason"]
    if (done is None or usage is None or len(emitted) != max_tokens or finish_reason != "length"
            or usage["completion_tokens"] != max_tokens or usage["prompt_tokens"] != len(prompt)):
        raise ValueError(
            f"{request_id} requires complete SSE, exact prompt/output usage, "
            f"{max_tokens} generated IDs and finish_reason=length"
        )
    prompt_details = usage.get("prompt_tokens_details")
    cached = prompt_details.get("cached_tokens") if isinstance(prompt_details, dict) else None
    if cached is not None and (type(cached) is not int or not 0 <= cached <= len(prompt)):
        raise ValueError(f"{request_id} produced malformed cached prompt usage")
    return Completion(request_id, starts, first_token, last_token, done, emitted, cached)


def metrics(completions):
    wall = max(row.done for row in completions) - min(row.start for row in completions)
    latency = [(row.done - row.start) * 1000 for row in completions]
    return {
        "requests": len(completions),
        "output_tokens": sum(len(row.tokens) for row in completions),
        "wall_s": wall,
        "output_tokens_per_second": sum(len(row.tokens) for row in completions) / wall,
        "mean_ttft_ms": statistics.mean((row.first_token - row.start) * 1000 for row in completions),
        "mean_tpot_ms": statistics.mean(
            (row.last_token - row.first_token) * 1000 / (len(row.tokens) - 1) for row in completions
        ),
        "mean_e2e_ms": statistics.mean(latency),
        "p95_e2e_ms": sorted(latency)[math.ceil(0.95 * len(latency)) - 1],
    }


def run_arm(args, endpoint, model, max_tokens, warmups, cases, candidate, run_id):
    arm = "candidate" if candidate else "native"
    for index, prompt in enumerate(warmups):
        complete(endpoint, model, prompt, max_tokens, f"{run_id}-{arm}-warmup-{index}", args.timeout)

    def run(case):
        return complete(endpoint, model, case.prompt, max_tokens, f"{run_id}-{arm}-{case.id}",
                        args.timeout, case=case if candidate else None)

    cold = run(cases[0])
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        hot = list(pool.map(run, cases[1:]))
    return cold, hot


def check_receipts(path, cases, ids, ranks, source_hash):
    if not isinstance(source_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", source_hash):
        return {"verified": False, "reason": "serving receipts require an identified source SHA-256"}
    by_id = dict(zip(ids, cases))
    expected_ranks = set(range(ranks))
    rows = {request_id: {} for request_id in ids}
    try:
        data = path.read_bytes()
        lines = data.decode("utf-8").splitlines()
    except (OSError, UnicodeError) as error:
        return {"verified": False, "reason": f"could not read serving receipts: {error}"}
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            receipt = json.loads(line)
        except ValueError:
            return {"verified": False, "reason": f"malformed JSON in receipt line {line_number}"}
        if not isinstance(receipt, dict) or not isinstance(receipt.get("request_id"), str):
            return {"verified": False, "reason": f"receipt line {line_number} lacks a request ID"}
        request_id = receipt.get("request_id")
        if request_id not in by_id:
            continue
        case = by_id[request_id]
        rank = receipt.get("rank")
        skipped = receipt.get("skipped_tokens")
        if type(rank) is not int or rank not in expected_ranks:
            return {"verified": False, "reason": f"invalid rank on receipt line {line_number}"}
        if rank in rows[request_id]:
            return {"verified": False, "reason": f"duplicate receipt for {request_id}, rank {rank}"}
        if receipt.get("source_sha256") != source_hash:
            return {"verified": False, "reason": f"source hash mismatch for {request_id}, rank {rank}"}
        if (type(receipt.get("segment_start")) is not int or receipt["segment_start"] != case.start
                or type(receipt.get("segment_length")) is not int or receipt["segment_length"] != case.length
                or receipt.get("segment_sha256") != digest(case.segment)):
            return {"verified": False, "reason": f"segment identity mismatch for {request_id}, rank {rank}"}
        if type(skipped) is not int or not 0 <= skipped < case.length:
            return {"verified": False, "reason": f"invalid skipped token count for {request_id}, rank {rank}"}
        rows[request_id][rank] = skipped
    counts = {}
    for index, request_id in enumerate(ids):
        observed = rows[request_id]
        skips = set(observed.values())
        missing = sorted(expected_ranks - observed.keys())
        if missing:
            return {"verified": False, "reason": f"missing ranks {missing} for {request_id}"}
        if len(skips) != 1:
            return {"verified": False, "reason": f"rank skip counts disagree for {request_id}"}
        if (0 in skips) != (index == 0):
            phase = "cold" if index == 0 else "hot"
            return {"verified": False, "reason": f"{phase} case {request_id} has unexpected skip count"}
        counts[request_id] = next(iter(skips))
    return {"verified": True, "source_sha256": source_hash, "receipt_sha256": hashlib.sha256(data).hexdigest(),
            "skipped_tokens_by_request": counts}


def compare_profiles(args):
    paths = (getattr(args, "native_profile", None), getattr(args, "candidate_profile", None))
    if paths == (None, None):
        return {"matched": False, "reason": "launch profiles unavailable"}
    if any(path is None for path in paths):
        raise ValueError("supply both --native-profile and --candidate-profile")
    common_required = {"model_revision", "tokenizer_revision", "image_digest", "runtime",
                       "device_topology", "tp", "dtype", "scheduler", "max_model_len"}
    payloads, profiles = [], []
    for name, path in zip(("native", "candidate"), paths):
        data = path.read_bytes()
        profile = json.loads(data)
        if (not isinstance(profile, dict) or profile.get("schema") != "hypic-http-arm/v1"
                or profile.get("arm") != name or profile.get("prefix_cache_enabled") is not True
                or profile.get("hypic_enabled") is not (name == "candidate")):
            raise ValueError(f"{name} profile must declare the matching arm, prefix caching and HYPIC policy")
        common = profile.get("common")
        if (not isinstance(common, dict) or not common_required <= common.keys()
                or any(common[key] in (None, "", [], {}) for key in common_required)
                or type(common["tp"]) is not int or common["tp"] != args.tp
                or not positive_int(common["max_model_len"])):
            raise ValueError(f"{name} profile requires all common runtime fields and matching TP")
        profiles.append(profile)
        payloads.append({"arm": name, "manifest_sha256": hashlib.sha256(data).hexdigest(),
                         "prefix_cache_declared_enabled": True, "hypic_declared_enabled": name == "candidate"})
    source_hash = profiles[1].get("source_sha256")
    if (not isinstance(source_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", source_hash)
            or args.source_sha256 is not None and source_hash != args.source_sha256):
        raise ValueError("candidate profile must declare the same SHA-256 used for serving receipts")
    if profiles[0]["common"] != profiles[1]["common"]:
        raise ValueError("arm profiles differ in common runtime settings")
    common_sha256 = hashlib.sha256(
        json.dumps(profiles[0]["common"], sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
    return {"matched": True, "basis": "declared_launch_profiles", "common_sha256": common_sha256,
            "candidate_source_sha256": source_hash, "max_model_len": profiles[0]["common"]["max_model_len"],
            "profiles": payloads}


def describe_completion(completion, include_generated_ids):
    data = {"request_id": completion.request_id,
            "generated_sha256": digest(completion.tokens),
            "generated_count": len(completion.tokens),
            "cached_prompt_tokens": completion.cached_prompt_tokens}
    if include_generated_ids:
        data["generated_ids"] = completion.tokens
    return data


def case_reports(cases, native, candidate, include_generated_ids):
    rows = []
    for index, (case, a, b) in enumerate(zip(cases, native, candidate)):
        # complete() has already required the same fixed output length.
        first_difference = next((i for i, (x, y) in enumerate(zip(a.tokens, b.tokens)) if x != y), None)
        difference = None
        if first_difference is not None:
            difference = {"output_token_index": first_difference, "absolute_token_index": len(case.prompt) + first_difference,
                          "native_token_id": a.tokens[first_difference], "candidate_token_id": b.tokens[first_difference]}
        rows.append({"case": case.id, "phase": "cold" if index == 0 else "hot",
                     "prompt_sha256": digest(case.prompt), "segment_sha256": digest(case.segment),
                     "segment_start": case.start, "segment_length": case.length,
                     "first_divergence": difference, "native": describe_completion(a, include_generated_ids),
                     "candidate": describe_completion(b, include_generated_ids)})
    return rows


def load_experiment(args):
    manifest_bytes = args.manifest.read_bytes()
    model, max_tokens, warmups, cases = load_manifest(manifest_bytes)
    profiles = compare_profiles(args)
    longest_prompt = max(len(prompt) for prompt in warmups + [case.prompt for case in cases])
    if profiles["matched"] and longest_prompt + max_tokens > profiles["max_model_len"]:
        raise ValueError("manifest prompt plus output exceeds matched arm context")
    return model, max_tokens, warmups, cases, profiles, hashlib.sha256(manifest_bytes).hexdigest()


def report(args):
    model, max_tokens, warmups, cases, profiles, manifest_sha256 = load_experiment(args)
    run_id = "hypic-" + uuid.uuid4().hex
    arms = {}
    for name in args.order.split(","):
        candidate = name == "candidate"
        endpoint = args.candidate_url if candidate else args.native_url
        arms[name] = run_arm(args, endpoint, model, max_tokens, warmups, cases, candidate, run_id)
    return reduce_arms(args, arms, model, max_tokens, cases, profiles, manifest_sha256, run_id, args.order)


def reduce_arms(args, arms, model, max_tokens, cases, profiles, manifest_sha256, run_id, order):
    cold_a, hot_a = arms["native"]
    cold_b, hot_b = arms["candidate"]
    candidate_ids = [cold_b.request_id] + [row.request_id for row in hot_b]
    proof = {"verified": False, "reason": "serving receipts unavailable"}
    if args.receipts is not None:
        source_hash = args.source_sha256 or profiles.get("candidate_source_sha256")
        proof = check_receipts(args.receipts, cases, candidate_ids, args.tp, source_hash)
    baseline, candidate = metrics(hot_a), metrics(hot_b)
    observed_deltas = {}
    for key in ("output_tokens_per_second", "mean_ttft_ms", "mean_tpot_ms", "mean_e2e_ms"):
        observed_deltas[key] = (candidate[key] / baseline[key] - 1) * 100 if baseline[key] else None
    prefix_usage = [row.cached_prompt_tokens for row in hot_a]
    comparable = profiles["matched"] and proof["verified"]
    return {
        "run_id": run_id,
        "manifest_sha256": manifest_sha256,
        "model": model,
        "max_tokens": max_tokens,
        "order": order,
        "concurrency": args.concurrency,
        "cold": {"native": metrics([cold_a]), "candidate": metrics([cold_b])},
        "hot": {"native": baseline, "candidate": candidate},
        "unattributed_hot_deltas_pct": None if comparable else observed_deltas,
        "candidate_hot_deltas_pct": observed_deltas if comparable else None,
        "launch_profiles": profiles,
        "native_hot_prefix_usage": {"observed_requests": sum(value is not None for value in prefix_usage),
                                    "requests_with_hits": sum((value or 0) > 0 for value in prefix_usage),
                                    "reported_cached_tokens": sum(value or 0 for value in prefix_usage)},
        "receipts": proof,
        "candidate_request_ids": candidate_ids,
        "hot_exact_generated_streams": sum(a.tokens == b.tokens for a, b in zip(hot_a, hot_b)),
        "cases": case_reports(cases, [cold_a, *hot_a], [cold_b, *hot_b], getattr(args, "include_generated_ids", False)),
        "formal_acceptance": False,
    }


def capture_arm(args):
    model, max_tokens, warmups, cases, profiles, manifest_sha256 = load_experiment(args)
    if not profiles["matched"]:
        raise ValueError("sequential capture requires both matched launch profiles")
    arm = args.capture_arm
    candidate = arm == "candidate"
    endpoint = args.candidate_url if candidate else args.native_url
    run_id = "hypic-" + uuid.uuid4().hex
    # Reserve the output first; failed captures remain invalid and inspectable.
    with args.capture_path.open("x", encoding="utf-8") as destination:
        started = time.time_ns()
        cold, hot = run_arm(args, endpoint, model, max_tokens, warmups, cases, candidate, run_id)
        finished = time.time_ns()
        capture = {"schema": "hypic-http-capture/v1", "arm": arm, "pair_id": args.pair_id,
                   "manifest_sha256": manifest_sha256, "launch_profiles": profiles,
                   "concurrency": args.concurrency, "started_ns": started, "finished_ns": finished,
                   "completions": [asdict(row) for row in [cold, *hot]]}
        json.dump(capture, destination, indent=2)
    return {"arm": arm, "pair_id": args.pair_id,
            "capture_sha256": hashlib.sha256(args.capture_path.read_bytes()).hexdigest(),
            "capture_path": str(args.capture_path), "requests": len(capture["completions"])}


def load_capture(path, arm, args, profiles, manifest_sha256, max_tokens, cases):
    raw = path.read_bytes()
    capture = json.loads(raw)
    identity = {"schema": "hypic-http-capture/v1", "arm": arm,
                "manifest_sha256": manifest_sha256, "launch_profiles": profiles, "concurrency": args.concurrency}
    if not isinstance(capture, dict) or any(capture.get(key) != value for key, value in identity.items()):
        raise ValueError(f"{arm} capture does not match the workload and launch profiles")
    start, end = capture.get("started_ns"), capture.get("finished_ns")
    rows = capture.get("completions")
    if (not positive_int(start) or not positive_int(end) or start >= end
            or not isinstance(capture.get("pair_id"), str) or not capture["pair_id"]
            or not isinstance(rows, list) or len(rows) != len(cases)):
        raise ValueError(f"{arm} capture is missing request or timing evidence")
    completions = []
    for row, case in zip(rows, cases):
        complete = Completion(**row)
        stamps = (complete.start, complete.first_token, complete.last_token, complete.done)
        cached = complete.cached_prompt_tokens
        if (not isinstance(complete.request_id, str) or not complete.request_id.endswith(f"-{arm}-{case.id}")
                or not token_ids(complete.tokens) or len(complete.tokens) != max_tokens
                or not all(type(value) in (float, int) and math.isfinite(value) for value in stamps)
                or not complete.start < complete.first_token <= complete.last_token < complete.done
                or cached is not None and (type(cached) is not int or not 0 <= cached <= len(case.prompt))):
            raise ValueError(f"{arm} capture has invalid completion data for {case.id}")
        completions.append(complete)
    return capture, (completions[0], completions[1:]), hashlib.sha256(raw).hexdigest()


def reduce_captures(args):
    model, max_tokens, _, cases, profiles, manifest_sha256 = load_experiment(args)
    if not profiles["matched"]:
        raise ValueError("sequential reduction requires both matched launch profiles")
    a, native, native_hash = load_capture(args.reduce_native, "native", args, profiles, manifest_sha256, max_tokens, cases)
    b, candidate, candidate_hash = load_capture(args.reduce_candidate, "candidate", args, profiles, manifest_sha256, max_tokens, cases)
    if a["pair_id"] != b["pair_id"]:
        raise ValueError("capture pair IDs differ")
    if a["finished_ns"] <= b["started_ns"]:
        order = "native,candidate"
    elif b["finished_ns"] <= a["started_ns"]:
        order = "candidate,native"
    else:
        raise ValueError("capture timing windows overlap")
    result = reduce_arms(args, {"native": native, "candidate": candidate}, model, max_tokens, cases, profiles,
                         manifest_sha256, a["pair_id"], order)
    result["captures_sha256"] = {"native": native_hash, "candidate": candidate_hash}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--native-url", help="native full /v1/completions URL")
    parser.add_argument("--candidate-url", help="candidate full /v1/completions URL")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--order", choices=("native,candidate", "candidate,native"), default="native,candidate")
    parser.add_argument("--receipts", type=Path)
    parser.add_argument("--source-sha256")
    parser.add_argument("--native-profile", type=Path, help="external native launch profile JSON")
    parser.add_argument("--candidate-profile", type=Path, help="external candidate launch profile JSON")
    parser.add_argument("--include-generated-ids", action="store_true", help="preserve full generated IDs in report")
    parser.add_argument("--tp", type=int, default=4)
    parser.add_argument("--capture-arm", choices=("native", "candidate"))
    parser.add_argument("--capture-path", type=Path, help="new single-arm raw JSON capture")
    parser.add_argument("--pair-id", help="shared identity for the two sequential arm captures")
    parser.add_argument("--reduce-native", type=Path)
    parser.add_argument("--reduce-candidate", type=Path)
    args = parser.parse_args()
    if args.concurrency <= 0 or args.tp <= 0 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("concurrency, timeout, and TP must be positive")
    if args.source_sha256 and not re.fullmatch(r"[0-9a-f]{64}", args.source_sha256):
        parser.error("--source-sha256 must be a lowercase SHA-256")
    if args.receipts and not (args.source_sha256 or args.candidate_profile):
        parser.error("--receipts requires a source SHA-256 or both launch profiles")
    if args.capture_arm:
        endpoint = args.candidate_url if args.capture_arm == "candidate" else args.native_url
        if not (endpoint and args.capture_path and args.pair_id) or args.reduce_native or args.reduce_candidate:
            parser.error("capture needs its arm URL, --capture-path and --pair-id")
        result = capture_arm(args)
    elif args.reduce_native or args.reduce_candidate:
        if not (args.reduce_native and args.reduce_candidate):
            parser.error("reduction needs both --reduce-native and --reduce-candidate")
        result = reduce_captures(args)
    else:
        if not args.native_url or not args.candidate_url or args.native_url == args.candidate_url:
            parser.error("use separate endpoints for an in-process dual-arm report")
        result = report(args)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
