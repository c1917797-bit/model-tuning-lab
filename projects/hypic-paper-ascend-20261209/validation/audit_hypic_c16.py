"""Independent C16/1024 reload audit. No framework, plugin or device imports.

Usage: python3 -B audit_hypic_c16.py --native-only A MANIFEST
       python3 -B audit_hypic_c16.py A B MANIFEST WHEEL
Success means the diagnostic could be read, not lossless or formal acceptance.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
from statistics import mean, median
from zipfile import ZipFile

from audit_hypic_34 import MODEL, UPSTREAM, digest, read, require, sha


FIXTURE = "82b82a0bf20f1838735983bd5f43216daeb203f72f5288e6c9c0dba481182932"
DOC = "93ba1ffd678a3f620f843019138ae6b380d907ff5115f8fa020c1eee43bd5110"
GRAPH = "8e1c269e331d005f1361acc5cec24402bff7ae39b75e952ea890da7812804955"
STOCK = "ascend,ascend_kv_connector,ascend_model_loader,ascend_service_profiling,ascend_model"
PLAN = "9a23d6d012a5472958b8d328217ddd07961dbf5b9ab6eaa47d4bf5a459df7d4d"
SIZES = [1, 2, 4, 8, 16]
KEYS = [f"case{i:02}" for i in range(1, 41)]
START = {k: 3200 + 64*i for i, k in enumerate(KEYS, 1)}


def fixture(path):
    raw = path.read_bytes()
    require(sha(raw) == FIXTURE, "wrong fixture")
    cases = json.loads(raw)["cases"]
    prompts = {k: cases[i]["prompt_token_ids"] for i, k in enumerate(KEYS, 1)}
    prefix = prompts["case01"][:3073]
    body = prompts["case01"][3264:3264+16384]
    require(digest(body) == DOC and all(len(p) == 32768 and p[:3072] == prefix[:3072]
            and p[START[k]:START[k]+16384] == body for k, p in prompts.items()), "document mismatch")
    return dict(prefix=prefix, warm=body, **prompts)


def wheel_hashes(path):
    source = hashlib.sha256()
    with ZipFile(path) as archive:
        files = archive.namelist()
        entry, = [name for name in files if name.endswith(".dist-info/entry_points.txt")]
        require(len(files) == len(set(files)) and all(name.startswith("hypic_ascend/")
                or name.startswith(entry.split("/")[0]+"/") for name in files), "unexpected wheel contents")
        require(b"hypic_ascend = hypic_ascend.plugin:register" in archive.read(entry), "entry point")
        modules = sorted(PurePosixPath(n) for n in files if n.endswith(".py"))
        require(PurePosixPath("hypic_ascend/core/gdn.py") in modules, "missing GDN")
        for module in modules:
            name = module.relative_to("hypic_ascend").as_posix()
            source.update(name.encode()+b"\0"+hashlib.sha256(archive.read(str(module))).digest())
    return source.hexdigest(), sha(path.read_bytes())


def command(argv):
    args = list(argv)

    def value(key):
        require(args.count(key) == 1, key)
        return args[args.index(key)+1]

    fixed = {"--host": "127.0.0.1", "--served-model-name": "qwen38-27b", "--dtype": "bfloat16",
             "--tensor-parallel-size": "4", "--seed": "0", "--max-model-len": "34816",
             "--max-num-seqs": "16", "--mamba-cache-mode": "align",
             "--mamba-ssm-cache-dtype": "float32", "--kv-cache-dtype": "auto"}
    flags = ("--enable-prefix-caching", "--enable-prompt-tokens-details", "--enable-chunked-prefill",
             "--language-model-only", "--async-scheduling")
    require(int(value("--block-size")) > 0 and all(value(k) == v for k, v in fixed.items()) and all(args.count(k) == 1 for k in flags)
            and 0 < int(value("--port")) < 65536 and int(value("--max-num-batched-tokens")) >= 20480
            and 0 < float(value("--gpu-memory-utilization")) < 1, "wrong C16 geometry")
    forbidden = {"--no-async-scheduling", "--speculative-config", "--num-speculative-tokens", "--enforce-eager"}
    require(not any(a.split("=")[0] in forbidden for a in args), "unexpected sync, eager or MTP option")
    cfg = json.loads(value("--compilation-config"))
    require(cfg.get("mode") in (0, 3) and cfg.get("pass_config", {}).get("enable_sp") is False and
            cfg["cudagraph_mode"] == "FULL_DECODE_ONLY" and cfg["cudagraph_capture_sizes"] == SIZES,
            "wrong graph mode or sizes")
    args[args.index("--port")+1] = "<port>"
    return args


def service(root, arm, hashes):
    require((root/"exit_code").read_text().strip() == "0", "incomplete MAIN stage")
    pid, cleanup, plan = (read(root/(k+".json")) for k in ("pid", "cleanup", "launch"))
    require(pid["pid"] == cleanup["pid"] > 0 and int(pid["start_ticks"]) > 0
            and cleanup["server_exit"] == 0, "server cleanup")
    active = arm == "B"
    require(plan["arm"] == arm and plan["mode"] == ("v2p2" if active else "native")
            and plan["plugins"] == STOCK + (",hypic_ascend" if active else "")
            and (plan["source_sha256"], plan["wheel_sha256"]) == hashes and plan["verify"] is False,
            "wrong arm, plugin, source or mode")
    require(active or not any((root/"workers").glob("*")), "unexpected native worker receipts")
    tasks = [["prefix", 3073, 1], ["warm", 16384, 1]] + [[k, 32768, 1024] for k in KEYS]
    require(plan["tasks"] == tasks and plan["manifest_sha256"] == FIXTURE
            and plan["origin_plan_sha256"] == PLAN, "wrong task list or input identity")
    ids = tuple(plan[k] for k in ("env_sha256", "launcher_sha256", "client_sha256"))
    require(all(re.fullmatch("[0-9a-f]{64}", item) for item in ids), "launch hashes")
    return command(plan["command"]), *ids


def stream(root, label, prompt, count):
    r = read(root/(label+".json"))
    request = (root/(label+".request")).read_bytes()
    expected = dict(prompt=prompt, model="qwen38-27b", temperature=0, seed=0, min_tokens=count, max_tokens=count,
                    stream=True, ignore_eos=True, return_token_ids=True, stream_options={"include_usage": True})
    require(json.loads(request) == expected and r["request_sha256"] == sha(request) and r["status"] == 200,
            label+" request")
    data = (root/(label+".sse")).read_bytes()
    times = read(root/(label+".events.json"))
    require(sha(data) == r["sse_sha256"] and r["response_id"], label+" response")
    ids, ticks, finish, usage = [], [], [], []
    offset = index = 0
    done = False
    prev = r["submit_ns"]
    for raw in data.splitlines(keepends=True):
        start, offset = offset, offset + len(raw)
        if not raw.strip():
            continue
        require(not done and raw.startswith(b"data:") and index < len(times), label+" malformed SSE")
        pos, at = times[index]
        require(pos == start and type(at) is int and prev <= at <= r["done_ns"], label+" SSE clock")
        index += 1
        prev = at
        payload = raw[5:].strip()
        if payload == b"[DONE]":
            done = True
            continue
        event = json.loads(payload)
        require(event["id"] == r["response_id"] and not event.get("error"), label+" response identity")
        if event.get("usage") is not None:
            usage.append(event["usage"])
        for choice in event["choices"]:
            require(choice["index"] == 0 and not finish, label+" extra choice")
            if choice.get("token_ids"):
                ids.extend(choice["token_ids"])
                ticks.append(at)
            if choice.get("finish_reason"):
                finish.append(choice["finish_reason"])
    require(done and index == len(times) and prev == r["done_ns"] and usage == [r["usage"]]
            and finish == [r["finish_reason"]] == ["length"] and r["usage"]["prompt_tokens"] == len(prompt)
            and r["usage"]["completion_tokens"] == count and len(ids) == count and ids == r["output_token_ids"]
            and all(type(token) is int and token >= 0 for token in ids), label+" incomplete stream")
    require(0 < r["submit_ns"] < ticks[0] == r["first_ns"] and ticks[-1] == r["last_ns"]
            and (count == 1 or ticks[-1] > ticks[0]), label+" token timing")
    r["apc"] = (r["usage"].get("prompt_tokens_details") or {}).get("cached_tokens")
    # The server may omit prompt_tokens_details on cold priming requests.
    # Keep null distinct from a measured zero and require APC on every hot request.
    require((label in ("prefix", "warm") and r["apc"] is None)
            or (type(r["apc"]) is int and 0 <= r["apc"] < len(prompt)), label+" missing APC")
    r["probe"] = sha((r["response_id"]+"-0").encode())
    return r


def traffic(rows):
    hot = [rows[k] for k in KEYS]
    start, end = min(r["submit_ns"] for r in hot), max(r["done_ns"] for r in hot)
    require(rows["prefix"]["done_ns"] <= rows["warm"]["submit_ns"]
            and rows["warm"]["done_ns"] <= start, "publication overlap")
    require(len({r["probe"] for r in rows.values()}) == len(rows), "duplicate response")
    peak = max(sum(s["submit_ns"] <= r["submit_ns"] < s["done_ns"] for s in hot) for r in hot)
    require(peak == 16, "HTTP concurrency")
    latency = sorted((r["done_ns"]-r["submit_ns"])/1e9 for r in hot)
    wall = (end - start)/1e9
    return dict(requests=len(hot), concurrency=peak, output_tokens=40960,
                wall_s=wall, output_tokens_per_second=40960/wall,
                mean_ttft_ms=mean((r["first_ns"]-r["submit_ns"])/1e6 for r in hot),
                mean_tpot_ms=mean((r["last_ns"]-r["first_ns"])/1023/1e6 for r in hot),
                mean_e2e_s=mean(latency), p95_e2e_s=latency[37])


def arm(root, label, prompts, hashes):
    config = service(root, label, hashes)
    require({p.stem for p in root.glob("*.request")} == set(prompts)
            == {p.stem for p in root.glob("*.sse")}, "stream inventory")
    rows = {k: stream(root, k, prompt, 1024 if k in KEYS else 1) for k, prompt in prompts.items()}
    metrics = traffic(rows)
    require(metrics == read(root/"client_metrics.json"), "client aggregate differs from raw evidence")
    log = (root/"server.stdout").read_bytes()
    lines = (log+b"\n"+(root/"server.stderr").read_bytes()).decode(errors="replace")
    widths = re.findall(r"Iteration\(\d+\): 0 context requests, 0 context tokens, (\d+) generation requests, "
                        r"(\d+) generation tokens", lines)
    stats = dict(root=root.name, metrics=metrics, server_log_sha256=sha(log),
                 async_logged="Asynchronous scheduling is enabled" in lines,
                 graph_mode_logged="FULL_DECODE_ONLY" in lines,
                 graph_capture_logged=bool(re.search(r"graph captur\w* (?:finished|complete)", lines, re.I)),
                 peak_decode_width=max((int(n) for n, _ in widths), default=0),
                 pure_decode_steps=len(widths), decode_rows_match=bool(widths) and all(a == b for a,b in widths),
                 graph_runtime_note="A has no custom worker observer. Capture logs alone do not prove replay.",
                 apc_counts=dict(Counter(str(rows[k]["apc"]) for k in KEYS)),
                 prime_s={k:(rows[k]["done_ns"]-rows[k]["submit_ns"])/1e9 for k in ("prefix","warm")},
                 requests_sha256=digest([r["request_sha256"] for r in rows.values()]),
                 streams_sha256=digest([r["sse_sha256"] for r in rows.values()]),
                 launch_sha256=sha((root/"launch.json").read_bytes()))
    return config, rows, stats


def replay(row, hits, requests):
    actual, padded = row["actual_rows"], row["padded_rows"]
    names = row["request_ids"]
    require(row["event"] == "native_aclgraph_replay" and row["runtime_mode"] == "FULL"
            and row["native_graph_sha256"] == GRAPH and row["graph_id"] > 0
            and row["entry_output_ptr"] == row["returned_output_ptr"] > 0
            and type(actual) is int and type(padded) is int and 0 < actual <= padded and padded in SIZES
            and isinstance(names, list) and len(names) == len(set(names)) == actual
            and set(names) <= set(requests), "unbound graph or invalid served rows")
    role = "hypic" if any(requests[n] in hits for n in names) else "native"
    require(row["request_role"] in ("native", "hypic"), "unknown graph role")
    if row["request_role"] != role:
        role = "unconfirmed"
    return role, actual, padded, tuple(requests[n] for n in names)


def coverage(folder, rows, source):
    requests = {rows[k]["response_id"]+"-0": k for k in KEYS}
    probes = {rows[k]["probe"]: k for k in KEYS}
    pids, by_rank, graphs, files = set(), [], [], {}
    for rank in range(4):
        path = folder/f"worker-{rank}.json"
        w = read(path)
        files[path.name] = sha(path.read_bytes())
        pids.add(w["serving_pid"])
        require(w["rank"] == rank and w["physical_npu"] == rank+2 and w["adapter"] == "0.30.0"
                and w["mode"] == "v2p2" and w["mtp"] is False and w["source_sha256"] == source
                and w["native_decode_graphs"] is True and w["native_graph_sha256"] == GRAPH
                and w["upstream"] == UPSTREAM and w["model_config_sha256"] == MODEL and w["serving_pid"] > 0
                and len(w["gdn_layers"]) == 48 and len(w["fa_layers"]) == 16
                and sorted(w["gdn_layers"] + w["fa_layers"]) == list(range(64)), "worker identity")

        def records(name):
            path = folder/f"{name}-{rank}.jsonl"
            if not path.exists():
                return []
            raw = path.read_bytes()
            files[path.name] = sha(raw)
            entries = [json.loads(line) for line in raw.splitlines()]
            require(all(all(e[k] == w[k] for k in ("rank", "physical_npu", "serving_pid", "source_sha256"))
                        for e in entries), f"{rank} {name} worker")
            return entries

        warm, = records("warm")
        require(warm["request_id"] == rows["warm"]["probe"] and warm["segment_sha256"] == DOC
                and warm["admitted"] is True and warm["gdn_layers"] == 48 and warm["fa_layers"] == 16
                and 0 < warm["capsule_bytes"] <= warm["cache_bytes"] <= warm["cache_max_bytes"], "publication")
        hits = {}
        for hit in records("hit"):
            k = probes.get(hit["request_id"])
            require(k is not None and k not in hits and hit["segment_sha256"] == DOC
                    and hit["segment_start"] == START[k] and hit["segment_length"] == 16384
                    and hit["skipped_rows"] == 16376 and hit["native_prefix_tokens"] == rows[k]["apc"]
                    and rows[k]["apc"] <= hit["prefill_start_tokens"] <= START[k]
                    and START[k]+16384 < hit["stage_end"] <= 32768
                    and 0 <= hit["input_batch_native_decodes"] < hit["input_batch_requests"] <= 16
                    and hit["readback_enabled"] is False and hit["batch_compaction"] is True
                    and all(sorted(hit[f]) == sorted(w[f]) for f in ("gdn_layers", "fa_layers")),
                    f"{rank} {k} invalid hit")
            hits[k] = (hit["prefill_start_tokens"], hit["stage_end"],
                       hit["input_batch_requests"], hit["input_batch_native_decodes"])
        by_rank.append(hits)
        graphs.append([replay(entry, hits, requests) for entry in records("graph-replays")])
    require(len(pids) == 4 and len(list(folder.glob("worker-*.json"))) == 4, "TP4 workers")
    agreed = {k for k in KEYS if all(k in hits and hits[k] == by_rank[0].get(k) for hits in by_rank)}
    common = set(graphs[0]).intersection(*map(set, graphs[1:]))
    return dict(verified_hits=len(agreed), missing=sorted(set(KEYS)-agreed),
                hit_counts=[len(rank) for rank in by_rank], skipped_logical_rows=16376*len(agreed),
                mixed_hits=sum(by_rank[0][k][3] > 0 for k in agreed),
                replay_receipts=[len(g) for g in graphs], worker_evidence_sha256=digest(files),
                full_hit_coverage=len(agreed) == 40,
                unconfirmed_graphs=[sum(g[0] == "unconfirmed" for g in rank) for rank in graphs],
                graph_verified=any(g[0] == "hypic" for g in common),
                hot_graph_shapes=sorted({(g[1],g[2]) for g in common if g[0] == "hypic"}))


def comparisons(left, right):
    checks = {}
    for k in left:
        a, b = left[k], right[k]
        require(a["request_sha256"] == b["request_sha256"], k+" prompt or sampling changed")
        diffs = [i+1 for i,(x,y) in enumerate(zip(a["output_token_ids"], b["output_token_ids"])) if x != y]
        checks[k] = dict(first_diff=diffs[0] if diffs else None, differing_positions=len(diffs),
                         apc=[a["apc"],b["apc"]])
    first = [checks[k]["first_diff"] for k in KEYS if checks[k]["first_diff"]]
    return dict(comparisons=checks, output_matches=40-len(first), first_token_matches=40-first.count(1),
                full_token_match=all(not r["first_diff"] for r in checks.values()),
                median_first_diff_on_mismatches=median(first) if first else None,
                first_difference=min(first, default=None),
                same_apc=all(a == b for a,b in (c["apc"] for c in checks.values())))


def audit(native_root, manifest, plugin_root=None, wheel=None):
    prompts = fixture(manifest)
    cfg, a, native = arm(native_root, "A", prompts, (None, None))
    result = dict(diagnostic_only=True, formal_accepted=False, state_readback=False,
                  fixture_sha256=FIXTURE, native=native, argv=cfg[0], env_sha256=cfg[1])
    if plugin_root is None:
        return result
    hashes = wheel_hashes(wheel)
    cfg_b, b, plugin = arm(plugin_root, "B", prompts, hashes)
    require(cfg == cfg_b, "different server, environment or launcher")
    require(max(r["done_ns"] for r in a.values()) <= b["prefix"]["submit_ns"], "arm overlap or wrong order")
    hits = coverage(plugin_root/"workers", b, hashes[0])
    comparison = comparisons(a, b)
    keys = ("output_tokens_per_second", "mean_ttft_ms", "mean_tpot_ms", "mean_e2e_s", "p95_e2e_s")
    changes = {k: 100*(plugin["metrics"][k]/native["metrics"][k]-1) for k in keys}
    checks = dict(full_hit_coverage=hits["full_hit_coverage"], graph_verified=hits["graph_verified"],
                  graph_roles_confirmed=not any(hits["unconfirmed_graphs"]),
                  async_logged=native["async_logged"] and plugin["async_logged"],
                  graph_mode_logged=native["graph_mode_logged"] and plugin["graph_mode_logged"],
                  historical_apc=all(rows[k]["apc"] == 3072 for rows in (a, b) for k in KEYS),
                  full_token_match=comparison["full_token_match"], same_apc=comparison["same_apc"])
    failed = [key for key, value in checks.items() if not value]
    return dict(**result, plugin=plugin, source_sha256=hashes[0], wheel_sha256=hashes[1],
                coverage=hits, **comparison, change_pct=changes,
                diagnostic_checks_passed=not failed, failed_checks=failed, historical_apc=checks["historical_apc"],
                raw_gain_ge_38_04_pct=changes["output_tokens_per_second"] >= 38.04)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-only", action="store_true")
    parser.add_argument("paths", type=Path, nargs="+")
    args = parser.parse_args()
    if args.native_only and len(args.paths) == 2:
        report = audit(*args.paths)
    elif not args.native_only and len(args.paths) == 4:
        native, plugin, manifest, wheel = args.paths
        report = audit(native, manifest, plugin, wheel)
    else:
        parser.error("expected --native-only A MANIFEST or A B MANIFEST WHEEL")
    print(json.dumps(report, indent=2, allow_nan=False))
