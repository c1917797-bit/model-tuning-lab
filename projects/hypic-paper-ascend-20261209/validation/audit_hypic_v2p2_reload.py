"""Audit one HYPIC v2p2 reload on vLLM-Ascend 0.30 from two closed MAIN stages.

Usage: python3 -B audit_hypic_v2p2_reload.py NATIVE_ROOT PLUGIN_ROOT MANIFEST
Exit 0 validates the evidence. See full_token_match for the ID verdict.
Timing is a two-request serial diagnostic only. No weights or plugin imports.
"""
import argparse
import json
from pathlib import Path
import re
from statistics import mean

from audit_hypic_34 import MODEL, UPSTREAM, digest, read, require, sha


FIXTURE = "82b82a0bf20f1838735983bd5f43216daeb203f72f5288e6c9c0dba481182932"
SOURCE = "9fa75d60e0dfb59c0edf230a440ed3ec54a44373e47f5aa94feb58dde625b54c"
WHEEL = "6bdea04dc2e0e19df1dee9ba84fa9b49e9805db32db75d710183317706c9df66"
STOCK = "ascend,ascend_kv_connector,ascend_model_loader,ascend_service_profiling,ascend_model"
MEASURED = ("case01", "case40")


def service(root, arm):
    require((root/"exit_code").read_text().strip() == "0", "incomplete MAIN stage")
    pid, cleanup, plan = (read(root/(k+".json")) for k in ("pid", "cleanup", "launch"))
    require(pid["pid"] == cleanup["pid"] > 0 and int(pid["start_ticks"]) > 0
            and cleanup["server_exit"] == 0, "server cleanup")
    active = arm == "B"
    require(plan["arm"] == arm and plan["mode"] == ("v2p2" if active else "native")
            and plan["plugins"] == STOCK + (",hypic_ascend" if active else "")
            and plan["source_sha256"] == (SOURCE if active else None)
            and plan["wheel_sha256"] == (WHEEL if active else None) and plan["verify"] is False,
            "unexpected plugin or mode")
    require(active or not any((root/"workers").glob("*")), "unexpected native worker receipts")
    argv = list(plan["command"])

    def value(key):
        require(argv.count(key) == 1, key)
        return argv[argv.index(key)+1]

    fixed = {"--host": "127.0.0.1", "--served-model-name": "qwen38-27b", "--dtype": "bfloat16",
             "--tensor-parallel-size": "4", "--seed": "0", "--max-model-len": "33280",
             "--max-num-batched-tokens": "21504", "--gpu-memory-utilization": "0.82",
             "--max-num-seqs": "32", "--mamba-cache-mode": "align",
             "--mamba-ssm-cache-dtype": "float32", "--kv-cache-dtype": "auto"}
    flags = ("--enable-prefix-caching", "--enable-prompt-tokens-details", "--enforce-eager",
             "--enable-chunked-prefill", "--no-async-scheduling", "--language-model-only")
    require(all(value(k) == v for k, v in fixed.items()) and all(argv.count(k) == 1 for k in flags)
            and json.loads(value("--speculative-config")) == {"method": "qwen3_5_mtp", "num_speculative_tokens": 1}
            and 0 < int(value("--port")) < 65536, "native MTP1 configuration")
    argv[argv.index("--port")+1] = "<port>"
    require(all(re.fullmatch("[0-9a-f]{64}", plan[k]) for k in ("env_sha256", "launcher_sha256")),
            "launch hashes")
    return argv, plan["env_sha256"], plan["launcher_sha256"]


def stream(root, label, prompt, count):
    r = read(root/(label+".json"))
    request = (root/(label+".request")).read_bytes()
    q = json.loads(request)
    require(q["prompt"] == prompt and q["model"] == "qwen38-27b" and q["temperature"] == q["seed"] == 0
            and q["max_tokens"] == q["min_tokens"] == count and q["stream_options"]["include_usage"] is True
            and all(q[k] is True for k in ("stream", "ignore_eos", "return_token_ids"))
            and r["request_sha256"] == sha(request) and r["status"] == 200, label+" request")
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
    require(done and index == len(times) and usage == [r["usage"]]
            and finish == [r["finish_reason"]] == ["length"] and r["usage"]["prompt_tokens"] == len(prompt)
            and r["usage"]["completion_tokens"] == count and len(ids) == count and ids == r["output_token_ids"]
            and all(type(token) is int and token >= 0 for token in ids), label+" incomplete stream")
    require(0 < r["submit_ns"] < ticks[0] == r["first_ns"] and ticks[-1] == r["last_ns"]
            and (count == 1 or ticks[-1] > ticks[0]), label+" token timing")
    r["apc"] = (r["usage"].get("prompt_tokens_details") or {}).get("cached_tokens")
    if label in MEASURED:
        require(r["apc"] == 2688, label+" APC")
    r["probe"] = sha((r["response_id"]+"-0").encode())
    return r


def verify_hits(folder, rows, body, starts):
    pids = set()
    for rank in range(4):
        w = read(folder/f"worker-{rank}.json")
        pids.add(w["serving_pid"])
        require(w["rank"] == rank and w["physical_npu"] == rank+2 and w["adapter"] == "0.30.0"
                and w["mode"] == "v2p2" and w["mtp"] is True and w["source_sha256"] == SOURCE
                and w["upstream"] == UPSTREAM and w["model_config_sha256"] == MODEL
                and len(w["gdn_layers"]) == 48 and len(w["fa_layers"]) == 16
                and sorted(w["gdn_layers"] + w["fa_layers"]) == list(range(64)), "worker identity")

        def records(name, labels):
            entries = [json.loads(line) for line in (folder/f"{name}-{rank}.jsonl").read_bytes().splitlines()]
            require([e["request_id"] for e in entries] == [rows[k]["probe"] for k in labels]
                    and all(e["segment_sha256"] == body and all(e[k] == w[k] for k in
                            ("rank", "physical_npu", "serving_pid", "source_sha256")) for e in entries),
                    f"{rank} {name} route")
            return entries

        warm, = records("warm", ["warm"])
        require(warm["admitted"] is True and warm["gdn_layers"] == 48 and warm["fa_layers"] == 16
                and 0 < warm["capsule_bytes"] <= warm["cache_bytes"] <= warm["cache_max_bytes"], "publication")
        for hit, name in zip(records("hit", MEASURED), MEASURED):
            require(hit["skipped_rows"] == 16376 and hit["segment_start"] == starts[name]
                    and hit["segment_length"] == 16384 and hit["native_prefix_tokens"] == rows[name]["apc"]
                    and hit["prefill_start_tokens"] == rows[name]["apc"] <= starts[name]
                    and starts[name] + 16384 < hit["stage_end"] <= 32768
                    and hit["input_batch_requests"] == 1 and hit["input_batch_native_decodes"] == 0
                    and hit["readback_enabled"] is False and hit["batch_compaction"] is True
                    and all(sorted(hit[k]) == sorted(w[k]) for k in ("gdn_layers", "fa_layers")),
                    f"{rank} {name} geometry")
    require(len(pids) == 4 and len(list(folder.glob("worker-*.json"))) == 4, "TP4 workers")


def metrics(rows):
    a, b = [rows[k] for k in MEASURED]
    wall = (b["done_ns"]-a["submit_ns"])/1e9
    return dict(output_tokens_per_second=1024/wall,
                mean_ttft_ms=mean((r["first_ns"]-r["submit_ns"])/1e6 for r in (a, b)),
                mean_tpot_ms=mean((r["last_ns"]-r["first_ns"])/511e6 for r in (a, b)),
                mean_e2e_s=mean((r["done_ns"]-r["submit_ns"])/1e9 for r in (a, b)))


def audit(native_root, plugin_root, manifest):
    raw = manifest.read_bytes()
    require(sha(raw) == FIXTURE, "wrong fixture")
    cases = json.loads(raw)["cases"]
    prompts = {k: cases[i]["prompt_token_ids"] for k, i in zip(MEASURED, (1, 40))}
    starts = dict(zip(MEASURED, (3264, 5760)))
    body = prompts["case01"][3264:3264+16384]
    require(all(len(p) == 32768 and p[starts[k]:starts[k]+16384] == body for k, p in prompts.items()),
            "document mismatch")
    inputs = dict(warm=body, prefix=prompts["case01"][:3072], **prompts)
    require(service(native_root, "A") == service(plugin_root, "B"), "different service settings")

    def load(root):
        rows = {k: stream(root, k, prompt, 512 if k in MEASURED else 1) for k, prompt in inputs.items()}
        seq = list(rows.values())
        require(len({r["probe"] for r in seq}) == 4 and all(a["done_ns"] <= b["submit_ns"]
                for a, b in zip(seq, seq[1:])), "expected four distinct serial calls")
        return rows

    a, b = load(native_root), load(plugin_root)
    verify_hits(plugin_root/"workers", b, digest(body), starts)
    checks = {}
    for k in inputs:
        require(all(a[k][key] == b[k][key] for key in ("request_sha256", "apc")), k+" parity")
        diff = [i+1 for i, (x, y) in enumerate(zip(a[k]["output_token_ids"], b[k]["output_token_ids"])) if x != y]
        checks[k] = dict(first_diff=diff[0] if diff else None, differing_positions=len(diff), apc=a[k]["apc"])
    base, trial = metrics(a), metrics(b)
    return dict(diagnostic_only=True, formal_accepted=False, native=native_root.name, plugin=plugin_root.name,
                source_sha256=SOURCE, wheel_sha256=WHEEL, fixture_sha256=FIXTURE, comparisons=checks,
                full_token_match=all(not c["differing_positions"] for c in checks.values()), ranks=4,
                verified_hits_per_rank=2, skipped_per_hit=16376, state_readback=False,
                native_metrics=base, plugin_metrics=trial,
                change_pct={k: 100*(trial[k]/v-1) for k, v in base.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("native_root", "plugin_root", "manifest"):
        parser.add_argument(key, type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2, allow_nan=False))
