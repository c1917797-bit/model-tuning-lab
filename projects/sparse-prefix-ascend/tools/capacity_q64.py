"""Native Q64 capacity diagnostic A only. Requires run_arm.py and audit_probe.py.

plan performs no device access. A must run under MAIN. audit reopens a closed
stage. Client concurrency is 32 even when far fewer requests can be resident.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.client import HTTPConnection
import json
import math
import os
from pathlib import Path
import re
import signal
import statistics
import sys
import threading
import time


Q64 = "ac61bd44c17e9420c642ed16891edf8714b2184bc4db9a623c48cbf79b0e9ea6"
LENGTH, OUTPUT, WIDTH = 65536, 512, 32
MODE = "FULL_DECODE_ONLY"
SCRIPT = Path(__file__).resolve()
METRICS = {"num_requests_running", "num_requests_waiting", "num_preemptions_total",
           "kv_cache_usage_perc", "gpu_cache_usage_perc", "prefix_cache_hits_total",
           "prefix_cache_queries_total", "prompt_tokens_recomputed_total"}


def check(ok, label):
    if not ok:
        raise ValueError(label)


def frozen(path):
    raw = path.read_bytes()
    check(hashlib.sha256(raw).hexdigest() == Q64, "unrecognized Q64 input")
    packet = json.loads(raw)
    rows = packet["warmup"] + packet["requests"]
    check(len(packet["warmup"]) == 2 and len(packet["requests"]) == WIDTH and
          packet["input_tokens"] == LENGTH and packet["output_tokens"] == OUTPUT and
          all(len(row) == LENGTH and all(type(t) is int and t >= 0 for t in row) for row in rows),
          "Q64 input geometry")
    check(packet["prefix_tokens"] == 19 and all(r[:19] == rows[0][:19] for r in rows)
          and len({r[19] for r in rows}) > 1, "Q64 common prefix")
    return rows


def adapt(wire, verifier, alias, rows):
    # These are process-local client modules, never the engine or the on-disk files.
    for mod in (wire, verifier):
        check(mod.INPUT == 32768 and getattr(mod, "OUTPUT", OUTPUT) == OUTPUT, "transport drift")
    # return_token_ids includes the prompt IDs on the first SSE event.
    # Increase the per-line transport bound only, keep the 8 MiB stream cap.
    check(wire.SSE_LINE_MAX == 256 * 1024 and wire.SSE_FILE_MAX == 8 * 2**20, "SSE bounds drift")
    wire.SSE_LINE_MAX = 1024 * 1024
    wire.INPUT = verifier.INPUT = LENGTH
    for row in (rows[0], rows[2]):
        body = wire.request_body(alias, row)
        if isinstance(body, (bytes, str)):
            body = json.loads(body)
        check(body == dict(model=alias, prompt=row, temperature=0, top_p=1, seed=0, n=1,
                           min_tokens=512, max_tokens=512, ignore_eos=True, stream=True,
                           return_token_ids=True, stream_options={"include_usage": True}),
              "transport request drift")


def command(run, original, port, ceiling):
    cmd = run.command(original, port, ceiling, MODE)
    i = cmd.index("--max-model-len") + 1
    check(cmd[i] == "33280" and cmd[cmd.index("--max-num-seqs")+1] == "32", "donor drift")
    cmd[i] = str(LENGTH + OUTPUT)
    return cmd


def parse_metrics(text):
    # One loopback process, TP4, one serving engine. Do not mix in other labels.
    data = {}
    for line in text.splitlines():
        match = re.fullmatch(r'vllm:(\w+)(?:\{.*\})?\s+([^\s]+)(?:\s+\d+)?', line)
        if match and match[1] in METRICS:
            name, value = match[1], float(match[2])
            check(name not in data and math.isfinite(value) and value >= 0, "ambiguous metric")
            data[name] = value
    return data


def watch(port, root, phase):
    conn = HTTPConnection("127.0.0.1", port, timeout=3)
    rec = dict(phase=phase, ns=time.monotonic_ns(), values={})
    try:
        conn.request("GET", "/metrics")
        res = conn.getresponse()
        check(res.status == 200, "metrics status")
        rec["values"] = parse_metrics(res.read().decode())
    except Exception as exc:
        rec["error"] = type(exc).__name__
    finally:
        conn.close()
    with (root/"capacity.jsonl").open("a", encoding="utf-8") as f:
        print(json.dumps(rec, allow_nan=False), file=f, flush=True)


def collect(run, wire, rows, port, root, until):
    out = root/"client"
    out.mkdir(mode=0o700)
    base = f"http://127.0.0.1:{port}"
    deadline = wire.Deadline(until, 1500)
    summary = dict(arm="native", intent="capacity", diagnostic_only=True, concurrency=WIDTH,
                   warmups=[], measured=[], error=None)
    def release():
        summary["release_ns"] = time.monotonic_ns()

    gate = threading.Barrier(WIDTH+1, action=release)
    def one(i):
        return wire.request_case(base, run.KEYS[i], run.ALIAS, rows[i], out, deadline, gate)

    try:
        for i in range(2):
            s = wire.request_case(base, run.KEYS[i], run.ALIAS, rows[i], out, deadline)
            summary["warmups"].append(s)
            check(s["ok"], "failed Q64 warmup")
        watch(port, root, "before")
        with ThreadPoolExecutor(max_workers=WIDTH) as pool:
            futures = [pool.submit(one, i) for i in range(2, 34)]
            try:
                gate.wait(timeout=min(30, deadline.remaining()))
                while not all(job.done() for job in futures):
                    watch(port, root, "during")
                    time.sleep(1)
                summary["measured"] = [job.result() for job in futures]
            finally:
                gate.abort()
        time.sleep(1)
        watch(port, root, "after")
        check(all(s["ok"] for s in summary["measured"]), "failed Q64 response")
    except BaseException as exc:
        summary["error"] = type(exc).__name__
        raise
    finally:
        run.write(out/"CLIENT_RESULT.json", summary)


def pressure(samples):
    check(samples[0]["phase"] == "before" and samples[-1]["phase"] == "after" and
          all(b["ns"] > a["ns"] for a, b in zip(samples, samples[1:])), "metrics window")
    def peak(key):
        return max((s["values"][key] for s in samples if key in s["values"]), default=None)

    def delta(key):
        values = [s["values"].get(key) for s in samples]
        if values[0] is None or values[-1] is None:
            return None
        series = [x for x in values if x is not None]
        check(all(x <= y for x, y in zip(series, series[1:])), "counter reset")
        return series[-1] - series[0]

    kv = peak("kv_cache_usage_perc")
    return dict(sample_count=len(samples), sample_failures=sum("error" in s for s in samples),
                running_peak_sampled=peak("num_requests_running"),
                waiting_peak_sampled=peak("num_requests_waiting"),
                kv_peak_sampled=kv if kv is not None else peak("gpu_cache_usage_perc"),
                preemptions=delta("num_preemptions_total"), apc_hits=delta("prefix_cache_hits_total"),
                apc_queries=delta("prefix_cache_queries_total"),
                recomputed_metric=delta("prompt_tokens_recomputed_total"))


def geometry(text, expected_rows):
    regex = (r"Iteration\((\d+)\): (\d+) context requests, (\d+) context tokens, "
             r"(\d+) generation requests, (\d+) generation tokens, iteration elapsed time:")
    frames = [tuple(map(int, row)) for row in re.findall(regex, text)]
    check(frames and all(b[0] == a[0]+1 for a, b in zip(frames, frames[1:])), "step log gaps")
    # Each sequential 512-output warmup finishes in generation-only steps.
    # Locate the next context burst without assuming zero recomputation in it.
    starts = [i for i, f in enumerate(frames) if f[2] and
              (not i or (not frames[i-1][2] and frames[i-1][3] > 0))]
    check(len(starts) >= 3, "missing two warmups or measured burst")
    tail = frames[starts[2]:]
    context = sum(f[2] for f in tail)
    return dict(graph_logged=MODE in text, capture_reported=bool(re.search(
                    r"graph captur|capturing.*graph", text, re.I)),
                warmup_context_rows=sum(f[2] for f in frames[:starts[2]]),
                steps=len(tail), context_rows=context,
                excess_context_rows=None if expected_rows is None else context-expected_rows,
                peak_generation_requests=max(f[3] for f in tail),
                context_steps=sum(f[2] > 0 for f in tail),
                pure_decode_widths=Counter(f[3] for f in tail if not f[2] and f[3]),
                full_mtp1_ticks=sum(f[2:] == (0, 32, 64) for f in tail))


def audit(run, verifier, root, rows, expected):
    plan = run.read(root/"ENTRY_PLAN.json")
    check(plan == expected and not (root/"site").exists() and not (root/"pressure.jsonl").exists(),
          "plan drift or candidate present")
    closed = run.read(root/"cleanup.json")
    check(closed["server_exit"] == 0 and closed["pid"] == run.read(root/"pid.json")["pid"], "cleanup")
    folder = root/"client"
    summary = run.read(folder/"CLIENT_RESULT.json")
    check(not summary["error"] and len(summary["warmups"]) == 2 and len(summary["measured"]) == WIDTH
          and summary["concurrency"] == WIDTH, "client incomplete")
    verified = []
    for key, prompt, s in zip(run.KEYS, rows, summary["warmups"] + summary["measured"]):
        r = verifier.exact_request(folder, key, prompt, run.ALIAS, s)
        record = run.read(folder/key/"receipt.json")
        check(s["ok"] and not record["error"] and record["http_status"] == 200 and
              record["response_id"] == r["response_id"] and record["key"] == key and
              record["finish_reasons"] == ["length"] and len(record["output_token_ids"]) == OUTPUT and
              record["sse_sha256"] == run.sha(folder/key/"response.sse"), "incomplete SSE")
        usage, = record["usage"]
        check(usage["prompt_tokens"] == LENGTH and usage["completion_tokens"] == OUTPUT, "usage")
        apc = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        check(apc is None or (type(apc) is int and 0 <= apc < LENGTH), "cached tokens")
        verified.append(dict(r, apc=apc))
    timed = verified[2:]
    begin = summary["release_ns"]
    first = min(r["submit_ns"] for r in timed)
    last = max(r["submit_ns"] for r in timed)
    check(len({r["response_id"] for r in verified}) == 34 and
          verified[0]["done_ns"] <= verified[1]["submit_ns"] <= verified[1]["done_ns"] <= begin <= first
          and last < min(r["done_ns"] for r in timed) and verifier.peak_inflight(timed) == WIDTH,
          "release, overlap or IDs")
    wall = (max(r["done_ns"] for r in timed) - begin) / 1e9
    status = pressure([json.loads(s) for s in (root/"capacity.jsonl").read_bytes().splitlines()])
    apc = [r["apc"] for r in timed]
    expected_rows = None if None in apc else WIDTH * LENGTH - sum(apc)
    text = "\n".join((root / f"server.{k}").read_text(errors="replace") for k in ("stdout", "stderr"))
    stats = geometry(text, expected_rows)
    return dict(diagnostic_only=True, formal_comparison=False, arm="A", prompts_sha=Q64,
                release_spread_ms=(last-first)/1e6, peak_http_inflight=WIDTH, completed=34,
                wall_s=wall, output_tok_s=WIDTH*OUTPUT/wall,
                ttft_ms=statistics.fmean(r["ttft_ns"] for r in timed)/1e6,
                tpot_ms=statistics.fmean(float(r["tpot_ns"]) for r in timed)/1e6,
                e2e_ms=statistics.fmean(r["done_ns"]-r["submit_ns"] for r in timed)/1e6,
                warm_apc=[r["apc"] for r in verified[:2]],
                measured_apc=Counter("unknown" if x is None else str(x) for x in apc),
                measured_expected_context_rows=expected_rows, pressure=status, geometry=stats)


def launch(run, wire, plan, env, root, rows, stop_at):
    root.mkdir(mode=0o700)
    run.write(root/"ENTRY_PLAN.json", plan)
    proc = None
    def abort(*_):
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        raise SystemExit(124)

    previous = signal.signal(signal.SIGTERM, abort)
    try:
        proc = run.start(plan["argv"], env, root)
        run.write(root/"pid.json", dict(pid=proc.pid, start_ticks=Path(
            f"/proc/{proc.pid}/stat").read_text().rsplit(")", 1)[1].split()[19]))
        run.ready(proc, f"http://127.0.0.1:{plan['port']}")
        print("Q64 native ready", flush=True)
        os.environ["NO_PROXY"] = os.environ["no_proxy"] = "127.0.0.1,localhost"
        collect(run, wire, rows, plan["port"], root, stop_at)
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        try:
            if proc is not None:
                run.stop(proc, root)
        finally:
            signal.signal(signal.SIGTERM, previous)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("plan", "A", "audit"))
    p.add_argument("--helpers", type=Path, required=True)
    p.add_argument("--frozen", type=Path, required=True)
    p.add_argument("--owner", type=Path, help="closed MAIN evidence, audit only")
    p.add_argument("--ceiling", type=int, choices=(8064, 4096), default=8064)
    a = p.parse_args()
    check((a.action == "audit") == bool(a.owner), "owner only for offline audit")
    helpers = a.helpers.resolve(strict=True)
    sys.path.insert(0, str(helpers))
    import run_arm as run
    import audit_probe
    check(all(Path(m.__file__).resolve().parent == helpers for m in (run, audit_probe)), "wrong helpers")
    original, _ = run.inputs()
    rows = frozen(a.frozen)
    wire, verifier = audit_probe.load_transport()
    adapt(wire, verifier, run.ALIAS, rows)
    env = run.environment()
    check(env["VLLM_PLUGINS"] == run.BASE and "PYTHONPATH" not in env, "unexpected plugin")
    pins = dict(run.PINS, prompts=Q64, donor_q32=run.PINS["prompts"],
                launcher=run.sha(SCRIPT), helper=run.sha(helpers/"run_arm.py"),
                reader=run.sha(helpers/"audit_probe.py"))
    if a.action == "plan":
        cmd = command(run, original, 1, a.ceiling)
        print(json.dumps(dict(plan_only=True, authorized_run=False, pins=pins,
              input_tokens=LENGTH, output_tokens=OUTPUT, measured=WIDTH, warmups=2, prefix=19,
              context=cmd[cmd.index("--max-model-len")+1], graph=MODE, ceiling=a.ceiling)))
        return
    live = a.action == "A"
    owner = run.owner_dir() if live else a.owner.resolve(strict=True)
    root = owner/"native"
    if not live:
        check(run.read(owner/"exit_code") == 0, "MAIN incomplete or failed")
    old = {} if live else run.read(root/"ENTRY_PLAN.json")
    port = run.open_port() if live else old["port"]
    argv = command(run, original, port, a.ceiling)
    window = owner.parent/"window.json"
    env_sha = hashlib.sha256(json.dumps(env, sort_keys=True).encode()).hexdigest()
    plan = dict(arm="A", argv=argv, pins=pins, formal_comparison=False, simultaneous=True,
                profiling=False, port=port, ceiling=a.ceiling, plugins=run.BASE, plugin_sha=None,
                input_override=[32768, LENGTH], window_sha=run.sha(window),
                sse_line_max=wire.SSE_LINE_MAX, sse_file_max=wire.SSE_FILE_MAX,
                base_env_sha=env_sha if live else old["base_env_sha"])
    if live:
        stop_at = min(time.clock_gettime(time.CLOCK_BOOTTIME) + 1710,
                      run.read(window)["boottime_stop_seconds"] - 100)
        launch(run, wire, plan, env, root, rows, stop_at)
    result = audit(run, verifier, root, rows, plan)
    if live:
        run.write(root/"DIAGNOSTIC.json", result)
    print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
