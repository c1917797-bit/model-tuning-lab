"""One yyp Q32 diagnostic, gated by an active MAIN lease. Never a formal pair."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request


HERE = Path(__file__).resolve().parent
EXEC = Path("/home/chicaihong/ascend/qwen36-resume.61jWrLqC/execution-20261202T131927Z")
LEGACY = EXEC / "continuation-7d-20261217T090302Z/hypic-v030-native-c32.nRyY1PyH/native/ENTRY_PLAN.json"
PINS = {
    "plan": "9a23d6d012a5472958b8d328217ddd07961dbf5b9ab6eaa47d4bf5a459df7d4d",
    "prompts": "d822f49d6d28fd33dc73e0217e925518044a928a898277006b63a4ea68b3ab99",
    "config": "191e0af232104ed8b65258cf3fb2b842e288008baca7633c11b82a1ac7203aab",
    "tokenizer": "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3",
    "timed_c32_client": "6fe4e5ff4545d777381b44fe15799a981a3ca88a884ec4de5bf5ea32d14d3528",
    "verify_c32": "50277062bb24a13f3699cbd009d1cadfa802988f5198055fed3a609b7ce14060",
}
BASE = "ascend,ascend_kv_connector,ascend_model_loader,ascend_service_profiling,ascend_model"
ALIAS = "qwen38-27b"
POLICY = {8064: 4480, 4096: 2688}
TOOLS = EXEC / "qwen38-v030-c32-admission.a2UKXhD5"
KEYS = [f"warmup-{i:02}" for i in range(2)] + [f"request-{i:02}" for i in range(32)]


def check(ok, label):
    if not ok:
        raise ValueError(label)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, sort_keys=True, allow_nan=False)


def read(path):
    return json.loads(path.read_bytes())


def inputs():
    prompts = EXEC / "qwen38-c32-frozen-tokens.json"
    files = {"plan": LEGACY, "prompts": prompts, "timed_c32_client": TOOLS / "timed_c32_client.py",
             "verify_c32": TOOLS / "verify_c32.py"}
    for key, path in files.items():
        check(sha(path) == PINS[key], f"{key} digest mismatch")
    argv = read(LEGACY)["argv"]
    model = Path(argv[3]).resolve(strict=True)
    for name in ("config", "tokenizer"):
        check(sha(model / f"{name}.json") == PINS[name], f"{name} digest mismatch")
    packet = read(prompts)
    rows = packet["warmup"] + packet["requests"]
    check(len(packet["warmup"]) == 2 and len(rows) == 34 and packet["prefix_tokens"] == 16384
          and all(len(r) == 32768 and r[:16384] == rows[0][:16384] for r in rows), "frozen prompts")
    return argv, rows


def command(original, port, ceiling, mode):
    cmd = list(original)
    expected = {"--host": "127.0.0.1", "--served-model-name": ALIAS, "--max-model-len": "33280",
                "--max-num-batched-tokens": "8064", "--max-num-seqs": "32",
                "--tensor-parallel-size": "4", "--dtype": "bfloat16", "--seed": "0",
                "--mamba-cache-mode": "align", "--mamba-ssm-cache-dtype": "float32",
                "--gpu-memory-utilization": "0.94"}
    check(all(cmd.count(k) == 1 and cmd[cmd.index(k) + 1] == v for k, v in expected.items()), "donor drift")
    check(all(cmd.count(k) == 1 for k in ("--enable-prefix-caching", "--enable-prompt-tokens-details",
          "--enable-chunked-prefill", "--speculative-config", "--no-async-scheduling", "--port",
          "--enforce-eager")) and "--compilation-config" not in cmd, "native switches")
    check(json.loads(cmd[cmd.index("--speculative-config")+1]) ==
          {"method": "qwen3_5_mtp", "num_speculative_tokens": 1}, "native MTP1 required")
    check(ceiling in POLICY and mode in ("PIECEWISE", "FULL_DECODE_ONLY"), "unknown graph profile")
    cmd.remove("--enforce-eager")
    cmd[cmd.index("--port")+1] = str(port)
    cmd[cmd.index("--max-num-batched-tokens")+1] = str(ceiling)
    cfg = dict(mode=3, cudagraph_mode=mode, cudagraph_capture_sizes=[2, 4, 8, 16, 24, 32, 48, 64],
               pass_config={"enable_sp": False})
    cmd.extend(["--compilation-config", json.dumps(cfg, separators=(",", ":"))])
    return cmd


def staging(path):
    # Isolated entry-point directory, as in paired_replay/prepare.py.
    # This avoids downloading or changing software on the serving host.
    site = path / "site"
    info = site / "q38_ppas_probe-0.0.1.dist-info"
    info.mkdir(parents=True)
    src = HERE / "ppas_probe.py"
    (site / src.name).write_bytes(src.read_bytes())
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: q38-ppas-probe\nVersion: 0.0.1\n")
    (info / "entry_points.txt").write_text("[vllm.general_plugins]\nq38_ppas_probe = ppas_probe:register\n")
    check(sha(site / src.name) == sha(src), "candidate staging")
    return site


def environment():
    keys = ("PATH", "HOME", "USER", "LANG", "LD_LIBRARY_PATH", "ASCEND_HOME_PATH", "ASCEND_OPP_PATH",
            "ASCEND_TOOLKIT_HOME", "ASCEND_AICPU_PATH", "ASCEND_VISIBLE_DEVICES", "PYTHONNOUSERSITE",
            "OMP_NUM_THREADS", "TASK_QUEUE_ENABLE", "HCCL_OP_EXPANSION_MODE", "PYTORCH_NPU_ALLOC_CONF")
    env = {k: os.environ[k] for k in keys if k in os.environ}
    env.update(VLLM_WORKER_MULTIPROC_METHOD="spawn", VLLM_PLUGINS=BASE, HCCL_DETERMINISTIC="true",
               TORCH_DEVICE_BACKEND_AUTOLOAD="0", VLLM_USE_V2_MODEL_RUNNER="0", HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", ASCEND_RT_VISIBLE_DEVICES="0,1,2,3")
    return env


def owner_dir():
    owner = Path(os.environ["QWEN_RUN_EVIDENCE"]).resolve(strict=True)
    check(Path(os.environ["QWEN_RUN_EVIDENCE"]).is_absolute() and owner.is_dir(), "MAIN evidence")
    window = read(owner.parent / "window.json")
    check(window["target"] in ("yyp/ma", "cch910/mb") and window["exclusive"] is True
          and window["physical_npu"] == [2, 3, 4, 5] and window["logical_npu"] == [0, 1, 2, 3]
          and window["boot_id"] == Path("/proc/sys/kernel/random/boot_id").read_text().strip()
          and time.clock_gettime(time.CLOCK_BOOTTIME) + 1890 < window["boottime_stop_seconds"]
          and os.environ.get("ASCEND_RT_VISIBLE_DEVICES") == "0,1,2,3", "MAIN scope or time")
    return owner


def open_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def start(cmd, env, root):
    with (root / "server.stdout").open("xb") as out, (root / "server.stderr").open("xb") as err:
        return subprocess.Popen(cmd, env=env, stdout=out, stderr=err, start_new_session=True)


def ready(proc, base):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    until = time.monotonic() + 780
    while time.monotonic() < until:
        check(proc.poll() is None, "service exited during startup")
        try:
            with opener.open(base + "/health", timeout=2) as reply:
                if reply.status == 200:
                    return
        except OSError:
            pass
        time.sleep(1)
    raise TimeoutError("service health")


def stop(proc, root):
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=55)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=10)
    write(root / "cleanup.json", dict(pid=proc.pid, server_exit=proc.returncode))


def collect(base, rows, out, until):
    from audit_probe import load_transport
    wire, _ = load_transport()
    deadline = wire.Deadline(until, 780)
    out.mkdir(mode=0o700)
    summary = {"schema": "qwen38.c32.client-result/v1", "intent": "admission", "arm": out.parent.name,
               "diagnostic_only": True, "concurrency": 32, "warmups": [], "measured": [], "error": None}
    try:
        for i in range(2):
            s = wire.request_case(base, KEYS[i], ALIAS, rows[i], out, deadline)
            summary["warmups"].append(s)
            check(s["ok"], "warmup failed")
        with wire.Metrics(base, out, 1.0, deadline) as metrics:
            metrics.sample("before")
            def release():
                summary["release_ns"] = time.monotonic_ns()

            gate = threading.Barrier(33, action=release)
            with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
                jobs = [pool.submit(wire.request_case, base, KEYS[i], ALIAS, rows[i], out, deadline, gate)
                        for i in range(2, 34)]
                try:
                    metrics.start()
                    gate.wait(timeout=min(30, deadline.remaining()))
                    summary["measured"] = [job.result() for job in jobs]
                finally:
                    metrics.finish()
            metrics.sample("after")
        check(all(s["ok"] for s in summary["measured"]), "one or more measured requests failed")
    except BaseException as exc:
        summary["error"] = type(exc).__name__
        raise
    finally:
        write(out/"CLIENT_RESULT.json", summary)


def run(arm, ceiling):
    from audit_probe import examine, load_transport
    original, rows = inputs()
    wire, verifier = load_transport()
    check(all(hasattr(wire, k) for k in ("Deadline", "Metrics", "request_case"))
          and hasattr(wire.Metrics, "__enter__") and hasattr(wire.Metrics, "__exit__")
          and hasattr(verifier, "exact_request") and hasattr(verifier,"peak_inflight"),
          "missing pinned interfaces")
    mode = "FULL_DECODE_ONLY"
    env = environment()
    base_sha = hashlib.sha256(json.dumps(env, sort_keys=True).encode()).hexdigest()
    if arm == "plan":
        command(original, 1, ceiling, mode)
        print(json.dumps(dict(plan_only=True, authorized_run=False, input_sha=PINS["prompts"],
                              frozen_count=len(rows), graph=mode, ceiling=ceiling, cap=POLICY[ceiling])))
        return
    owner = owner_dir()
    until = min(read(owner.parent/"window.json")["boottime_stop_seconds"],
                time.clock_gettime(time.CLOCK_BOOTTIME) + 1800)
    trial = arm == "B"
    path = owner/("candidate" if trial else "native")
    path.mkdir(mode=0o700)
    if trial:
        env.update(VLLM_PLUGINS=BASE + ",q38_ppas_probe", PYTHONPATH=str(staging(path)),
                   Q38_PPAS_TRACE=str(path/"pressure.jsonl"), Q38_PPAS_CEILING=str(ceiling))
    port = open_port()
    cmd = command(original, port, ceiling, mode)
    write(path/"ENTRY_PLAN.json", dict(arm=arm, argv=cmd, pins=PINS, formal_comparison=False,
          simultaneous=True, profiling=False, port=port, ceiling=ceiling, plugins=env["VLLM_PLUGINS"],
          base_env_sha=base_sha, plugin_sha=sha(HERE/"ppas_probe.py") if trial else None,
          launcher_sha=sha(HERE/"run_arm.py"), window_sha=sha(owner.parent/"window.json")))

    proc = None

    def abort(*_):
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        raise SystemExit(124)

    signal.signal(signal.SIGTERM, abort)
    proc = start(cmd, env, path)
    try:
        write(path/"pid.json", dict(pid=proc.pid, start_ticks=Path(f"/proc/{proc.pid}/stat").read_text().split()[21]))
        base = f"http://127.0.0.1:{port}"
        ready(proc, base)
        print(arm, "ready", flush=True)
        # Keep the model loopback-only even on hosts with a proxy configured.
        os.environ["NO_PROXY"] = os.environ["no_proxy"] = "127.0.0.1,localhost"
        collect(base, rows, path/"client", until)
    finally:
        stop(proc, path)
    check(proc.returncode == 0, "server cleanup")
    summary, _, _ = examine(owner, arm, require_closed=False)
    write(path/"DIAGNOSTIC.json", summary)
    print(json.dumps(summary, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("plan", "A", "B"))
    parser.add_argument("--ceiling", type=int, default=8064, choices=tuple(POLICY))
    args = parser.parse_args()
    run(args.arm, args.ceiling)
