"""Exercise an installed HYPIC wheel on a reviewed loopback TP4 native service."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
import urllib.request


def digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, sort_keys=True)


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--legacy-runtime", type=Path)
    parser.add_argument("--long", action="store_true")
    parser.add_argument("--full-body", action="store_true",
                        help="Also allow a full 16K document to fit in the first chunk. Diagnostic only.")
    args = parser.parse_args()
    require(os.getenv("ASCEND_RT_VISIBLE_DEVICES") == "0,1,2,3", "TP4 owner must bind all four visible NPUs")
    out = Path(os.environ["QWEN_RUN_EVIDENCE"]).resolve(strict=True)
    workers = out / "workers"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    args_plan = json.loads(args.plan.read_bytes())
    cmd = list(args_plan["argv"])
    require("serve" in cmd and "--speculative-config" in cmd and "--host" in cmd
            and cmd[cmd.index("--host")+1] == "127.0.0.1", "loopback MTP1 native plan required")
    if args.legacy_runtime:
        rt = args.legacy_runtime
        cmd = [str(rt / "exact-image-python-canonical-v1"), "-m", "vllm.entrypoints.openai.api_server",
               "--host", "127.0.0.1", "--port", str(port), "--model", str(rt / "model"),
               "--served-model-name", "qwen36", "--dtype", "bfloat16", "--tensor-parallel-size", "4",
               "--max-model-len", "34816", "--max-num-batched-tokens", "30000", "--max-num-seqs", "16",
               "--gpu-memory-utilization", "0.9", "--mamba-ssm-cache-dtype", "float32",
               "--limit-mm-per-prompt", '{"image":0,"video":0}', "--seed", "0", "--generation-config", "auto",
               "--enable-prefix-caching", "--mamba-cache-mode", "align", "--block-size", "1536",
               "--enable-chunked-prefill", "--enable-prompt-tokens-details",
               "--compilation-config", '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8,16],"pass_config":{"enable_sp":false}}']
    cmd[cmd.index("--port")+1] = str(port)
    model = cmd[cmd.index("--served-model-name")+1]
    raw = args.manifest.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == "82b82a0bf20f1838735983bd5f43216daeb203f72f5288e6c9c0dba481182932", "fixture")
    case = json.loads(raw)["cases"][1]
    prompt = case["prompt_token_ids"]
    size = 512
    start = case["segment_start"]
    body = prompt[start:start + size]
    public = [digest(body)]
    if args.full_body:
        require(args.long and case["segment_length"] == 16384, "full-body requires --long and 16K fixture")
        full_body = prompt[start:start+16384]
        public.append(digest(full_body))
        if not args.legacy_runtime:
            cmd[cmd.index("--max-num-batched-tokens")+1] = "21504"
            # Leave workspace for native FLA as well as the two resident documents.
            cmd[cmd.index("--gpu-memory-utilization")+1] = "0.82"
    env = {k:v for k,v in os.environ.items() if not k.startswith(("HYPIC_", "BOLE", "DELTA", "VLLM_"))}
    env.update(PYTHONPATH=str(args.site.resolve()), VLLM_WORKER_MULTIPROC_METHOD="spawn",
               VLLM_PLUGINS="ascend,ascend_kv_connector,ascend_model_loader,ascend_service_profiling,ascend_model,hypic_ascend",
               HCCL_DETERMINISTIC="true", TORCH_DEVICE_BACKEND_AUTOLOAD="0", VLLM_USE_V2_MODEL_RUNNER="0",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", VLLM_DISABLE_REQUEST_ID_RANDOMIZATION="1",
               HYPIC_ENABLE="1", HYPIC_VERIFY="1", HYPIC_PUBLIC_SHA256=",".join(public), HYPIC_RECEIPTS=str(workers))
    if args.long:
        env["VLLM_SERVER_DEV_MODE"] = "1"  # loopback-only cache reset between identical prompts
    write(out/"launch.json", dict(command=cmd, public=public, launcher_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                                   site=env["PYTHONPATH"], partial_workload=True))
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def request(label, ids, n, mode=None):
        data = dict(model=model, prompt=ids, temperature=0, seed=0, ignore_eos=True,
                    return_token_ids=True, min_tokens=n, max_tokens=n, stream=False)
        if mode:
            data["vllm_xargs"] = dict(hypic_probe_id=label, hypic_mode=mode)
        req = urllib.request.Request(url + "/v1/completions", data=json.dumps(data).encode(),
                                     headers={"Content-Type": "application/json", "X-Request-Id":label})
        with client.open(req, timeout=600) as response:
            value = json.load(response)
        write(out / (label + ".json"), value)
        choice = value["choices"][0]
        require(value["usage"]["prompt_tokens"] == len(ids) and value["usage"]["completion_tokens"] == n
                and choice["finish_reason"]=="length" and len(choice["token_ids"]) == n, "incomplete "+label)
        print(label, len(ids), n, flush=True)
        return choice["token_ids"]

    def ranks(prefix):
        files = sorted(workers.glob(prefix + "-*.jsonl"))
        require(len(files) == 4, f"{prefix}: expected four rank files, got {len(files)}")
        return [[json.loads(line) for line in f.read_text().splitlines()] for f in files]

    def abort(*_):
        raise RuntimeError("interrupted by device owner")

    signal.signal(signal.SIGTERM, abort)
    with (out / "server.stdout").open("xb") as log, (out / "server.stderr").open("xb") as err:
        proc = subprocess.Popen(cmd, stdout=log, stderr=err, env=env, start_new_session=True)
    try:
        write(out/"pid.json", dict(pid=proc.pid, start_ticks=Path(f"/proc/{proc.pid}/stat").read_text().split()[21]))
        for _ in range(600):
            if proc.poll() is not None:
                raise RuntimeError(f"server exited {proc.returncode}")
            try:
                with client.open(url+"/health", timeout=2) as reply:
                    if reply.status == 200:
                        break
            except OSError:
                time.sleep(1)
        else:
            raise TimeoutError("service startup")
        receipts = [json.loads(p.read_bytes()) for p in sorted(workers.glob("worker-*.json"))]
        require([x["physical_npu"] for x in receipts] == [2,3,4,5]
                and all(x["mtp"] == (args.legacy_runtime is None) for x in receipts), "missing TP4 workers")
        print("active", receipts[0]["source_sha256"], flush=True)
        hot = prompt[0:80] + body + prompt[-48:]
        native = request("off",hot,8,"off")
        request("warm",body,1,"warm")
        require(all(len(l)==1 and l[0]["admitted"] and l[0]["segment_sha256"]==digest(body)
                    for l in ranks("warm")), "missing cache admission")
        candidate = request("auto",hot,8)
        warmhits = ranks("hit")
        require(all(len(l)==1 and l[0]["skipped_rows"] == size-8 for l in warmhits),"no real hits")
        require(all(len(l)==64 and all(x["decode_handoff"] for x in l) for l in ranks("rank")), "no state handoff")
        second = prompt[120:232] + body + prompt[-64:]
        native2 = request("shift-off",second,8,"off")
        candidate2 = request("shift",second,8)
        require(all(len(l)==2 and l[-1]["segment_start"]==112 for l in ranks("hit")), "shifted control")
        negative = prompt[:80]+body[:-1]+[(body[-1]+1)%10000]+prompt[-48:]
        cold = request("negative-off",negative,8,"off")
        miss = request("negative",negative,8)
        require(cold == miss and all(len(l)==2 for l in ranks("hit")), "negative control")
        require(all(len(l)==128 for l in ranks("rank")), "second state handoff")
        write(out/"short.json", dict(full_token_match=native==candidate, native=native, candidate=candidate,
                                     verified_layers=128*4, requests=7, shifted_starts=[80,112],
                                     shifted_match=native2==candidate2, miss_match=cold==miss,
                                     first_diff=next((k+1 for k,(a,b) in enumerate(zip(native,candidate)) if a!=b),None)))
        if args.long:
            def reset():
                req = urllib.request.Request(url+"/reset_prefix_cache", data=b"", method="POST")
                with client.open(req, timeout=120) as reply:
                    require(reply.status == 200 and reply.read().strip() != b"false", "APC reset failed")
            reset()
            if args.full_body:
                request("warm-full", full_body, 1, "warm")
                require(all(len(l)==2 and l[-1]["admitted"] and l[-1]["segment_sha256"]==digest(full_body)
                            for l in ranks("warm")), "16K document was not admitted")
                reset()
            control = request("long-off", prompt, 512,"off")
            if args.full_body:
                reset()
                request("long-repeat", prompt, 512, "off")
            reset()
            trial = request("long-hot", prompt, 512)
            require(all(len(l)==3 and l[-1]["segment_sha256"] == public[-1]
                        for l in ranks("hit")), "long path did not reuse expected document")
            require(all(len(l)==192 for l in ranks("rank")), "long handoff incomplete")
            write(out/"long.json",dict(full_token_match=control==trial, diagnostic_only=True,
                                        first_diff=next((k+1 for k,(a,b) in enumerate(zip(control,trial)) if a!=b),None)))
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=55)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=10)
        write(out/"cleanup.json",dict(pid=proc.pid, server_exit=proc.returncode))


if __name__ == "__main__":
    run()
