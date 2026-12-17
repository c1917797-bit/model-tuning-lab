"""Run one arm of the archived HYPIC v2p2 reload check in an existing 0.30 environment."""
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
from zipfile import ZipFile

PLAN = "9a23d6d012a5472958b8d328217ddd07961dbf5b9ab6eaa47d4bf5a459df7d4d"
CASES = "82b82a0bf20f1838735983bd5f43216daeb203f72f5288e6c9c0dba481182932"
SOURCE = "9fa75d60e0dfb59c0edf230a440ed3ec54a44373e47f5aa94feb58dde625b54c"
WHEEL = "6bdea04dc2e0e19df1dee9ba84fa9b49e9805db32db75d710183317706c9df66"
DOC = "93ba1ffd678a3f620f843019138ae6b380d907ff5115f8fa020c1eee43bd5110"
STOCK = "ascend,ascend_kv_connector,ascend_model_loader,ascend_service_profiling,ascend_model"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def save(path, data):
    with path.open("xb") as file:
        file.write(data if isinstance(data, bytes) else canonical(data)+b"\n")


def verify_site(site):
    wheel = site.parent/"wheels"/"hypic_ascend-0.3.0.dev5-py3-none-any.whl"
    require(sha(wheel.read_bytes()) == WHEEL, "wheel changed")
    root = site/"hypic_ascend"
    digest = hashlib.sha256()
    with ZipFile(wheel) as archive:
        for path in sorted(root.rglob("*.py")):
            data = path.read_bytes()
            require(data == archive.read(path.relative_to(site).as_posix()), "installed module")
            digest.update(path.relative_to(root).as_posix().encode() + b"\0" + hashlib.sha256(data).digest())
        info = "hypic_ascend-0.3.0.dev5.dist-info/entry_points.txt"
        require(archive.read(info) == (site/info).read_bytes() and
                b"hypic_ascend = hypic_ascend.plugin:register" in archive.read(info), "general plugin")
    require(digest.hexdigest() == SOURCE and
            {p.name for p in site.iterdir()} <= {"hypic_ascend", "bin", "hypic_ascend-0.3.0.dev5.dist-info"},
            "unexpected plugin tree")


def request(client, url, out, label, tokens, count):
    body = canonical(dict(model="qwen38-27b", prompt=tokens, temperature=0, seed=0, ignore_eos=True,
                          return_token_ids=True, min_tokens=count, max_tokens=count, stream=True,
                          stream_options={"include_usage": True}))
    save(out/(label+".request"), body)
    req = urllib.request.Request(url+"/v1/completions", data=body,
                                 headers={"Content-Type": "application/json", "Accept": "text/event-stream",
                                          "X-Request-Id": "reload-"+label})
    wire = bytearray()
    events, ids, usage, finish = [], [], [], []
    ident = first = last = None
    ended = False
    start = time.monotonic_ns()
    try:
        with client.open(req, timeout=600) as response:
            status = response.status
            for line in response:
                stamp = time.monotonic_ns()
                offset = len(wire)
                wire.extend(line)
                if not line.startswith(b"data:"):
                    continue
                events.append([offset, stamp])
                payload = line[5:].strip()
                require(not ended, "extra payload after DONE")
                if payload == b"[DONE]":
                    ended = True
                    continue
                item = json.loads(payload)
                ident = ident or item["id"]
                require(item["id"] == ident, "unexpected response")
                if item.get("usage") is not None:
                    usage.append(item["usage"])
                for choice in item["choices"]:
                    require(choice["index"] == 0, "choice")
                    part = choice.get("token_ids") or []
                    if part:
                        first = first or stamp
                        last = stamp
                        ids.extend(part)
                    if choice.get("finish_reason") is not None:
                        finish.append(choice["finish_reason"])
            done = time.monotonic_ns()
    finally:
        save(out/(label+".sse"), bytes(wire))
        save(out/(label+".events.json"), events)
    require(ended and status == 200 and len(usage) == 1 and len(ids) == count and finish == ["length"]
            and usage[0]["prompt_tokens"] == len(tokens) and usage[0]["completion_tokens"] == count, label)
    save(out/(label+".json"), dict(request_sha256=sha(body), response_id=ident, status=status,
                                  submit_ns=start, first_ns=first, last_ns=last, done_ns=done,
                                  usage=usage[0], output_token_ids=ids, sse_sha256=sha(wire), finish_reason="length"))
    print(label, count, "TTFT_ms", round((first-start)/1e6, 2), "E2E_s", round((done-start)/1e9, 3),
          "APC", (usage[0].get("prompt_tokens_details") or {}).get("cached_tokens"), flush=True)


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("A", "B"))
    for name in ("plan", "manifest", "site"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    require(os.environ.get("ASCEND_RT_VISIBLE_DEVICES") == "0,1,2,3", "MAIN visibility")
    require(sha(args.plan.read_bytes()) == PLAN and sha(args.manifest.read_bytes()) == CASES, "frozen inputs")
    verify_site(args.site)
    cmd = json.loads(args.plan.read_bytes())["argv"]
    require(cmd[cmd.index("--host")+1] == "127.0.0.1" and "--enable-prefix-caching" in cmd and
            json.loads(cmd[cmd.index("--speculative-config")+1])["num_speculative_tokens"] == 1, "APC/MTP1")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    cmd[cmd.index("--port")+1] = str(port)
    # Both arms use the earlier successful full-document memory envelope.
    cmd[cmd.index("--max-num-batched-tokens")+1] = "21504"
    cmd[cmd.index("--gpu-memory-utilization")+1] = "0.82"
    cases = json.loads(args.manifest.read_bytes())["cases"]
    left, right = cases[1]["prompt_token_ids"], cases[40]["prompt_token_ids"]
    doc = left[3264:3264+16384]
    require(sha(canonical(doc)) == DOC and doc == right[5760:5760+16384] and left[:3072] == right[:3072],
            "public segment")
    tasks = [("warm", doc, 1), ("prefix", left[:3072], 1), ("case01", left, 512), ("case40", right, 512)]
    opt = args.arm == "B"
    base = dict(VLLM_WORKER_MULTIPROC_METHOD="spawn", VLLM_PLUGINS=STOCK,
                HCCL_DETERMINISTIC="true", TORCH_DEVICE_BACKEND_AUTOLOAD="0", VLLM_USE_V2_MODEL_RUNNER="0",
                HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", VLLM_DISABLE_REQUEST_ID_RANDOMIZATION="1",
                ASCEND_RT_VISIBLE_DEVICES="0,1,2,3")
    for key in ("PATH", "HOME", "USER", "LANG", "LD_LIBRARY_PATH", "ASCEND_HOME_PATH", "ASCEND_OPP_PATH",
                "ASCEND_TOOLKIT_HOME", "ASCEND_AICPU_PATH", "ASCEND_VISIBLE_DEVICES", "PYTHONNOUSERSITE",
                "OMP_NUM_THREADS", "TASK_QUEUE_ENABLE", "HCCL_OP_EXPANSION_MODE", "PYTORCH_NPU_ALLOC_CONF"):
        if key in os.environ:
            base[key] = os.environ[key]
    env = base.copy()
    info = dict(arm=args.arm, command=cmd, env_sha256=sha(canonical(base)), mode="v2p2" if opt else "native",
                verify=False, source_sha256=SOURCE if opt else None, wheel_sha256=WHEEL if opt else None,
                plugins=STOCK+(",hypic_ascend" if opt else ""), launcher_sha256=sha(Path(__file__).read_bytes()),
                manifest_sha256=CASES, origin_plan_sha256=PLAN, tasks=[(k,len(x),n) for k,x,n in tasks])
    if args.plan_only:
        print(json.dumps(info))
        return
    out = Path(os.environ["QWEN_RUN_EVIDENCE"]).resolve(strict=True)
    workers = out/"workers"
    if opt:
        env.update(VLLM_PLUGINS=info["plugins"], PYTHONPATH=str(args.site.resolve()),
                   HYPIC_ENABLE="1", HYPIC_MODE="v2p2", HYPIC_VERIFY="0", HYPIC_PHYSICAL_NPUS="2,3,4,5",
                   HYPIC_RECEIPTS=str(workers), HYPIC_PUBLIC_SHA256=DOC)
    save(out/"launch.json", info)
    url = f"http://127.0.0.1:{port}"
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def stop(*_):
        raise RuntimeError("interrupted by device owner")

    signal.signal(signal.SIGTERM, stop)
    with (out/"server.stdout").open("xb") as log, (out/"server.stderr").open("xb") as err:
        proc = subprocess.Popen(cmd, stdout=log, stderr=err, env=env, start_new_session=True)
    try:
        save(out/"pid.json", dict(pid=proc.pid, start_ticks=Path(f"/proc/{proc.pid}/stat").read_text().split()[21]))
        for _ in range(600):
            require(proc.poll() is None, "service exited during startup")
            try:
                with client.open(url+"/health", timeout=2) as reply:
                    if reply.status == 200:
                        break
            except OSError:
                time.sleep(1)
        else:
            raise TimeoutError("service startup")
        if opt:
            ranks = [json.loads((workers/f"worker-{i}.json").read_bytes()) for i in range(4)]
            require(all(x["mode"] == "v2p2" and x["mtp"] and x["adapter"] == "0.30.0" and
                        x["physical_npu"] == i+2 and x["source_sha256"] == SOURCE for i,x in enumerate(ranks)),
                    "wrong plugin")
        print(args.arm, info["mode"], "ready", flush=True)
        for label, tokens, count in tasks:
            request(client, url, out, label, tokens, count)
            if opt and label == "warm":
                for i in range(4):
                    receipts = (workers/f"warm-{i}.jsonl").read_text().splitlines()
                    require(len(receipts)==1 and json.loads(receipts[0])["admitted"], "admission")
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=55)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=10)
        save(out/"cleanup.json", dict(pid=proc.pid, server_exit=proc.returncode))
    require(proc.returncode == 0, "service cleanup")


if __name__ == "__main__":
    run()
