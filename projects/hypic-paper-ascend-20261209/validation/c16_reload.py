"""0.30 native decode graphs, C16 archived input, one new service per arm."""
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

import hypic_c16_client as workload

PLAN = "9a23d6d012a5472958b8d328217ddd07961dbf5b9ab6eaa47d4bf5a459df7d4d"
CASES = "82b82a0bf20f1838735983bd5f43216daeb203f72f5288e6c9c0dba481182932"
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
    wheel, = (site.parent/"wheels").glob("hypic_ascend-*.whl")
    root = site/"hypic_ascend"
    digest = hashlib.sha256()
    with ZipFile(wheel) as archive:
        files = {path.relative_to(site).as_posix() for path in root.rglob("*.py")}
        require(files and files == {k for k in archive.namelist() if k.endswith(".py")}, "module inventory")
        for path in sorted(root.rglob("*.py")):
            data = path.read_bytes()
            require(data == archive.read(path.relative_to(site).as_posix()), "installed module")
            digest.update(path.relative_to(root).as_posix().encode() + b"\0" + hashlib.sha256(data).digest())
        info, = [name for name in archive.namelist() if name.endswith(".dist-info/entry_points.txt")]
        require(archive.read(info) == (site/info).read_bytes() and
                b"hypic_ascend = hypic_ascend.plugin:register" in archive.read(info), "general plugin")
    require({p.name for p in site.iterdir()} <= {"hypic_ascend", "bin", info.split("/")[0]}, "unexpected path")
    return digest.hexdigest(), sha(wheel.read_bytes())


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("A", "B"))
    for name in ("plan", "manifest", "site"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--memory", default="0.90")
    parser.add_argument("--budget", default="30000")
    parser.add_argument("--block", default="1536")
    parser.add_argument("--compilation", type=int, default=3, choices=(0,3))
    args = parser.parse_args()
    require(os.environ.get("ASCEND_RT_VISIBLE_DEVICES") == "0,1,2,3", "MAIN visibility")
    require(sha(args.plan.read_bytes()) == PLAN and sha(args.manifest.read_bytes()) == CASES, "frozen inputs")
    source, wheel = verify_site(args.site) if args.arm == "B" else (None, None)
    cmd = json.loads(args.plan.read_bytes())["argv"]
    require(cmd[cmd.index("--host")+1] == "127.0.0.1" and "--enable-prefix-caching" in cmd and
            json.loads(cmd[cmd.index("--speculative-config")+1])["num_speculative_tokens"] == 1, "APC/MTP1")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    cmd[cmd.index("--port")+1] = str(port)
    cmd.remove("--enforce-eager")
    cmd.remove("--no-async-scheduling")
    i = cmd.index("--speculative-config")
    del cmd[i:i+2]
    for flag, value in (("--max-model-len", "34816"), ("--max-num-seqs", "16"),
                        ("--max-num-batched-tokens", args.budget), ("--gpu-memory-utilization", args.memory)):
        cmd[cmd.index(flag)+1] = value
    compilation = dict(mode=args.compilation, cudagraph_mode="FULL_DECODE_ONLY",
                       cudagraph_capture_sizes=[1, 2, 4, 8, 16], pass_config=dict(enable_sp=False))
    cmd.extend(["--async-scheduling", "--block-size", args.block, "--compilation-config",
                canonical(compilation).decode()])
    tasks = workload.workload(args.manifest)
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
                verify=False, source_sha256=source, wheel_sha256=wheel,
                client_sha256=sha(Path(workload.__file__).read_bytes()),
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
            require(all(x["mode"] == "v2p2" and not x["mtp"] and x["adapter"] == "0.30.0" and
                        x["physical_npu"] == i+2 and x["source_sha256"] == source for i,x in enumerate(ranks)),
                    "wrong plugin")
        print(args.arm, info["mode"], "ready", flush=True)
        workload.run(url, out, args.manifest)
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
