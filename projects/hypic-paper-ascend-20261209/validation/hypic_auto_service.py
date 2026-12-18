"""Matched isolated services for the Qwen3.8 automatic-prefix integration."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    with path.open("x") as output:
        json.dump(data, output, sort_keys=True)


def check(valid, note):
    if not valid:
        raise RuntimeError(note)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=("A", "B"))
    parser.add_argument("plan", type=Path)
    parser.add_argument("--site", type=Path)
    parser.add_argument("--budget", type=int, default=40960)
    parser.add_argument("--memory", default="0.90")
    parser.add_argument("--rounds", default="3")
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    base = Path(__file__).resolve().parent
    evidence = Path(os.environ["QWEN_RUN_EVIDENCE"])
    model = (base/"model").resolve()
    fixture = base/"manifest.json"
    waves = base/("hypic_multi_probe.py" if args.probe else "fixed_prefix_waves.py")
    check(sha(args.plan)=="9a23d6d012a5472958b8d328217ddd07961dbf5b9ab6eaa47d4bf5a459df7d4d" and
          sha(fixture)=="bc570005943d291dabdbe72e78026924c903130aa44bf54669c21955c7ee2f7d" and
          sha(model/"config.json")=="191e0af232104ed8b65258cf3fb2b842e288008baca7633c11b82a1ac7203aab" and
          sha(model/"tokenizer.json")=="0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3",
          "unverified model, plan or prompt")
    cmd = json.loads(args.plan.read_bytes())["argv"]
    check(Path(cmd[3]).resolve()==model and os.environ["ASCEND_RT_VISIBLE_DEVICES"]=="0,1,2,3", "device/model")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port = sock.getsockname()[1]
    cmd.remove("--enforce-eager")
    cmd.remove("--no-async-scheduling")
    i = cmd.index("--speculative-config")
    del cmd[i:i+2]
    for k, v in (("--port",port), ("--max-model-len",40960), ("--max-num-batched-tokens",args.budget),
                 ("--gpu-memory-utilization",args.memory)):
        cmd[cmd.index(k)+1] = str(v)
    cmd[cmd.index("--enable-prefix-caching")] = "--no-enable-prefix-caching"
    cmd[cmd.index("--mamba-cache-mode")+1] = "none"
    cmd.extend(["--async-scheduling", "--compilation-config",
                json.dumps(dict(mode=3,cudagraph_mode="FULL_DECODE_ONLY",
                                cudagraph_capture_sizes=[1,4,8,12,16,24,32],pass_config={"enable_sp":False}))])
    env = {k:os.environ[k] for k in ("PATH","HOME","USER","LANG","LD_LIBRARY_PATH","ASCEND_HOME_PATH",
        "ASCEND_OPP_PATH","ASCEND_TOOLKIT_HOME","ASCEND_AICPU_PATH","ASCEND_VISIBLE_DEVICES",
        "PYTHONNOUSERSITE","OMP_NUM_THREADS","TASK_QUEUE_ENABLE","HCCL_OP_EXPANSION_MODE",
        "PYTORCH_NPU_ALLOC_CONF") if k in os.environ}
    env.update(VLLM_WORKER_MULTIPROC_METHOD="spawn",
               VLLM_PLUGINS="ascend,ascend_kv_connector,ascend_model_loader,ascend_service_profiling,ascend_model",
               HCCL_DETERMINISTIC="true",TORCH_DEVICE_BACKEND_AUTOLOAD="0",VLLM_USE_V2_MODEL_RUNNER="0",
               HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",ASCEND_RT_VISIBLE_DEVICES="0,1,2,3")
    host_hash = hashlib.sha256(json.dumps(env,sort_keys=True).encode()).hexdigest()
    wheel = None
    if args.arm == "B":
        site = args.site.resolve(strict=True)
        whl, = (site.parent/"wheels").glob("hypic_prefix-*.whl")
        from zipfile import ZipFile
        with ZipFile(whl) as z:
            check(all((site/f).read_bytes()==z.read(f) for f in z.namelist()
                       if f.endswith((".py","entry_points.txt"))), "wheel installation")
        wheel = sha(whl)
        cmd.append("--enable-hypic")
        env.update(VLLM_PLUGINS=env["VLLM_PLUGINS"]+",hypic_prefix", PYTHONPATH=str(site),
                   HYPIC_TRACE="1", HYPIC_TRACE_DIR=str(evidence/"prefix"))
    write(evidence/"launch.json", dict(arm=args.arm, cmd=cmd, plugin_list=env["VLLM_PLUGINS"],
          base_env=host_hash, wheel=wheel, manifest=sha(fixture), client=sha(waves), launcher=sha(Path(__file__))))
    url = f"http://127.0.0.1:{port}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    def abort(*_):
        raise SystemExit(124)
    signal.signal(signal.SIGTERM,abort)
    with (evidence/"server.stdout").open("xb") as out,(evidence/"server.stderr").open("xb") as err:
        proc = subprocess.Popen(cmd,env=env,stdout=out,stderr=err,start_new_session=True)
    try:
        write(evidence/"pid.json",dict(pid=proc.pid,start_ticks=Path(f"/proc/{proc.pid}/stat").read_text().split()[21]))
        for _ in range(600):
            check(proc.poll() is None,"server failed")
            try:
                with opener.open(url+"/health",timeout=2) as reply:
                    if reply.status==200:
                        break
            except OSError:
                time.sleep(1)
        else:
            raise TimeoutError("service startup")
        print(args.arm,"ready",flush=True)
        if args.probe:
            client_env = os.environ.copy()
            client_env.update(TORCH_DEVICE_BACKEND_AUTOLOAD="0", TOKENIZERS_PARALLELISM="false")
            subprocess.run([cmd[0],"-B",str(waves),"run","--url",url,"--model","qwen38-27b",
                            "--data",str(base/"data.json"),"--ensemble",str(base/"127.json"),
                            "--manifest",str(fixture),"--tokenizer",str(model/"tokenizer.json"),
                            "--output",str(evidence/"probe")],check=True,env=client_env)
        else:
            subprocess.run([sys.executable,"-B",str(waves),"--url",url,"--model","qwen38-27b",
                            "--manifest",str(fixture),"--output",str(evidence/"waves"),"--rounds",args.rounds],
                           check=True)
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid,signal.SIGTERM)
            try:
                proc.wait(timeout=55)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL)
                proc.wait(timeout=10)
        write(evidence/"cleanup.json",dict(pid=proc.pid,server_exit=proc.returncode))
    check(proc.returncode==0,"server cleanup")


if __name__=="__main__":
    main()
