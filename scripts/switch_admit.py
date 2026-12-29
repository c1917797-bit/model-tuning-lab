"""One foreground MAIN admission per stage. Never starts or stops another user's service."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys

from switch_release import collect, check

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def checkpoint(root, expected):
    """CPU only. Check actual files and tensor bounds without loading the weights."""
    meta = {"config.json": "config_sha256", "model.safetensors.index.json": "index_sha256"}
    if "tokenizer_sha256" in expected:
        meta["tokenizer.json"] = "tokenizer_sha256"
    for file, key in meta.items():
        raw = (root/file).read_bytes()
        check(hashlib.sha256(raw).hexdigest() == expected[key], "checkpoint drift: "+file)
        if key == "index_sha256":
            index = json.loads(raw)["weight_map"]
    check(isinstance(index, dict) and index, "empty weight index")
    shards = {}
    for name, file in index.items():
        check(re.fullmatch(r"[a-zA-Z0-9._-]+\.safetensors", file), "invalid shard name")
        shards.setdefault(file, []).append(name)
    for file, names in shards.items():
        with (root/file).open("rb") as stream:
            length = int.from_bytes(stream.read(8), "little")
            check(0 < length <= 64 << 20, "invalid header")
            header = json.loads(stream.read(length))
            size = os.fstat(stream.fileno()).st_size - length - 8
            for name in names:
                check(name in header, "missing tensor")
                a, b = header[name]["data_offsets"]
                check(type(a) is int and type(b) is int and 0 <= a < b <= size,
                      "invalid tensor offsets")
    return {"tensors":len(index), "shards":len(shards)}


def command(args, plan, parent):
    check(re.fullmatch("mst-[A-Za-z0-9_-]{1,60}", args.stage), "invalid unique stage")
    check(plan["deployment_permitted"] is False, "must be a screening plan")
    scripts = ["switch_projection.py", "switch_trial.py", "switch_planner.py"]
    if plan["mode"] == "engine":
        scripts.append("switch_engine.py")
    check(plan["scripts"] == {n:sha(HERE/n) for n in scripts},
          "runner drift")
    check(args.owner.name == "main_admit.py" and args.config.name == "YYP_LEASE_CONFIG.json",
          "use the live MAIN scheduler and current reviewed configuration")
    head = [sys.executable, "-B", str(args.owner), "--config", str(args.config)]
    env = dict(parent)
    for k in ("PYTHONPATH", "PYTHONHOME", "ASCEND_VISIBLE_DEVICES","ASCEND_RT_VISIBLE_DEVICES"):
        env.pop(k, None)
    env.update(PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
    if plan["mode"] == "projection":
        check(not args.source_report and args.source_model and args.card in (2,3,4,5),
              "select one physical card and both model directories")
        for side, root in (("source", args.source_model), ("target", args.model)):
            print(side, checkpoint(root, plan[side]), flush=True)
        return (head + ["single", args.stage, str(args.card), "105", "--", "/bin/bash", "-c",
                'set -e; source /usr/local/Ascend/cann/set_env.sh; '
                'export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/driver:${LD_LIBRARY_PATH:-}"; '
                'exec python3 -B "$@"', "mst", str(HERE/"switch_trial.py"), str(args.plan),
                str(args.source_model), str(args.model), str(args.out)], env, [args.card])
    check(plan["mode"] == "engine" and args.image and not args.source_model
          and args.card is None, "TP4 requires the pinned official image")
    python = args.image/"exact-image-python"
    check(sha(python) == "a1f436205241e6d71d23e76f2cde8f2054abe30aab55ff7c7db07a1f98336773"
          and sha(args.image/"image-manifest.json") ==
          "61584d790fa3668e7c43f0eb50a3e3a86d94b3eed15bce5ac82391ed383df229",
          "unreviewed vendor environment")
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", VLLM_NO_USAGE_STATS="1",
               VLLM_DO_NOT_TRACK="1", VLLM_WORKER_MULTIPROC_METHOD="spawn",
               VLLM_PLUGINS="ascend,ascend_kv_connector,ascend_model_loader,ascend_service_profiling,ascend_model",
               HCCL_DETERMINISTIC="true", ASCEND_RT_VISIBLE_DEVICES="0,1,2,3")
    side = "target" if args.source_report else "source"
    print(side, checkpoint(args.model, plan[side]), flush=True)
    tail = []
    if args.source_report:
        from switch_release import verify
        from switch_engine import select, validate
        verify(json.loads(proof_path(args.source_report).read_bytes()), args.source_report, [2,3,4,5])
        report = json.loads(args.source_report.read_bytes())
        validate(plan, report)
        check(report["complete"] is True, "incomplete source run")
        print("first target batch", select(report, []), flush=True)
        tail = ["--source", str(args.source_report)]
    return (head + ["--wait-seconds","15","tp4",args.stage,"--","timeout","-k","35s","385s",
            str(python),"-B",str(HERE/"switch_engine.py"),str(args.plan),str(args.model),
            str(args.out),*tail], env, [2,3,4,5])


def proof_path(report):
    return report.with_name(report.stem + "-proof.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("owner","config","model","plan","out","source-model","source-report","image"):
        parser.add_argument("--"+name, type=lambda s: Path(s).resolve(),
                            required=name in ("owner","config","model","plan","out"))
    parser.add_argument("--card", type=int)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--check-only", action="store_true", help="never call MAIN")
    args = parser.parse_args()
    check(platform.node()=="chicaihong" and platform.system()=="Linux", "wrong host")
    plan = json.loads(args.plan.read_bytes())
    raw = json.dumps(plan,allow_nan=False,sort_keys=True,separators=(",",":")).encode()
    check(hashlib.sha256(raw).hexdigest()==args.plan_sha256, "unapproved plan")
    cmd, env, cards = command(args,plan,os.environ)
    log = args.out.with_suffix(".log")
    proof = proof_path(args.out)
    check(not any(p.exists() for p in (args.out, proof, log)), "preserve prior evidence")
    check(args.owner.is_file() and args.config.is_file() and os.access(args.out.parent, os.W_OK),
          "unavailable scheduler, lease or output directory")
    if args.check_only:
        print("CPU preparation passed. No device requested.")
        return
    os.umask(0o077)
    with log.open("xb") as f:
        subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    release = collect(log,args.out,cards)
    with proof.open("x") as f:
        json.dump(release,f)


if __name__ == "__main__":
    main()
