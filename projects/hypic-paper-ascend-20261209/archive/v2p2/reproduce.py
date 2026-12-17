"""Recreate the archived service launch with the delivered runtime bytes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT.parents[1] / "monkeypatch" / "v2p2"
FILES = {
    "image-config.json": "660ce23a83574fdcd28ba126b07615829c06770c06fbdf6533f03cc4d90acdb1",
    "exact-image-python-canonical-v1": "d13b6085118494ab9d37e85b76656c8ab726cf14b2c72d3aaee90af915a7efc4",
}
MODEL = {
    "config.json": "69db4eb7196bc8190813231b3018ca05d8c2e3abc7b1af19d55c157af44a9d9c",
    "tokenizer.json": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "model.safetensors.index.json": "a8ad2c26fb707ff8c245806315b03e3b4b74595528492423af5dae0ce39b4d9b",
}
UPSTREAM = {
    "worker/model_runner_v1.py": "68c227842c63eda95108358f6fe50fb09585cab7275d8eae0ebb381753dc5405",
    "worker/worker.py": "c392da56095b255d47fe5ad7ffdfbedd269fe69851690e89a8d2ed44c073f6c3",
    "ops/gdn.py": "d6ec29919268178f5bf6e70e689c1d273d04b1cb1d84dc94efa7bbbc35490816",
    "compilation/acl_graph.py": "27f3b838f223dec86113649625f65b158969a30ce0265271d6a3ce1403db2491",
}


def verify(file, expected):
    if hashlib.sha256(file.read_bytes()).hexdigest() != expected:
        raise ValueError(f"source or input mismatch: {file}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("check", "qualify", "pairs", "quality"))
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--schedule", choices=("sync", "async"), default="sync")
    parser.add_argument("--proof", type=Path)
    args = parser.parse_args()
    rt, model = args.runtime.resolve(), args.model.resolve()
    worker = ROOT / "worker"
    launcher = (ROOT / "async" if args.schedule == "async" else worker) / "run_vllm_hypic_activation.py"
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        verify(ROOT / name, digest)
    sources = list(RUNTIME.glob("*.py"))
    if len(sources) != 9:
        raise ValueError("nine delivered runtime modules required")
    for path in sources:
        verify(path, hashlib.sha256((worker / path.name).read_bytes()).hexdigest())
    for directory, pins in ((rt, FILES), (model, MODEL),
                             (rt / "rootfs/vllm-workspace/vllm-ascend/vllm_ascend", UPSTREAM)):
        for path, digest in pins.items():
            verify(directory / path, digest)
    quality = args.phase == "quality"
    verify(args.manifest, "1cfa08f53107fb39d3e2016cb8784de36235169f42851f2853cf9b04d6de21ac"
           if quality else "82b82a0bf20f1838735983bd5f43216daeb203f72f5288e6c9c0dba481182932")
    if args.phase == "check":
        print("PASS archive, delivered modules, image, model metadata, fixture and upstream pins")
        return
    if (args.phase == "pairs") != (args.proof is not None) or (quality and args.schedule != "sync"):
        parser.error("pairs requires --proof from the same schedule. Quality uses sync only")
    if not os.getenv("QWEN_RUN_EVIDENCE") or os.getenv("ASCEND_RT_VISIBLE_DEVICES") != "0,1,2,3":
        parser.error("run under the TP4 owner with a new evidence directory and verified physical 2-5")
    if args.proof:
        previous = json.loads((args.proof / "activation_launch.json").read_bytes())
        if (args.proof / "exit_code").read_text().strip() != "0":
            parser.error("qualification failed or incomplete")
        verify(launcher, previous["launcher_sha256"])
    out = Path(os.environ["QWEN_RUN_EVIDENCE"]).resolve(strict=True)
    work = out / "replay-worker"
    work.mkdir(mode=0o700)
    for path in worker.glob("*.py"):
        deployed = RUNTIME / path.name
        src = launcher if path.name == launcher.name else deployed if deployed.exists() else path
        shutil.copyfile(src, work / path.name)
    cmd = [str(rt / "exact-image-python-canonical-v1") if quality else sys.executable,
           "-B", str(work / launcher.name), "--runtime", str(rt), "--model", str(model),
           "--batch-worker", "--worker-concurrency", "16", "--max-model-len", "34816",
           "--max-num-batched-tokens", "30000", "--gpu-memory-utilization", "0.9",
           "--startup-seconds", "900", "--native-decode-graphs"]
    if quality:
        cmd += ["--quality-manifest", str(args.manifest.resolve()), "--native-prefix-cache",
                "--max-capsules", "16", "--quality-concurrency", "16"]
    else:
        cmd += ["--screen-manifest", str(args.manifest.resolve()), "--screen-concurrency", "16",
                "--screen-requests", "40", "--screen-output-tokens", "1024",
                "--screen-repeats", "3" if args.proof else "1"]
        if args.proof:
            cmd += ["--activation-proof", str(args.proof.resolve())]
    with (out / "replay-argv.json").open("x") as handle:
        json.dump(cmd, handle)
    os.execv(cmd[0], cmd)


if __name__ == "__main__":
    main()
