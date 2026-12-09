"""Wait for a free target window, then use the existing MAIN admission only."""

import argparse
import json
from pathlib import Path
import re
import signal
import subprocess
import tempfile
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("window", "project", "runtime", "source", "manifest"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--proof", type=Path)
    parser.add_argument("--qualification", action="store_true")
    parser.add_argument("--observe-batches", action="store_true")
    parser.add_argument("--fuse-mixed-fa", action="store_true")
    parser.add_argument("--native-decode-graphs", action="store_true")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--requests", type=int, default=4)
    parser.add_argument("--output-tokens", type=int, default=64)
    parser.add_argument("--batch-tokens", type=int)
    parser.add_argument("--memory-utilization", type=float, default=0.8)
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--seconds", type=int, default=450)
    parser.add_argument("--stage", default="hypic-paper-tp4-mixed-hoisted-repeat-c4-queued-20261209")
    parser.add_argument("--priority-wait", type=int, default=900)
    args = parser.parse_args()
    if not 1 <= args.priority_wait <= 1800:
        parser.error("priority wait must be bounded by 1800 seconds")
    if (args.qualification == bool(args.proof) or args.observe_batches and not args.qualification
            or not 1 <= args.concurrency <= 16 or not args.concurrency <= args.requests <= 40
            or args.requests < 2 or not 2 <= args.output_tokens <= 1024
            or not 0.5 <= args.memory_utilization <= 0.9
            or not 1 <= args.seconds <= 10800
            or args.batch_tokens is not None and not 1536 <= args.batch_tokens <= 34816
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}", args.stage)):
        parser.error("invalid bounded MAIN screen profile or qualification/proof combination")
    args.repeats = args.repeats if args.repeats is not None else (1 if args.qualification else 3)
    if not 1 <= args.repeats <= 3 or args.qualification and args.repeats != 1:
        parser.error("qualification uses one pair; timing uses one to three pairs")
    for name in ("window", "project", "runtime", "source", "manifest"):
        setattr(args, name, getattr(args, name).resolve(strict=True))
    if args.proof:
        args.proof = args.proof.resolve(strict=True)
    queue = Path(tempfile.mkdtemp(prefix="hypic-paper-tp4-screen-queue-", dir=args.window))
    print("queue_evidence=" + str(queue), flush=True)
    command = ["python3", str(args.project / ".agents/workstreams/qwen36-damp-ascend-20261006/yyp-device-admission/main_admit.py"),
               "--config", str(args.window / "YYP_LEASE_CONFIG.json"), "--wait-seconds", "420",
               "tp4", args.stage, "--",
               "timeout", "-k", "40s", str(args.seconds) + "s", str(args.runtime / "exact-image-python-canonical-v1"),
               str(args.source / "run_vllm_hypic_activation.py"),
               "--runtime", str(args.runtime), "--model", str(args.runtime / "model"),
               "--max-model-len", "34816", "--batch-worker", "--screen-manifest", str(args.manifest),
               "--worker-concurrency", str(args.concurrency),
               "--screen-concurrency", str(args.concurrency), "--screen-requests", str(args.requests),
               "--screen-output-tokens", str(args.output_tokens),
               "--gpu-memory-utilization", str(args.memory_utilization),
               "--screen-repeats", str(args.repeats)]
    if args.proof:
        command += ["--activation-proof", str(args.proof)]
    if args.batch_tokens is not None:
        command += ["--max-num-batched-tokens", str(args.batch_tokens)]
    if args.observe_batches:
        command += ["--observe-batches"]
    if args.fuse_mixed_fa:
        command += ["--fuse-mixed-fa"]
    if args.native_decode_graphs:
        command += ["--native-decode-graphs"]
    (queue / "request.json").write_text(json.dumps({"command": command, "priority_wait": args.priority_wait,
                                                   "physical_npus": [2, 3, 4, 5]}, indent=2) + "\n")
    deadline, child, previous = time.monotonic() + args.priority_wait, None, None

    def stop(sig, _frame):
        if child is not None and child.poll() is None:
            child.send_signal(sig)
        raise SystemExit(128 + sig)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    with (queue / "queue.log").open("a", buffering=1) as log:
        while time.monotonic() < deadline:
            reason = "MAIN already reserved"
            if not (args.window / ".main-state/tp4.json").exists():
                try:
                    result = subprocess.run(["npu-smi", "info"], capture_output=True, text=True, timeout=10)
                    free = {int(x) for x in re.findall(r"No running processes found in NPU ([2-5])\b", result.stdout)}
                    reason = "target devices busy or unverified"
                    # This observation grants no device authority. MAIN repeats its own checks.
                    if result.returncode == 0 and free == {2, 3, 4, 5}:
                        log.write("attempting existing MAIN admission\n")
                        child = subprocess.Popen(command, stdout=log, stderr=log)
                        code = child.wait()
                        child = None
                        if code != 75:
                            (queue / "exit_code").write_text(str(code) + "\n")
                            print("MAIN_exit=" + str(code), flush=True)
                            return code
                        reason = "MAIN admission race or resource rejection; preserved in queue.log"
                except subprocess.TimeoutExpired:
                    reason = "npu-smi observation timeout"
            if reason != previous:
                log.write(str(time.time()) + " " + reason + "\n")
                print(reason, flush=True)
                previous = reason
            time.sleep(min(15, max(0, deadline - time.monotonic())))
    (queue / "exit_code").write_text("75\n")
    print("priority_wait_deadline; no successful model dispatch", flush=True)
    return 75


if __name__ == "__main__":
    raise SystemExit(main())
