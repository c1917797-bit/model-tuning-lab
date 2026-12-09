"""Wait for a free target window, then use the existing MAIN admission only."""

import argparse
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import tempfile
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("window", "project", "runtime", "source", "proof", "manifest"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--priority-wait", type=int, default=900)
    args = parser.parse_args()
    if not 1 <= args.priority_wait <= 1800:
        parser.error("priority wait must be bounded by 1800 seconds")
    for name in ("window", "project", "runtime", "source", "proof", "manifest"):
        setattr(args, name, getattr(args, name).resolve(strict=True))
    queue = Path(tempfile.mkdtemp(prefix="hypic-paper-tp4-screen-queue-", dir=args.window))
    print("queue_evidence=" + str(queue), flush=True)
    command = ["python3", str(args.project / ".agents/workstreams/qwen36-damp-ascend-20261006/yyp-device-admission/main_admit.py"),
               "--config", str(args.window / "YYP_LEASE_CONFIG.json"), "--wait-seconds", "420",
               "tp4", "hypic-paper-tp4-mixed-hoisted-repeat-c4-queued-20261209", "--",
               "timeout", "-k", "40s", "450s", str(args.runtime / "exact-image-python-canonical-v1"),
               str(args.source / "run_vllm_hypic_activation.py"),
               "--runtime", str(args.runtime), "--model", str(args.runtime / "model"),
               "--max-model-len", "34816", "--batch-worker", "--screen-manifest", str(args.manifest),
               "--screen-concurrency", "4", "--screen-requests", "4",
               "--activation-proof", str(args.proof), "--screen-repeats", "3"]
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

