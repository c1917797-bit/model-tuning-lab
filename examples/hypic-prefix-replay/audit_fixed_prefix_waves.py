"""Audit two fixed_prefix_waves.py outputs against the original manifest.

Usage: python3 -B audit_fixed_prefix_waves.py A B manifest.json
Each arm must have three complete rounds and every response must reach its
requested length, including the two warmups. Output differences are reported.
"""
import importlib.util
from pathlib import Path
import re
import sys


# The shared verifier looks up inputs and replay in its own module. Load a
# private copy so importing this file leaves the natural-EOS verifier untouched.
source = Path(__file__).with_name("audit_prefix_waves.py")
spec = importlib.util.spec_from_file_location("_fixed_wave_verifier", source)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
original_inputs = base.inputs
original_replay = base.replay


def inputs(manifest, config):
    common, tasks = original_inputs(manifest, config)
    digest = config["base_client_sha256"]
    base.require(re.fullmatch("[a-f0-9]{64}", digest), "invalid base client digest")
    common.update(base_client_sha256=digest, min_tokens=[1, 1024, 1024, 1024])
    common["sampling"]["ignore_eos"] = True
    raw = manifest.read_bytes()
    base.require(base.digest(raw) == common["manifest_sha256"], "manifest changed during audit")
    prompts = base.decode(raw)["prompts"]
    for task, ids in zip(tasks, prompts, strict=True):
        length = 1 if task["index"] < 2 else 1024
        body = base.compact({**common["sampling"], "prompt": ids,
                             "max_tokens": length, "min_tokens": length})
        task.update(min_tokens=length, request_sha256=base.digest(body))
    return common, tasks


def replay(root, task, wave):
    row = original_replay(root, task, wave)
    base.require(row["output_tokens"] == task["min_tokens"], "short fixed-length response")
    return row


base.inputs = inputs
base.replay = replay
base.__doc__ = __doc__
audit = base.audit
main = base.main


if __name__ == "__main__":
    sys.exit(main())
