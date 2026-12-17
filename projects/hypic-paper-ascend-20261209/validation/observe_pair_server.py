"""Sample only the campaign's own running API server, without instrumenting workers."""
import hashlib
import json
from pathlib import Path
import re
import sys
import time

from audit_hypic_34 import require

ALLOW = set(b"""PYTHONPATH ASCEND_RT_VISIBLE_DEVICES ASCEND_VISIBLE_DEVICES VLLM_PLUGINS PYTHONHOME LD_LIBRARY_PATH
HCCL_DETERMINISTIC ASCEND_LAUNCH_BLOCKING VLLM_BATCH_INVARIANT VLLM_USE_V1 VLLM_WORKER_MULTIPROC_METHOD
OMP_NUM_THREADS HCCL_OP_EXPANSION_MODE PYTORCH_NPU_ALLOC_CONF TASK_QUEUE_ENABLE GDN_REPLAY GDN_REPLAY_RECEIPTS
TRACE_DIR HYPIC_ENABLE GDN_PROBE""".split())


def sample(work, stage):
    folder = stage.parent
    plan = json.loads((folder/"ENTRY_PLAN.json").read_bytes())
    label = plan["arm"]
    require(label in json.loads((work/"design.json").read_bytes())["order"], "foreign arm")
    receipt = work/("observed-"+label+".json")
    if receipt.exists() or (folder.parent/"exit_code").exists():
        return
    log = folder/"server.stdout"
    if not log.exists() or log.stat().st_size < 200:
        return
    meta = json.loads(stage.read_bytes())
    pid = meta["pid"]
    proc = Path("/proc")/str(pid)
    require(int((proc/"stat").read_text().split(") ",1)[1].split()[19]) == meta["members"][0]["start_ticks"],
            "process start changed")
    environment = {k.decode():v.decode() for entry in (proc/"environ").read_bytes().split(b"\0")
                   for k, _, v in [entry.partition(b"=")] if k in ALLOW}
    paths = environment.pop("PYTHONPATH").split(":")
    cfg = json.loads((folder/"PLUGINS.json").read_bytes())
    require(environment["VLLM_PLUGINS"] == cfg["plugins"] and
            not {"TRACE_DIR","GDN_PROBE","HYPIC_ENABLE"}.intersection(environment), "unexpected plugin")
    if label.startswith("B"):
        require(paths[-1] == str(work/"site") and environment.pop("GDN_REPLAY") == "1"
                and environment.pop("GDN_REPLAY_RECEIPTS") == str(folder/"workers"), "replay config")
        paths.pop()
        environment["VLLM_PLUGINS"] = environment["VLLM_PLUGINS"].removesuffix(",gdn_layer_replay")
    else:
        require(str(work/"site") not in paths and "GDN_REPLAY" not in environment, "native config")
    environment["PYTHONPATH"] = ":".join(paths)
    signature = hashlib.sha256(json.dumps(environment, sort_keys=True).encode()).hexdigest()
    data = dict(arm=label, pid=pid, exe=str((proc/"exe").resolve()), base_keys=sorted(environment),
                normalized_env_sha256=signature, framework_paths=paths[:2], plugins=cfg["plugins"])
    with receipt.open("x") as out:
        json.dump(data, out, sort_keys=True)


if __name__ == "__main__":
    work = Path(sys.argv[1]).resolve(strict=True)
    prefix = sys.argv[2]
    require(re.fullmatch("hypic-[a-zA-Z0-9-]+", prefix), "prefix")
    for _ in range(225):
        if (work/"result.json").exists():
            break
        for path in work.parent.glob(prefix+"-*/*/PROCESS.json"):
            sample(work, path)
        time.sleep(20)
