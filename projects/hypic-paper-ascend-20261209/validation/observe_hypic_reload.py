"""Audit only the owned API process. Never persist credentials or arbitrary environment."""
import json
from pathlib import Path
import sys
import time

from reload_hypic_v2p2 import STOCK, DOC, canonical, require, save, sha


def read(path):
    return json.loads(path.read_bytes())


def check(stage, arm, site):
    proc = read(stage/"pid.json")
    root = Path("/proc")/str(proc["pid"])
    require((root/"stat").read_text().split(") ",1)[1].split()[19] == proc["start_ticks"], "PID changed")
    keep = {"PYTHONPATH", "PYTHONHOME", "LD_LIBRARY_PATH", "HCCL_DETERMINISTIC",
            "ASCEND_RT_VISIBLE_DEVICES", "OMP_NUM_THREADS", "TASK_QUEUE_ENABLE", "PYTORCH_NPU_ALLOC_CONF"}
    env = {k.decode(): v.decode() for field in (root/"environ").read_bytes().split(b"\0")
           for k, _, v in [field.partition(b"=")] if k.decode() in keep or
           k.startswith((b"VLLM_", b"HYPIC_", b"GDN_REPLAY", b"BOLE", b"DELTA"))}
    require(env["ASCEND_RT_VISIBLE_DEVICES"] == "0,1,2,3", "mapping")
    require(env["VLLM_PLUGINS"] == STOCK+(",hypic_ascend" if arm == "B" else ""), "plugin list")
    enabled = {k for k in env if k.startswith(("HYPIC_", "GDN_REPLAY", "BOLE", "DELTA"))}
    expected = {} if arm == "A" else dict(HYPIC_MODE="v2p2", HYPIC_ENABLE="1", HYPIC_VERIFY="0",
                                           HYPIC_PHYSICAL_NPUS="2,3,4,5", HYPIC_PUBLIC_SHA256=DOC,
                                           HYPIC_RECEIPTS=str(stage/"workers"))
    require(enabled == set(expected) and all(env.pop(k)==v for k,v in expected.items()), "extra plugin")
    paths = env["PYTHONPATH"].split(":")
    if arm == "B":
        require(paths[-1] == str(site), "site")
        paths.pop()
    require(str(site) not in paths, "base path")
    env.update(PYTHONPATH=":".join(paths), VLLM_PLUGINS=STOCK)
    evidence = dict(arm=arm, pid=proc["pid"], start_ticks=proc["start_ticks"], keys=sorted(env),
                    normalized_sha256=sha(canonical(env)), runtime=str((root/"exe").resolve()),
                    addon=sorted(enabled), paths=paths[:2])
    return evidence


if __name__ == "__main__":
    root, site = Path(sys.argv[1]), Path(sys.argv[2])
    archive = Path(__file__).resolve().parent
    for _ in range(750):
        if (archive/"B-live.json").exists():
            break
        for arm in "AB":
            file = archive/(arm+"-live.json")
            if file.exists():
                continue
            for folder in root.glob("hypic-reload62-"+arm+".*"):
                if not (folder/"pid.json").is_file() or (folder/"exit_code").exists():
                    continue
                if (folder/"server.stdout").stat().st_size < 200:
                    continue
                value = check(folder, arm, site)
                save(file, value)
                print(arm, value["normalized_sha256"], flush=True)
        time.sleep(5)
    a, b = [read(archive/(arm+"-live.json")) for arm in "AB"]
    require(a["normalized_sha256"] == b["normalized_sha256"] and a["runtime"] == b["runtime"], "environment")
