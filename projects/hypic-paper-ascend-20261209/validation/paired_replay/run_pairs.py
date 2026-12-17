"""Resume the next untouched arm of a frozen six-service campaign on yyp."""
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import audit_replay_pairs as check
from audit_hypic_34 import freeze, load_reader, require, sha


def now():
    return datetime.now(timezone.utc)


def save(path, data):
    blob = json.dumps(data, indent=2, allow_nan=False)+"\n"
    if path.exists():
        require(path.read_text() == blob, f"existing evidence differs: {path}")
        return
    with path.open("x") as f:
        f.write(blob)


def main():
    campaign = Path(__file__).resolve().parent
    root = campaign.parent
    prefix, inputs, tools = sys.argv[1:]
    require(re.fullmatch("hypic-[a-zA-Z0-9-]+", prefix), "stage prefix")
    lock = (campaign/"coordinator.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    design = campaign/"design.json"
    cfg = json.loads(design.read_bytes())
    check.qualify(cfg)
    expiry = datetime.fromisoformat(cfg["safety_deadline_utc"].replace("Z", "+00:00"))
    prompts, reader = freeze(Path(inputs)), load_reader(Path(tools))
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = "0,1,2,3"

    def event(action, **fields):
        line = json.dumps(dict(at=now().isoformat(), pid=os.getpid(), action=action, **fields))
        with (campaign/"events.jsonl").open("a") as out:
            print(line, file=out)
        print(line, flush=True)

    def verify():
        require(sha((campaign/"run_arm.py").read_bytes()) == cfg["launcher_sha256"], "launcher drift")
        require(sha((campaign/"site"/"gdn_layer_replay.py").read_bytes()) == cfg["plugin_sha256"],
                "plugin drift")
        require(json.loads(design.read_bytes()) == cfg, "plan changed")
        lease = json.loads((root/"window.json").read_bytes())
        require(lease["boot_id"] == Path("/proc/sys/kernel/random/boot_id").read_text().strip()
                and lease["exclusive"] and lease["physical_npu"] == [2,3,4,5]
                and lease["logical_npu"] == [0,1,2,3], "target changed")
        require(time.clock_gettime(time.CLOCK_BOOTTIME)+3600 < lease["boottime_stop_seconds"]
                and (expiry-now()).total_seconds() > 3600, "window closing")

    arms = {}
    previous = None
    event("coordinator_start", design=sha(design.read_bytes()))
    for label in cfg["order"]:
        verify()
        name = f"{prefix}-{label}"
        found = list(root.glob(name+".*"))
        if not found:
            event("starting", arm=label)
            command = ["bash", str(root/"main-device-stage.sh"), name, "timeout", "-k", "90s",
                       "3000s", "python3", "-B", str(campaign/"run_arm.py"), label]
            # Do not leak validation imports or include the observer in either service.
            env = dict(os.environ)
            env.pop("PYTHONPATH", None)
            subprocess.run(command, cwd=root, env=env, check=True)
            found = list(root.glob(name+".*"))
        require(len(found)==1, "ambiguous previous run")
        stage = found[0]
        if not (stage/"SHA256SUMS").is_file():
            event("await_owner", arm=label, root=str(stage))
            for _ in range(650):
                if (stage/"SHA256SUMS").is_file():
                    break
                time.sleep(5)
        require((stage/"exit_code").read_text().strip()=="0", "previous arm failed")
        subprocess.run(["sha256sum","--quiet","-c","SHA256SUMS"], cwd=stage, check=True)
        arms[label] = str(stage)
        manifest = dict(cfg, arms=arms)
        result = check.audit_one(stage, label, manifest, prompts, reader)
        folder = stage/("native" if label[0]=="A" else "candidate")
        receipt = json.loads((folder/"PLUGINS.json").read_bytes())
        require((("gdn_layer_replay" in receipt["plugins"].split(",")) == (label[0]=="B"))
                and receipt["arm"]==label and not receipt["profiler"] and not receipt["sampler_trace"],
                "plugin selection")
        require(json.loads((folder/"ENTRY_PLAN.json").read_bytes())["design_sha256"]==sha(design.read_bytes()),
                "stage plan drift")
        if previous:
            require(previous["end_ns"] <= result["start_ns"] and
                    all(previous[k]==result[k] for k in ("runtime_sha256","argv_sha256")), "non-comparable")
        save(campaign/(label+".json"), result)
        previous = result
        event("verified", arm=label, metrics=result["metrics"], ticks=result["pure_bs32_ticks"])
    save(campaign/"manifest.json", manifest)
    final = check.audit(campaign/"manifest.json", Path(inputs), Path(tools))
    save(campaign/"result.json", final)
    event("complete", result=sha((campaign/"result.json").read_bytes()), median=final["median"])


if __name__ == "__main__":
    main()
