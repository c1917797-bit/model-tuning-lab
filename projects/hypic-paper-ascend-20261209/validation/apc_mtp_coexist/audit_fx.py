"""Verify the FX receipt accompanies exactly the frames independently audited by audit.py."""
from hashlib import sha256
import json
from pathlib import Path
import sys


def require(value):
    if not value:
        raise ValueError("unbound or incomplete compiled-layer evidence")


def audit(path):
    plan = json.loads((path/"ENTRY_PLAN.json").read_bytes())
    for name in ("q38_compiled.py", "q38_apc_mtp.py"):
        require(sha256((path/"site"/name).read_bytes()).hexdigest() == plan["plugin_hashes"][name])
    def rows(name):
        return [json.loads(row) for row in (path/"q38_apc_mtp"/name).read_bytes().splitlines()]
    workers, sizes = set(), []
    for rank in range(4):
        meta = rows(f"rank-{rank}.jsonl")
        init = meta.pop(0)
        fx = rows(f"fx-rank-{rank}.jsonl")
        workers.add(init["pid"])
        require(len(meta) == len(fx) > 1)
        for actual, frame in zip(fx, meta):
            require(actual["complete"] is True and actual["rank"] == frame["rank"] == rank
                    and actual["pid"] == frame["pid"] == init["pid"]
                    and actual["source"] == plan["plugin_hashes"]["q38_compiled.py"]
                    and actual["base"] == plan["plugin_hashes"]["q38_apc_mtp.py"]
                    and actual["phase"] == frame["event"] and actual["width"] == frame["width"]
                    and actual["checks"] == frame["checks"]
                    and actual["starts"] == [x["packed"] for x in frame["spans"]])
            bindings = {r["bound"]: r["weight"] for r in actual["calls"] if r["bound"]}
            require(bindings == {"input_layernorm":[5120], "in_proj_qkvz":[4096,5120], "in_proj_ba":[24,5120]})
        sizes.append(len(meta))
    require(len(workers)==4 and len(set(sizes)) == 1)
    return dict(bound_fx_frames_per_rank=sizes[0], ranks=4, implementation=plan["plugin_hashes"]["q38_compiled.py"])


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), sort_keys=True))
