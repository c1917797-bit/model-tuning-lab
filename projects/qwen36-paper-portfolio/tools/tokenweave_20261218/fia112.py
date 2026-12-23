"""S112. Screen 13 Cube / 26 Vector on one unchanged S31 six-head FIA.

Each physical card replays its own captured TP shard. Reuse S75's verified
reader, native event dependencies, BF16 catalog, timer and resource restore.
Finish both arms of the first adverse candidate block, including warm-up.
Only the screening policy sees the frozen comparison, never the FIA call.
"""
import argparse
from hashlib import sha256
import inspect
import json
import os
from pathlib import Path
from types import FunctionType

import fia75 as s
from fia75 import require

PINS = dict(s.PINS, **{"fia75.py": "048bf0908fc77bfd94ae3ceeb7f796d77402ae9b5dcbf87297a5b90062b08e2a"})
LIMIT = [13, 26]
DEFAULT = [20, 40]
PLAN = dict(s.PLAN, limited=LIMIT, early_stop="first candidate drift or nonfinite, full block pair",
            policy="S112", stage1=s.WARM+s.REPS, measured_only=False)


def source():
    return sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def verify():
    require(s.source() == PINS["fia75.py"], "S75 pin")
    s.verify()


def proof(x, arm):
    require(type(arm) is int and arm in (0, 1) and len(x) == 4 and
            all(len(y) == 2 and all(len(z) == 2 and all(type(i) is int for i in z)
                                    for z in y) for y in x), "resource fields")
    original = [DEFAULT, DEFAULT]
    active = [DEFAULT, LIMIT if arm else DEFAULT]
    require(x == [original, active, active, original], "paired Cube and Vector limits or restore")


def incorrect(pair, scores):
    row, = [r for r in pair if r["arm"] == 1]
    return any(scores[i]["nonfinite"] or any(scores[i]["rows"]) for i in row["ids"])


def bind(fn, **changes):
    return FunctionType(fn.__code__, dict(fn.__globals__, **changes), fn.__name__,
                        fn.__defaults__, fn.__closure__)


def summarize(blocks, scores, reference):
    count = len(blocks)
    require(1 <= count <= s.N_BLOCKS, "block count")
    result = bind(s.summarize, N_BLOCKS=count, proof=proof)(blocks, scores, reference)
    bad = [i for i, pair in enumerate(blocks) if incorrect(pair, scores)]
    require(bad == [count-1] or (count == s.N_BLOCKS and not bad), "early stop")
    n, b = result["native"], result["limited"]
    first = next(row for row in blocks[0] if row["arm"] == 1)
    drift = [scores[i]["rows"] for i in first["ids"]]
    result.update(block_pairs=count, stopped_early=count < s.N_BLOCKS,
                  first_block_changed_calls=sum(any(x) for x in drift),
                  first_block_changed_words=sum(map(sum, drift)),
                  first_block_changed_rows=[j for j, col in enumerate(zip(*drift)) if any(col)],
                  candidate_screen_exact=not bad, native_drift=bool(n["different_from_capture"]),
                  device_ratio=b["median_device_us"]/n["median_device_us"],
                  model=False, performance_credit=False)
    return result


def audit(data):
    require(data["torch_npu"] == "2.10.0.post7", "runtime")
    return bind(s.audit, verify=verify, PINS=PINS, PLAN=PLAN, source=source,
                summarize=summarize)(data)


def specialize(fn, old, new, **env):
    # Source is pinned before specialization. Never modify the sealed module.
    text = inspect.getsource(fn)
    require(text.count(old) == 1, "S75 code anchor")
    ns = dict(fn.__globals__, **env)
    exec(compile(text.replace(old, new), "<S112/"+fn.__name__+">", "exec"), ns)
    return ns[fn.__name__]


def build():
    verify()
    block = specialize(s.block, "api.set_stream_limit(side,vector_num=VECTOR)",
                       "api.set_stream_limit(side,cube_num=LIMIT[0],vector_num=LIMIT[1])",
                       LIMIT=LIMIT, proof=proof)
    line = "blocks.append([block(t,op,kw,live,scores,main,side,a) for a in order(i)])"
    return specialize(s.run, line, line+"\n            if incorrect(blocks[-1], scores):\n                break",
                      block=block, incorrect=incorrect, verify=verify, source=source, PINS=PINS,
                      PLAN=PLAN, summarize=summarize, audit=audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("pin", "run", "audit"))
    parser.add_argument("rank", type=int, choices=range(4))
    parser.add_argument("path", nargs="?", type=Path)
    args = parser.parse_args()
    run = build()
    rank = args.rank
    if args.mode == "pin":
        require(args.path is None, "pin arguments")
        print(s.CAPTURE[rank])
        return 0
    path = args.path
    require(path is not None and path.resolve(strict=True) == path, "absolute argument")
    if args.mode == "audit":
        data = json.loads(path.read_bytes())
        require(data["rank"] == rank and path.name == "fia112.json", "receipt or rank")
        print(json.dumps(audit(data), sort_keys=True, allow_nan=False))
        return 0
    owner = Path(os.environ["QWEN_RUN_EVIDENCE"])
    require(owner.resolve(strict=True) == owner and owner.name.startswith("tw112-")
            and f".physical-{rank+2}." in owner.name and os.environ["ASCEND_RT_VISIBLE_DEVICES"] == str(rank)
            and path == owner.parent/s.OWNER/"Aobs"/f"private31-r{rank}", "MAIN binding")
    data = run(rank, path, s.CAPTURE[rank])
    with (owner/"fia112.json").open("x", encoding="utf-8") as f:
        print(json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")), file=f)
    print(json.dumps(data["summary"], sort_keys=True, allow_nan=False))
    return 0 if data["summary"]["exact"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
