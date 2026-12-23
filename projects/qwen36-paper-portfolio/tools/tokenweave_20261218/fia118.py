"""One unchanged six-head FIA per trial, with an alternate TND boundary.

S31 slot 11 has two real Q rows. Give them independent lengths and the
same page table. Preserve every query, right-aligned causal endpoint,
KV byte and row position. S75 times the score only, never table setup.
"""
from hashlib import sha256
import argparse
import json
import os
from pathlib import Path

import fia112 as p
from fia112 import s, require, bind, specialize

PINS = dict(p.PINS, **{"fia112.py": "50d4323a268875cad4812c87f2903ed02772ca627bdddfb24e62674b9faa91f0"})


def source():
    return sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def verify():
    require(p.source() == PINS["fia112.py"], "S112 source")
    p.verify()


def endpoints(src, ends, kv):
    require(len(src) == len(ends) == len(kv), "logical inventory")
    result = []
    for row, start, end, stop in zip(src, [0]+ends[:-1], ends, kv):
        width = end-start
        require(0 < width <= stop, "causal geometry")
        result.extend([row, pos] for pos in range(stop-width+1, stop+1))
    return result


def segment(arm):
    require(type(arm) is int and arm in (0, 1), "arm")
    ends = list(s.base.KW["actual_seq_lengths"])
    kv = list(s.base.KW["actual_seq_lengths_kv"])
    src = list(range(13))
    require(ends == list(range(2, 25, 2))+[25] and kv[-2:] == [33274, 33279], "S31 lengths")
    real = endpoints(src, ends, kv)
    if arm:
        src.insert(11, 11)
        ends.insert(11, 23)
        kv.insert(11, kv[11]-1)
    require(endpoints(src, ends, kv) == real and len(real) == 25, "visible prefix changed")
    return dict(page_source=src, actual_seq_lengths=ends, actual_seq_lengths_kv=kv,
                endpoints_sha256=sha256(json.dumps(real, separators=(",", ":")).encode()).hexdigest())


PLAN = dict(p.PLAN, policy="S118", limited=None, geometry="S31 25 queries in 13 or 14 segments",
            early_stop="both arms exact on first pair, then first candidate adverse pair",
            setup_timed=False, sections=[segment(0), segment(1)])


def prepare(t, body, arm):
    plan = segment(arm)
    require(all(body[k] == v for k, v in s.base.KW.items()), "native ABI")
    table = body["block_table"]
    require(tuple(table.shape) == (13, 266) and table.dtype == t.int32, "native table")
    packed = t.cat([table[:12], table[11:]], dim=0) if arm else table
    return dict(body, block_table=packed, actual_seq_lengths=list(plan["actual_seq_lengths"]),
                actual_seq_lengths_kv=list(plan["actual_seq_lengths_kv"]))


def proof(x, arm):
    require(type(arm) is int and arm in (0, 1), "arm")
    p.proof(x, 0)  # Neither arm sets any resource or determinism flag.


def block(t, op, body, live, values, main, side, arm):
    kw = prepare(t, body, arm)
    # Execute the untouched S75 default path for each argument set.
    # Its arm parameter selects a resource limit, independent of segmentation.
    row = s.block(t, op, kw, live, values, main, side, 0)
    plan = segment(arm)
    proof(row["proof"], arm)
    require(row["arm"] == 0 and
            all(kw[k] is body[k] for k in ("query", "key", "value", "atten_mask")) and
            all(kw[k] == plan[k] for k in ("actual_seq_lengths", "actual_seq_lengths_kv")) and
            t.equal(kw["block_table"].cpu(), body["block_table"].cpu()[plan["page_source"]]),
            "input mapping")
    return dict(row, arm=arm, resource_arm=row["arm"], segments=plan)


def stop(i, pair, scores):
    if i == 0:
        return any(scores[j]["nonfinite"] or any(scores[j]["rows"]) for x in pair for j in x["ids"])
    return p.incorrect(pair, scores)


def summarize(blocks, scores, reference):
    count = len(blocks)
    require(1 <= count <= s.N_BLOCKS, "block count")
    result = bind(s.summarize, N_BLOCKS=count, proof=proof)(blocks, scores, reference)
    for pair in blocks:
        for record in pair:
            require(record["resource_arm"] == 0 and record["segments"] == segment(record["arm"]),
                    "segment proof")
    failed = [i for i, pair in enumerate(blocks) if stop(i, pair, scores)]
    require(failed == [count-1] or (count == s.N_BLOCKS and not failed), "early stop")
    b = result["split"] = result.pop("limited")
    a = result["native"]
    first = {}
    for trial in blocks[0]:
        rows = [scores[i]["rows"] for i in trial["ids"]]
        first[("native", "split")[trial["arm"]]] = dict(
            changed_calls=sum(any(x) for x in rows), changed_words=sum(map(sum, rows)),
            changed_rows=[i for i, col in enumerate(zip(*rows)) if any(col)])
    result.update(block_pairs=count, stopped_early=count < s.N_BLOCKS,
                  first_block=first, first_block_exact=not stop(0, blocks[0], scores),
                  candidate_screen_exact=count == s.N_BLOCKS and not failed,
                  native_drift=bool(a["different_from_capture"] or a["nonfinite_calls"]),
                  device_ratio=b["median_device_us"]/a["median_device_us"],
                  model=False, performance_credit=False)
    return result


def audit(data):
    require(data["torch_npu"] == "2.10.0.post7", "runtime")
    return bind(s.audit, verify=verify, PINS=PINS, PLAN=PLAN, source=source,
                summarize=summarize)(data)


def build():
    verify()
    line = "blocks.append([block(t,op,kw,live,scores,main,side,a) for a in order(i)])"
    return specialize(s.run, line, line+"\n            if stop(i, blocks[-1], scores):\n                break",
                      block=block, stop=stop, verify=verify, source=source, PINS=PINS,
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
        require(data["rank"] == rank and path.name == "fia118.json", "receipt or rank")
        print(json.dumps(audit(data), sort_keys=True, allow_nan=False))
        return 0
    owner = Path(os.environ["QWEN_RUN_EVIDENCE"])
    require(owner.resolve(strict=True) == owner and owner.name.startswith("tw118-")
            and f".physical-{rank+2}." in owner.name and os.environ["ASCEND_RT_VISIBLE_DEVICES"] == str(rank)
            and path == owner.parent/s.OWNER/"Aobs"/f"private31-r{rank}", "MAIN binding")
    data = run(rank, path, s.CAPTURE[rank])
    with (owner/"fia118.json").open("x", encoding="utf-8") as f:
        print(json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")), file=f)
    print(json.dumps(data["summary"], sort_keys=True, allow_nan=False))
    return 0 if data["summary"]["exact"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
