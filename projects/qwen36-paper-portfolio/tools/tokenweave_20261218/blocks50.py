"""S50. Ordered Q64 diagnostic, native block-count option, sealed B only.

All S41 gates remain mandatory. No service changes, sampling guidance,
free-schedule claim or timing. Launch via MAIN with the S41 R arguments.
"""
from fractions import Fraction
import json
from math import lcm
from pathlib import Path
import re
from types import SimpleNamespace as NS

import observe41 as s41
from observe41 import check, digest, private

B = "tw41-c3b.DLbb60jg"
LIMIT = 66048
TARGET = 709817
BLOCKS = 892
OPTION = "--num-gpu-blocks-override"


def resolve(usage, tokens):
    """0.30.0 device-only group pool. Usage excludes the one null block.

    Conservative per-rank bound: even four of 16 layers, one 128-token
    BF16 K and V page with a single 256-wide head, already need 512 KiB.
    A 32 GiB rank cannot have more than 65536 such blocks. Each request
    at max length consumes an integer count from the shared device pool.
    """
    check(type(tokens) is int and tokens > LIMIT and len(usage) > 20, "pool samples")
    step = 1
    counts = set()
    for x in usage:
        check(type(x) in (float, int) and 0 <= x <= 1, "bad usage")
        if x == 0 or x == 1:
            continue
        f = Fraction(x).limit_denominator(65535)
        check(abs(float(f)-x) <= 1e-12, "usage grid")
        counts.add(f)
        step = lcm(step, f.denominator)
        check(step <= 65535, "usage denominators")
    check(len(counts) >= 16, "insufficient variation")
    hits = []
    for blocks in range(step+1, 65537, step):
        per = blocks * LIMIT // tokens
        if per and int(blocks / per * LIMIT) == tokens:
            hits.append((blocks, per))
    check(len(hits) == 1, "non-unique capacity")
    blocks, per = hits[0]
    return dict(blocks=blocks, per_request=per, tokens=tokens, samples=len(usage),
                occupied_levels=len(counts), denominator=step)


def evidence(root, override):
    check(not root.is_symlink() and root.name == ("Aobs" if override else "Bobs"), "role")
    paths = [root/k for k in ("server.stdout", "server.stderr", "capacity.jsonl", "ENTRY_PLAN.json")]
    check(all(p.is_file() and not p.is_symlink() for p in paths), "capacity inputs")
    text = "\n".join(p.read_text(errors="replace") for p in paths[:2])
    sizes = {int(x.replace(",", "")) for x in re.findall(
        r"NPU KV cache size:\s+([0-9]+(?:,[0-9]{3})*) tokens, Maximum concurrency for 66,048 tokens", text)}
    check(len(sizes) == 1 and "native-capacity-control" not in text, "unexpected profile")
    samples = [json.loads(row)["values"]["kv_cache_usage_perc"]
               for row in paths[2].read_bytes().splitlines()]
    result = resolve(samples, sizes.pop())
    argv = json.loads(paths[3].read_bytes())["argv"]
    before = argv[:-2] if override else argv
    check(not any(x.split("=")[0].replace("_","-") == OPTION for x in before), "duplicate override")
    logged = [(int(x),int(y)) for x,y in re.findall(
        r"Overriding num_gpu_blocks=(\d+) with num_gpu_blocks_override=(\d+)", text)]
    if override:
        check(argv[-2:] == [OPTION, str(BLOCKS)] and logged and
              all(n >= BLOCKS and m == BLOCKS for n,m in logged), "unconfirmed block setting")
    else:
        check(not logged, "unexpected B override")
    return dict(result, log_overrides=[list(x) for x in logged],
                pins={p.name:digest(p) for p in paths})


def load(work):
    api, cache = s41.load(work)
    original = api.view

    def view(ctx, owner, candidate, receipts):
        check(owner.name == B, "wrong B owner")
        b = evidence(owner/"Bobs", False)
        check((b["blocks"],b["per_request"],b["tokens"]) == (BLOCKS,83,TARGET), "sealed B pool")
        ordered, previous, reader = original(ctx, owner, candidate, receipts)
        ordered.binding["blocks50"] = b

        def launch(current, root, role, port):
            check(current is ordered and role == "Aobs" and ordered.length == 65536,
                  "ordered Q64 only")
            plan, tree = previous(current, root, role, port)
            argv = plan["argv"]
            check(not any(x.split("=")[0].replace("_","-") == OPTION for x in argv),
                  "preexisting override")
            return dict(plan, argv=[*argv, OPTION, str(BLOCKS)],
                        original_launcher_sha=plan["launcher_sha"], launcher_sha=digest(__file__)), tree
        return ordered, launch, private(reader, expected=launch)

    return NS(**dict(vars(api), view=view)), cache


def execute(args):
    check(args.case == "R" and args.candidate is not None and args.candidate.name == B,
          "S50 requires the sealed B arm")
    report = private(s41.execute, load=load, __file__=__file__)(args)
    if report is None:
        return
    report.update(native_pool_changed=True, native_free_scheduling=False,
                  native_blocks_override=BLOCKS, causal_attribution=False)
    if args.action == "audit":
        b = report["binding"]["blocks50"]
        a = evidence(args.owner/"Aobs", True)
        equal = all(a[k] == b[k] for k in ("blocks","per_request","tokens"))
        report.update(native_pool=a, candidate_pool=b, capacity_match=equal)
        report["gates"]["capacity_exact"] = equal
        report["replay_exact"] = all(report["gates"].values())
    return report


cli = private(s41.cli, execute=execute, __doc__=__doc__)

if __name__ == "__main__":
    cli()
