"""S72. Read-only Q32 cache-pool evidence for a native capacity diagnostic.

The common per-request block count is an explicit assumption, conditional on
matching model/cache grouping, TP and context length. The 65,536 ceiling and
one reserved block are inherited from blocks50. Capacity does not prove equal
slot assignments, equal device reads, equal scheduling or a lossless result.
The caller binds owner, source, full command, runtime and signed evidence.
"""
from fractions import Fraction
import json
from math import lcm
from pathlib import Path
import re


LIMIT = 33280
MAX_BLOCKS = 65536
OPTION = "--num-gpu-blocks-override"
METRIC = "vllm:kv_cache_usage_perc{"
CONFIG = (
    "Setting kv cache block size to 128 for CUSTOM backend.",
    "Setting attention block size to 896 tokens to ensure that attention page size is >= mamba page size.",
    "Padding mamba page size by 13.71% to ensure that mamba page size and attention page size are exactly equal.",
)
POOL = re.compile(r"NPU KV cache size:\s+([\d,]+) tokens, Maximum concurrency for "
                  r"33,280 tokens per request: (\d+\.\d+)x\b")
OVERRIDE = re.compile(r"Overriding num_gpu_blocks=(\d+) with num_gpu_blocks_override=(\d+)\b")


def need(ok, what):
    if not ok:
        raise ValueError("pool72 " + what)


def _grid(rows):
    levels = set()
    step = 1
    for value in rows:
        need(0 <= value <= 1, "usage bounds")
        if value in (0, 1):
            continue
        x = Fraction(value).limit_denominator(MAX_BLOCKS-1)
        need(0 < x < 1 and abs(float(x)-value) <= 1e-12, "usage grid")
        levels.add(x)
        step = lcm(step, x.denominator)
        need(step < MAX_BLOCKS, "inconsistent denominators")
    need(len(rows) > 20 and len(levels) >= 16, "insufficient variation")
    return step, len(levels)


def _solutions(step, tokens):
    need(type(step) is int and 0 < step < MAX_BLOCKS and
         type(tokens) is int and tokens > LIMIT, "pool bounds")
    result = []
    for blocks in range(step+1, MAX_BLOCKS+1, step):
        per = blocks * LIMIT // tokens
        if per and int(blocks / per * LIMIT) == tokens:
            result.append(dict(blocks=blocks, per_request=per))
    need(result, "no capacity solution")
    return result


def _metrics(path):
    usage = []
    for raw in path.read_bytes().splitlines():
        obj = json.loads(raw)
        need(type(obj) is dict and obj.get("http_status") == 200 and
             type(obj.get("body")) is str, "metrics status or body")
        vals = [line.split()[-1] for line in obj["body"].splitlines() if line.startswith(METRIC)]
        need(len(vals) == 1, "missing or ambiguous engine usage")
        usage.append(float(vals[0]))
    step, levels = _grid(usage)
    return dict(samples=len(usage), denominator=step, occupied_levels=levels)


def _groups(text):
    for setting in CONFIG:
        prefix = setting.split(" to ")[0].split(" by ")[0]
        need(text.count(setting) > 0 and text.count(setting) == text.count(prefix),
             "missing or conflicting cache setting")
    return dict(kv_page=128, attention_block=896, mamba_padding_percent="13.71")


def read(root):
    root = Path(root)
    need(root.name in ("Aobs", "Bobs") and root.is_dir() and not root.is_symlink()
         and not (root/"client").is_symlink(), "role")
    paths = [root/name for name in ("server.stdout", "server.stderr", "ENTRY_PLAN.json",
                                   "client/engine-metrics.jsonl")]
    need(all(p.is_file() and not p.is_symlink() for p in paths), "evidence files")
    text = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in paths[:2])
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    sizes = POOL.findall(text)
    need(sizes and len(sizes) == text.count("NPU KV cache size:") and
         len(set(sizes)) == 1 and "native-capacity-control" not in text, "Q32 capacity")
    tokens = int(sizes[0][0].replace(",", ""))
    need(abs(float(sizes[0][1])-tokens/LIMIT) <= 0.0051, "capacity concurrency")
    logs = [[int(x), int(y)] for x, y in OVERRIDE.findall(text)]
    need(len(logs) == text.count("Overriding num_gpu_blocks"), "override log")
    plan = json.loads(paths[2].read_bytes())
    need(type(plan) is dict and plan.get("arm", root.name) == root.name, "plan role")
    argv = plan.get("argv")
    need(type(argv) is list and argv and all(type(x) is str for x in argv), "argv")
    opts = [i for i, x in enumerate(argv) if x.split("=")[0].replace("_", "-") == OPTION]
    override = None
    if opts:
        need(opts == [len(argv)-2] and argv[-2] == OPTION and
             re.fullmatch(r"[1-9][0-9]*", argv[-1]), "non-canonical or duplicate override")
        override = int(argv[-1])
    series = _metrics(paths[3])
    return dict(role=root.name, tokens=tokens, length=LIMIT, groups=_groups(text),
                cli_override=override, log_overrides=logs,
                solutions=_solutions(series["denominator"], tokens), **series)


def pair(native, candidate):
    need(native["role"] == "Aobs" and candidate["role"] == "Bobs" and
         native["groups"] == candidate["groups"], "different pool groups or roles")
    for x in (native, candidate):
        need(x["length"] == LIMIT and x["cli_override"] is None and not x["log_overrides"]
             and x["solutions"] == _solutions(x["denominator"], x["tokens"]),
             "invalid unmodified reference")
    hits = [(a["blocks"], b["blocks"], a["per_request"])
            for a in native["solutions"] for b in candidate["solutions"]
            if a["per_request"] == b["per_request"]]
    need(len(hits) == 1, "common per-request count is not unique")
    a, b, per = hits[0]
    need(a >= b, "control would enlarge the native pool")
    return dict(blocks_A=a, blocks_B=b, per_request=per, A=native, B=candidate,
                assumed_common_per_request=True, max_blocks=MAX_BLOCKS, reserved_blocks=1)


def checked_control(control, pair_dict):
    need(pair_dict == pair(pair_dict["A"], pair_dict["B"]), "pair drift")
    b = pair_dict["B"]
    target, per = pair_dict["blocks_B"], pair_dict["per_request"]
    need(control["role"] == "Aobs" and control["length"] == LIMIT and
         control["groups"] == b["groups"] and control["cli_override"] == target,
         "control role, grouping or CLI")
    logs = control["log_overrides"]
    need(logs and all(MAX_BLOCKS >= n >= target and m == target for n, m in logs)
         and all(row == logs[0] for row in logs), "unconfirmed or conflicting override")
    need(control["tokens"] == b["tokens"] and control["solutions"] ==
         _solutions(control["denominator"], control["tokens"]) and
         dict(blocks=target, per_request=per) in control["solutions"], "control pool")
    return dict(capacity_match=True, blocks_R=target, per_request=per,
                tokens_R=control["tokens"], original_matches_A=logs[0][0]==pair_dict["blocks_A"],
                control=control, page_table_equality_proven=False, formal=False)
