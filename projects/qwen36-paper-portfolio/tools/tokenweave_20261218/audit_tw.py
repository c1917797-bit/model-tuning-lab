"""Audit native TP4 captures and separately replayed split decisions. No device imports."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import tw_capture as capture

check, sha = capture.check, capture.sha
STEPS = (17, 35)
ROLES = ("o_proj", "down_proj")


def read(path):
    return json.loads(path.read_bytes())


def identity(data):
    return sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def splits(n):
    check(n % 2 == 0, "odd native token count outside this protocol")
    return [n//2 + k for k in (0, 64, 128, 192, 256, 512) if k < n//2]


def iterations(text):
    pattern = (r"Iteration\((\d+)\): (\d+) context requests, (\d+) context tokens, "
               r"(\d+) generation requests, (\d+) generation tokens, iteration elapsed time:")
    rows = [tuple(map(int, row)) for row in re.findall(pattern, text)]
    check(rows and all(b[0] == a[0]+1 for a, b in zip(rows, rows[1:])), "server gap")
    return [r for r in rows if r[1] and r[3]]


def describe(meta, step, rank, server, source):
    _, p, context, d, generated = server
    pre = meta["pre"]
    n = context + generated
    check((meta["rank"], meta["logical"], meta["physical"]) == (rank, rank, rank+2)
          and meta["step"] == step and meta["source"] == source and meta["pid"] > 0
          and meta["env"]["HCCL_DETERMINISTIC"] == "true" and meta["graphs"]
          and not meta["errors"] and meta["observed"] == list(ROLES), "probe identity")
    check(0 < n <= 8064 and len(pre) == len(set(pre)) == p and len(meta["q"]) == p+d
          and all(0 <= j < p+d for j in pre) and all(t > 0 for t in meta["q"])
          and len(meta["starts"]) == p+d and sum(meta["q"]) == n
          and sum(meta["q"][j] for j in pre) == context, "server shape")
    calls = meta["calls"]
    check([c["role"] for c in calls] == list(ROLES)
          and all(c["group"] == meta["tp"] and re.fullmatch(r"tp:\d+", c["group"]) for c in calls)
          and 0 < calls[0]["index"] < calls[1]["index"] <= meta["reductions"]
          and calls[1]["index"] == calls[0]["index"]+1, "TP binding")
    check(meta["reductions"] in (128, 129) and 0 <= meta["layer"] < 64, "TP count")
    return (meta["layer"], meta["tp"], meta["reductions"], meta["q"], pre, meta["starts"],
            meta["env"], [c["index"] for c in calls])


def plan(root, hash_rank=None):
    """The CPU audit hashes every raw file. Each replay worker also hashes its own inputs."""
    root = Path(root)
    base = root / "q38_tokenweave"
    entry = read(root / "ENTRY_PLAN.json")
    source = sha(capture.__file__)
    cmd = entry["argv"]
    cfg = json.loads(cmd[cmd.index("--compilation-config")+1])
    check(entry["arm"] == "B" and entry["formal_comparison"] is False
          and entry["plugin_hashes"] == {"tw_capture.py": source}
          and sha(root/"site/tw_capture.py") == source
          and entry["spec"] == read(Path(__file__).with_name("tw_capture.json"))
          and Path(entry["plugin_env"]["Q38_TW_DIR"]).resolve() == base.resolve()
          and entry["pins"]["prompts"] == "d822f49d6d28fd33dc73e0217e925518044a928a898277006b63a4ea68b3ab99"
          and cfg["mode"] == 3 and cfg["cudagraph_mode"] == "FULL_DECODE_ONLY"
          and cfg["pass_config"]["enable_sp"] is False and "--enforce-eager" not in cmd
          and cmd[cmd.index("--tensor-parallel-size")+1] == "4"
          and "--enable-prefix-caching" in cmd and json.loads(cmd[cmd.index("--speculative-config")+1])
          == {"method": "qwen3_5_mtp", "num_speculative_tokens": 1}, "wrong mode or plugin")
    check(read(root.parent/"exit_code") == 0 and read(root/"cleanup.json")["server_exit"] == 0,
          "service still active or failed")
    logs = [root/f"server.{k}" for k in ("stdout", "stderr")]
    mixed = iterations("\n".join(f.read_text(errors="replace") for f in logs))
    check(len(mixed) >= max(STEPS), "insufficient mixed frames")
    result = dict(source=source, stage=sha(root/"ENTRY_PLAN.json"), server=[sha(f) for f in logs],
                  mixed_steps=len(mixed), diagnostic_only=True, frames=[])
    workers = {}
    for step in STEPS:
        ref, outputs, meta_hashes = None, [], []
        for rank in range(4):
            path = base / f"rank-{rank}"
            check(not path.is_symlink() and (path.stat().st_mode & 0o077) == 0, "private directory")
            manifest = path / f"{step}.json"
            meta = read(manifest)
            meta_hashes.append(sha(manifest))
            desc = describe(meta, step, rank, mixed[step-1], source)
            check(ref is None or ref == desc, "rank geometry differs")
            ref = desc
            check(workers.setdefault(rank, meta["pid"]) == meta["pid"], "worker replaced")
            n = sum(meta["q"])
            outputs.append([c["y"] for c in meta["calls"]])
            for c in meta["calls"]:
                for key in ("x", "y"):
                    file = path / f"{step}-{c['role']}-{key}.bin"
                    check(not file.is_symlink() and file.is_file() and (file.stat().st_mode & 0o777) == 0o600
                          and file.stat().st_size == n*5120*2, "RAW file geometry or permission")
                    if hash_rank is None or hash_rank == rank:
                        check(sha(file) == c[key], "RAW digest mismatch")
        check(len(set(workers.values())) == 4, "duplicated worker")
        result["frames"].append(dict(step=step, rows=n, layer=meta["layer"], cuts=splits(n),
                                     env=meta["env"], metadata=meta_hashes,
                                     native_agrees=all(o == outputs[0] for o in outputs)))
    result["plan_sha"] = identity(result)
    return result


def decide(reports, spec):
    check(len(reports) == 4, "missing rank")
    frames, all_stable = [], True
    for i, frame in enumerate(spec["frames"]):
        n = frame["rows"]
        valid = []
        stable = frame["native_agrees"]
        failures = {}
        for role in ROLES:
            rows = [r["frames"][i][role] for r in reports]
            for row in rows:
                check([x["cut"] for x in row] == [None, None]+splits(n), "replay omissions")
                for x in row:
                    check(type(x["bad"]) is int and 0 <= x["bad"] <= n*5120 and
                          ((x["bad"] == 0 and x["first"] is None) or
                           (x["bad"] > 0 and type(x["first"]) is int and
                            0 <= x["first"] < n*5120)), "invalid mismatch evidence")
            stable &= all(x["bad"] == 0 for row in rows for x in row[:2])
            failures[role] = [max(row[j]["bad"] for row in rows) for j in range(len(rows[0]))]
        if stable:
            valid = [cut for j, cut in enumerate(splits(n), 2)
                     if all(failures[role][j] == 0 for role in ROLES)]
        all_stable &= stable
        frames.append(dict(step=frame["step"], rows=n, baseline_exact=stable,
                           tested_splits=splits(n), viable_splits=valid,
                           max_bad_words_by_role_including_two_controls=failures))
    status = ("inconclusive_control" if not all_stable else
              "veto_for_at_least_one_shape" if any(not f["viable_splits"] for f in frames)
              else "eligible_for_separate_pipeline_test")
    return dict(status=status, frames=frames, diagnostic_only=True)


def audit(root, replay):
    spec = plan(root)
    check(read(replay.parent / "exit_code") == 0, "replay not closed")
    reports = []
    for rank in range(4):
        result = read(replay / f"rank-{rank}.json")
        check(result["rank"] == rank and result["physical"] == rank+2 and result["plan_sha"] == spec["plan_sha"]
              and result["source"] == sha(Path(__file__).with_name("tw_replay.py"))
              and result["audit"] == sha(__file__) and result["backend"] == "hccl"
              and len(result["frames"]) == len(spec["frames"]), "replay identity")
        for frame, expected in zip(result["frames"], spec["frames"]):
            check((frame["step"], frame["rows"]) == (expected["step"], expected["rows"]), "replay geometry")
        reports.append(result)
    return dict(plan_sha=spec["plan_sha"], reports=[identity(r) for r in reports], **decide(reports, spec))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate", type=Path)
    p.add_argument("--replay", type=Path)
    a = p.parse_args()
    print(json.dumps(audit(a.candidate, a.replay) if a.replay else plan(a.candidate), sort_keys=True))
