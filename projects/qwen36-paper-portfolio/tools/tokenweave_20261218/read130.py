"""Read the sealed Q32 BS32 S130 run against the original native HTTP control.

python3 -B read130.py "$D" "$r/tw130-v1.<nonce>" "$owner_evidence_sha256"
Exit 0 means the readback completed. HTTP disagreement remains a rejection.
No raw response, prompt, token ID, private digest, or server line is exported.
"""
import json
from pathlib import Path
import re
import sys
from types import ModuleType

import anchor59 as old
from anchor59 import check, first, pinned
import ragged130


HISTORY = {k: v for k, v in old.RUNS.items() if k != "C27"}
HISTORY["A2"] = ("tw19-a32-r2.1ZS7mGtE/native",
                 "439f136cf626150fb5f6d6a50b4babba606aa6e1670319b74ae0508b3193c772")
KEYS = tuple(["warmup-%02d" % i for i in range(2)] + ["request-%02d" % i for i in range(32)])
MEASURED = KEYS[2:]
LAUNCHER = "72a7e1d54dc00076aa1e3f2f1a02c0ee5e19c804942367c532de3c10165ccfca"


def seal(d, owner, pin):
    check(d.is_absolute() and d.resolve(strict=True) == d and owner.parent == d.parent
          and re.fullmatch(r"tw130-v1\.[a-zA-Z0-9]{8}", owner.name)
          and owner.resolve(strict=True) == owner and re.fullmatch("[0-9a-f]{64}", pin),
          "unexpected MAIN owner or evidence pin")


def protocol(fc, a, b, parent):
    base = fc.read(a/"ENTRY_PLAN.json")
    length, argv, pins, env = fc.identity(a, base, False)
    plan = fc.read(b/"ENTRY_PLAN.json")
    ref = fc.read(parent/"ENTRY_PLAN.json")
    args = list(plan["argv"])
    i = args.index("--port")+1
    check(args[i] == str(plan["port"]), "port")
    args[i] = "PORT"
    check(length == 32768 and args == argv and pins == plan["pins"] and env == plan["base_env_sha"]
          and plan["arm"] == "B" and plan["baseline"] == a.parent.name
          and plan["launcher_sha"] == ref["launcher_sha"] == LAUNCHER
          and plan["simultaneous"] is True and not plan.get("ordered_sha")
          and plan["formal_comparison"] is False and not plan.get("profiling")
          and plan["spec"] == ref["spec"] and "ordered_ms" not in plan["spec"], "original barrier")
    plug, = plan["spec"]["plugins"]
    extra = plan["plugin_env"]
    check(plug["key"] == "q38_weave" and plug["module"] == "tw_live"
          and plug["env"]["Q38_WEAVE_MODE"] == extra["Q38_WEAVE_MODE"] == "verify"
          and extra["VLLM_PLUGINS"] == fc.BASE+",q38_weave"
          and extra["PYTHONPATH"] == str(b/"site") and extra["Q38_WEAVE_DIR"] == str(b/"q38_weave")
          and set(extra) == set(ref["plugin_env"]), "single B plugin")
    hashes = plan["plugin_hashes"]
    check(set(hashes) == set(ref["plugin_hashes"]) == set(plug["files"])
          and [k for k in hashes if hashes[k] != ref["plugin_hashes"][k]] == ["tw_live.py"],
          "plugin difference")
    for k, digest in hashes.items():
        check(Path(k).name == k, "plugin path")
        pinned(b/"site"/k, digest)
    source = pinned(parent/"site/tw_live.py", ref["plugin_hashes"]["tw_live.py"])
    live = (b/"site/tw_live.py").read_bytes()
    receipt, = [v for v in (False, True) if live == ragged130.render(source, receipt=v)]
    for root in (a, b):
        check(fc.read(root/"cleanup.json") == dict(pid=fc.read(root/"pid.json")["pid"], server_exit=0),
              "server not closed")
        client = root/"client"
        info = fc.read(client/"CLIENT_RESULT.json")
        raw = [fc.read(client/k/"receipt.json") for k in KEYS]
        check(info["concurrency"] == 32 and len({r["response_id"] for r in raw}) == 34
              and raw[0]["done_ns"] <= raw[1]["submit_ns"]
              and raw[1]["done_ns"] <= info["release_ns"] <= min(r["submit_ns"] for r in raw[2:])
              and max(r["submit_ns"] for r in raw[2:]) < min(r["done_ns"] for r in raw[2:]),
              "not 32 simultaneous requests")
        check([((r["usage"][0].get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
               for r in raw] == [0]+[16128]*33, "APC")
    return receipt


def timeline(frames):
    """Return only the measured geometry. Never infer the worker identity of a row."""
    bursts = [i for i, f in enumerate(frames) if f[2] and
              (not i or (not frames[i-1][2] and frames[i-1][3]))]
    if (len(bursts) < 3 or bursts[0] != 0
            or any(t[0] != s[0]+1 for s, t in zip(frames, frames[1:]))
            or not all(0 < p+d <= 32 and 0 < c+g <= 8064 and bool(p) == bool(c)
                       and bool(d) == bool(g) for _, p, c, d, g in frames)):
        return None
    i, j = bursts[1:3]
    counts = [sum(t[2] for t in part) for part in (frames[:i], frames[i:j], frames[j:])]
    if counts != [32768, 16640, 532480] or frames[-1][1] or not frames[-1][3]:
        return None
    return [t[1:] for t in frames[j:]]


def geometry(fc, root):
    files = [root/("server."+k) for k in ("stdout", "stderr")]
    if not all(path.is_file() for path in files):
        return None
    log = "\n".join(p.read_text(errors="replace") for p in files)
    return timeline([tuple(map(int, row)) for row in fc.FRAME.findall(log)])


def engine(left, right):
    if left is None or right is None:
        return dict(status="insufficient_contiguous_geometry")
    j = next((i for i, (x, y) in enumerate(zip(left, right)) if x != y), None)
    return dict(logged_steps=[len(left), len(right)],
                mixed_steps=[sum(int(p > 0 and d > 0) for p, c, d, g in side) for side in (left, right)],
                status="different_logged_geometry" if j is not None else "no_difference_in_common_prefix",
                first_step=None if j is None else j+1,
                fields=["context_requests", "context_tokens", "generation_requests", "generation_tokens"],
                first_pair=None if j is None else [left[j], right[j]])


def pair(reference, b):
    cuts = {k: first(reference[k], b[k]) for k in MEASURED}
    changed = {k: pos for k, pos in cuts.items() if pos is not None}
    positions = list(changed.values())
    return dict(warm_exact=sum(reference[k] == b[k] for k in KEYS[:2]),
                measured_exact=32-len(changed), first_differences=changed,
                first_1=positions.count(1), early_1_256=sum(j <= 256 for j in positions),
                late_257_512=sum(j > 256 for j in positions),
                tail_495_512=sum(j >= 495 for j in positions), first_506=positions.count(506),
                unequal_at_506=sum(reference[k][505] != b[k][505] for k in MEASURED),
                request20_first=cuts[old.KEY], request20_unequal_at_506=reference[old.KEY][505] != b[old.KEY][505])


def compare(ids):
    check(all(set(rows) == set(KEYS) and all(len(r) == 512 for r in rows.values())
              for rows in ids.values()), "membership")
    b = ids["B"]
    pairs = {k: pair(rows, b) for k, rows in ids.items() if k != "B"}
    cuts = pairs["A"]["first_differences"]
    history = {s: pair(ids["A"], ids[s])["measured_exact"] for s in ("V26", "M26", "V58")}
    check(history == {"V26": 23, "M26": 22, "V58": 19}, "historical HTTP changed")
    def seen(group):
        same = [k for k, j in cuts.items() if any(ids[s][k][:j] == b[k][:j] for s in group)]
        return dict(denominator=len(cuts), same_prefix_and_first_alternative=len(same),
                    identical_512=sum(any(ids[s][k] == b[k] for s in group) for k in cuts),
                    unseen_first_positions={k: j for k, j in cuts.items() if k not in same})
    hit = len(cuts) == 0 and pairs["A"]["warm_exact"] == 2
    return dict(vs_B=pairs, original_A_measured_exact=history, original_http_failures_retained=True,
                http_exit_expected=0 if hit else 2, position_base=1,
                alternatives_among_A_disagreements={s: seen([s]) for s in pairs if s != "A"},
                native_support_diagnostic_only=dict(
                    free=seen(["A2", "A27"]), ordered=seen(["native28_A", "native28_C"]),
                    any=seen(["A2", "A27", "native28_A", "native28_C"])),
                native_roles={"A2": "native_free", "A27": "native_free_observed",
                              "native28_A": "native_A_order", "native28_C": "native_C_order"},
                performance_credit=False, formal=False, numerical_gate_passed=False,
                hidden_or_worker_state_observed=False, causal_attribution=False)


def run(d, owner, pin):
    seal(d, owner, pin)
    path = d/"tw19wd/free_compare.py"
    fc = ModuleType("free_compare")
    exec(compile(pinned(path, old.READER), "<free_compare>", "exec"), vars(fc))
    sources = dict(HISTORY, B=(owner.name+"/candidate", pin))
    roots = {s: d.parent/name for s, (name, _) in sources.items()}
    ids = {s: old.streams(fc, roots[s], digest) for s, (_, digest) in sources.items()}
    receipt = protocol(fc, roots["A"], roots["B"], roots["V58"])
    result = compare(ids)
    geo = {s: geometry(fc, roots[s]) for s in ("A", "B", "A2", "V26", "M26", "V58")}
    result.update(receipt_instrumentation_compiled=receipt,
                  schedule_geometry_vs_B={s: engine(seq, geo["B"]) for s, seq in geo.items() if s != "B"},
                  native_repeat_geometry=engine(geo["A"], geo["A2"]))
    return result


if __name__ == "__main__":
    try:
        _, d, owner, pin = sys.argv
        print(json.dumps(run(Path(d), Path(owner), pin), allow_nan=False, sort_keys=True))
    except Exception as exc:
        f = exc.__traceback__
        while f.tb_next:
            f = f.tb_next
        print(json.dumps(dict(status="incomplete_evidence", error=type(exc).__name__, line=f.tb_lineno)))
        raise SystemExit(3)
