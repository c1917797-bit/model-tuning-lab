"""Independently re-read Q32 canary receipts. No NPU or model is imported."""
import argparse
import json
from pathlib import Path
import re
import statistics
import sys

from run_arm import (BASE, HERE, KEYS, PINS, POLICY, TOOLS, ALIAS, check, command,
                     inputs, read, sha)


def load_transport():
    sys.path.insert(0, str(TOOLS))
    import timed_c32_client as wire
    import verify_c32 as verifier
    for mod in (wire, verifier):
        check(sha(Path(mod.__file__)) == PINS[mod.__name__], "wrong transport module")
    return wire, verifier


def observed(root, ceiling, trial):
    events = root / "pressure.jsonl"
    if not trial:
        check(not events.exists() and not (root/"site").exists(), "unexpected plugin in A")
        return {"admitted_clips": 0}
    site = root / "site"
    check(sha(site/"ppas_probe.py") == sha(HERE/"ppas_probe.py"), "installed probe drift")
    rows = [json.loads(row) for row in events.read_bytes().splitlines()]
    check(all(e["ceiling"] == ceiling and e["cap"] == POLICY[ceiling]
              and e["prefills"] >= 2 and e["decodes"] > 0
              and 0 <= e["used"] <= e["reserved"] <= e["cap"]
              and 0 <= e["admitted"] <= e["limited"] for e in rows), "invalid pressure decisions")
    hits = sum(e["admitted"] for e in rows)
    check(hits > 0, "no admitted clipped prefill")
    return {"pressure_steps": len(rows), "admitted_clips": hits,
            "context_tokens_under_pressure": sum(e["used"] for e in rows)}


def stage_times(root, wall, warm_apc=None):
    text = "\n".join((root / f"server.{k}").read_text(errors="replace") for k in ("stdout", "stderr"))
    markers = dict(graph_mode_logged="FULL_DECODE_ONLY" in text,
                   capture_reported=bool(re.search("graph captur|capturing.*graph", text, re.I)))
    pattern = (r"Iteration\((\d+)\): (\d+) context requests, (\d+) context tokens, "
               r"(\d+) generation requests, (\d+) generation tokens, iteration elapsed time: ([0-9.]+) ms")
    frames = [(int(i), int(t), int(b), int(q), float(cost)/1000)
              for i, n, t, b, q, cost in re.findall(pattern, text)]
    check(frames and all(b[0] == a[0]+1 for a, b in zip(frames, frames[1:])), "incomplete step log")
    # Two sequential full-output warmups precede a simultaneous 32-way burst.
    remaining = 32 * (32768-16128)
    i = len(frames)
    while i and remaining > 0:
        i -= 1
        remaining -= frames[i][1]
    check(not remaining and frames[i][2] == 0, "missing measured prefill boundary")
    if warm_apc is not None:
        check(i > 0 and frames[i-1][1] == 0 and frames[i-1][2] == 1
              and sum(x[1] for x in frames[:i]) == 2*32768-sum(v or 0 for v in warm_apc),
              "warmup context count or isolation")
    measured = frames[i:]
    check(sum(t for _, t, _, _, _ in measured) == 32 * (32768-16128), "context count or preemption")
    ticks = sum(t == 0 and b == 32 and q == 64 for _, t, b, q, _ in measured)
    check(ticks > 0, "no observed 32-way MTP1 step")
    active = sum(d for _, _, _, _, d in measured)
    check(0.90 < active / wall < 1.02, "unreconciled timing window")
    return dict(**markers, full_decode_steps=ticks, measured_steps=len(measured),
                context_steps=sum(t > 0 for _, t, _, _, _ in measured),
                context_s=sum(d for _, t, _, _, d in measured if t),
                pure_decode_s=sum(d for _, t, _, _, d in measured if not t),
                outside_steps_s=wall-active)


def examine(root, expected, require_closed=True):
    original, prompts = inputs()
    _, verifier = load_transport()
    arm = root / ("native" if expected == "A" else "candidate")
    if require_closed:
        check(read(root/"exit_code") == 0, "MAIN failed or unfinished")
    plan = read(arm/"ENTRY_PLAN.json")
    check(plan["arm"] == expected and not plan["formal_comparison"] and plan["pins"] == PINS
          and plan["launcher_sha"] == sha(HERE/"run_arm.py") and read(arm/"cleanup.json")["server_exit"] == 0,
          "plan or cleanup")
    trial = expected == "B"
    check(plan["plugins"] == (BASE + ",q38_ppas_probe" if trial else BASE)
          and plan["plugin_sha"] == (sha(HERE/"ppas_probe.py") if trial else None), "arm isolation")
    check(plan["argv"] == command(original, plan["port"], plan["ceiling"], "FULL_DECODE_ONLY"), "launch drift")
    pressure = observed(arm, plan["ceiling"], trial)
    client = arm / "client"
    result = read(client/"CLIENT_RESULT.json")
    check(len(result["warmups"]) == 2 and len(result["measured"]) == 32
          and result["concurrency"] == 32 and not result["error"], "incomplete client")
    rows = []
    for key, prompt, summary in zip(KEYS, prompts, result["warmups"] + result["measured"]):
        r = verifier.exact_request(client, key, prompt, ALIAS, summary)
        receipt = read(client/key/"receipt.json")
        check(sha(client/key/"response.sse") == receipt["sse_sha256"] and receipt["key"] == key
              and summary["ok"] and not receipt["error"] and receipt["http_status"] == 200
              and receipt["response_id"] == r["response_id"] and receipt["finish_reasons"] == ["length"]
              and len(receipt["output_token_ids"]) == 512 and len(receipt["usage"]) == 1, "raw receipt")
        usage = receipt["usage"][0]
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        check(usage["prompt_tokens"] == 32768 and usage["completion_tokens"] == 512, "usage")
        if key.startswith("request-"):
            check(cached == 16128, "measured APC changed")
        rows.append(dict(r, apc=cached, request_sha256=receipt["request_sha256"],
                         ids=receipt["output_token_ids"]))
    measured = rows[2:]
    check(rows[0]["done_ns"] <= rows[1]["submit_ns"]
          and rows[1]["done_ns"] <= min(r["submit_ns"] for r in measured)
          and verifier.peak_inflight(measured) == 32
          and len({r["response_id"] for r in rows}) == 34, "warmup, overlap or duplicate stream")
    begin = min(r["submit_ns"] for r in measured)
    release = result["release_ns"]
    check(rows[1]["done_ns"] <= release <= begin, "invalid barrier")
    wall = (max(r["done_ns"] for r in measured)-release)/1e9
    metrics = dict(wall_s=wall, output_tok_s=16384/wall,
                   release_to_submit_ms=(begin-release)/1e6,
                   first_submit_wall_s=wall-(begin-release)/1e9,
                   ttft_ms=statistics.fmean(r["ttft_ns"] for r in measured)/1e6,
                   tpot_ms=statistics.fmean(float(r["tpot_ns"]) for r in measured)/1e6,
                   e2e_ms=statistics.fmean(r["done_ns"]-r["submit_ns"] for r in measured)/1e6,
                   release_spread_ms=(max(r["submit_ns"] for r in measured)-begin)/1e6)
    return dict(arm=expected, diagnostic_only=True, warm_apc=[r["apc"] for r in rows[:2]],
                measured_apc=16128, **pressure, **metrics,
                **stage_times(arm, wall, [r["apc"] for r in rows[:2]])), plan, rows


def compare(left, right):
    a, pa, ra = left
    b, pb, rb = right
    check(pa["base_env_sha"] == pb["base_env_sha"] and pa["ceiling"] == pb["ceiling"]
          and pa["pins"] == pb["pins"] and a["warm_apc"] == b["warm_apc"], "incompatible A/B")
    diffs = []
    for key, x, y in zip(KEYS, ra, rb):
        check(x["request_sha256"] == y["request_sha256"], "prompt or sampling drift")
        if x["ids"] != y["ids"]:
            first = next(i for i, (l, r) in enumerate(zip(x["ids"], y["ids"]), 1) if l != r)
            diffs.append(dict(key=key, first_difference=first))
    return dict(formal_comparison=False, A=a, B=b, exact_streams=34-len(diffs), first_differences=diffs,
                graph_logs_present=all(r["graph_mode_logged"] and r["capture_reported"] for r in [a, b]),
                throughput_change_pct=100*(b["output_tok_s"]/a["output_tok_s"]-1),
                latency_reduction_pct={k: 100*(1-b[k]/a[k]) for k in ["ttft_ms", "tpot_ms", "e2e_ms"]},
                required_net_s=a["wall_s"]*30/130, observed_net_s=a["wall_s"]-b["wall_s"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("A", type=Path)
    p.add_argument("B", type=Path, nargs="?")
    args = p.parse_args()
    left = examine(args.A, "A")
    result = compare(left, examine(args.B, "B")) if args.B else left[0]
    print(json.dumps(result, indent=2, allow_nan=False))
    if args.B and result["exact_streams"] != 34:
        raise SystemExit(2)
