"""Audit one Q32 candidate against the pinned, reusable native arm on yyp."""
import argparse
from pathlib import Path
import json
from math import isfinite
import statistics
import tempfile
from mp_run import helpers, stage, HERE


def candidate(h, audit, root, spec):
    check,read,sha,KEYS,ALIAS=h.check,h.read,h.sha,h.KEYS,h.ALIAS
    original,prompts=h.inputs()
    arm=root/"candidate"
    _,verifier=audit.load_transport()
    plan=read(arm/"ENTRY_PLAN.json")
    check(read(root/"exit_code")==0 and read(arm/"cleanup.json")==dict(
          pid=read(arm/"pid.json")["pid"], server_exit=0),"abnormal termination")
    check(plan["arm"]=="B" and plan["pins"]==h.PINS and plan["spec"]==spec
          and plan["launcher_sha"]==sha(HERE/"mp_run.py")
          and plan["argv"]==h.command(original,plan["port"],8064,"FULL_DECODE_ONLY")
          and not plan["formal_comparison"],"launch drift")
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/"candidate"
        path.mkdir()
        env,hashes=stage(h,path,spec)
        check({k:v.replace(str(path),str(arm)) for k,v in env.items()}==plan["plugin_env"]
              and hashes==plan["plugin_hashes"],"isolation")
        for f in (path/"site").rglob("*"):
            if f.is_file():
                check(sha(f)==sha(arm/f.relative_to(path)),"deployed file")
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
    diag=audit.stage_times(arm, wall, [r["apc"] for r in rows[:2]])
    check(diag["graph_mode_logged"] and diag["capture_reported"],"missing graph")
    return dict(arm="B",diagnostic_only=True,warm_apc=[r["apc"] for r in rows[:2]],
                measured_apc=16128,**metrics,**diag),dict(plan,ceiling=8064),rows


def _frame(e, sampled):
    values = e["ms"]
    if (sampled and not values) or any(not isinstance(times, list) or not times or
                         any(type(t) not in (int, float) or not isfinite(t) or t < 0 for t in times)
                         for times in values.values()):
        raise ValueError("missing or invalid timer events")
    timed = {k: len(v) for k, v in values.items()}
    elapsed = {k: sum(v) for k, v in values.items()}
    frame = dict(step=e["number"], forward_ms=e["forward_ms"],
                 decode=len(e["lengths"])-len(e["pre"]),
                 prefill_rows=sum(e["lengths"][j] for j in e["pre"]))
    if not sampled:
        return dict(frame, counts=timed, total_ms=elapsed)
    counts = e["counts"]
    # mixed_fx_time always times i=0. At offset zero the first extra is i=8.
    first_extra = e["number"] % 8 or 8
    if (not isinstance(counts, dict) or set(counts) != set(timed) or
            any(type(n) is not int or n <= 0 or timed[k] != 1+len(range(first_extra, n, 8))
                for k, n in counts.items())):
        raise ValueError("FX timer count disagrees with rotating offset")
    return dict(frame, counts=counts, sample_counts=timed, sample_ms=elapsed)


def timing(root, sampled=None):
    by_rank=[]
    for rank in range(4):
        rows=[json.loads(line) for line in (root/f"timing-{rank}.jsonl").read_bytes().splitlines()]
        seq=[(e["number"],e["lengths"],e["starts"],e["pre"]) for e in rows]
        if (not rows or len(set(r[0] for r in seq))!=len(seq)
                or (rank and seq!=previous) or not all(e["rank"]==rank for e in rows)):
            raise ValueError("invalid or unmatched sample")
        previous=seq
        if sampled is None:
            sampled = "counts" in rows[0]
        if any(("counts" in e) != sampled for e in rows):
            raise ValueError("timer sampling format changed")
        by_rank.append([_frame(e, sampled) for e in rows])
    return by_rank


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("helpers",type=Path)
    p.add_argument("spec",type=Path)
    p.add_argument("stage",type=Path)
    a=p.parse_args()
    h,audit=helpers(a.helpers)
    left=a.stage.parent/"ppas-q32-A-probe02.zpMY6PPS"
    spec=h.read(a.spec)
    b=candidate(h,audit,a.stage,spec)
    h.check(b[1]["baseline"]==left.name,"incorrect baseline")
    native=audit.examine(left,"A")
    result=audit.compare(native,b)
    result["measured_exact"]=32-sum(x["key"].startswith("request-") for x in result["first_differences"])
    result["plugins"]=[x["key"] for x in spec["plugins"]]
    if "q38_mixed_time" in result["plugins"]:
        probe, = [x["module"] for x in spec["plugins"] if x["key"] == "q38_mixed_time"]
        result["event_times"]=timing(a.stage/"candidate/q38_mixed_time", sampled=probe=="mixed_fx_time")
    if spec.get("ordered_ms"):
        from ordered_client import verify_order
        h.check(b[1]["simultaneous"] is False
                and b[1]["ordered_sha"]==h.sha(HERE/"ordered_client.py"), "order policy")
        result["order"]=verify_order(left/"native/client",a.stage/"candidate/client")
        result["not_comparable"]="ordered correctness only"
        for k in ("throughput_change_pct","latency_reduction_pct","observed_net_s"):
            del result[k]
    print(json.dumps(result,allow_nan=False),flush=True)
    if "order" in result and not result["order"]["diagnostic_match"]:
        raise SystemExit(2)
    if result["exact_streams"]!=34:
        raise SystemExit(2)
