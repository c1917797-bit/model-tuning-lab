"""Reconcile the dated PAPER26 single runs with the PAPER36 goal checkpoint.

This is a read-only diagnostic. It does not admit a job, certify correctness,
choose a winner, count new pairs, or treat a microbenchmark as model speed.
Use --target on the evidence host to rehash the actual two run reports.
"""
import argparse
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path

HERE = Path(__file__).resolve().parent
LEDGERS = HERE.parents[3]/".agents"/"experiments"
IDS = ("exp-20261220-tokenweave-guard", "exp-20261221-tokenweave-logical",
       "exp-20261222-tokenweave-split")
TOKENS = 32 * 512
GOAL = 1.30


def check(ok, why):
    if not ok:
        raise ValueError(why)


def read_docs():
    docs = [json.loads((LEDGERS/(k+".yaml")).read_bytes()) for k in IDS]
    check(tuple(d["id"] for d in docs) == IDS, "ledger binding")
    return docs


def rehash(root, stage):
    folder = root/stage["directory"]
    check(folder.parent == root and folder.is_dir() and not folder.is_symlink(),
          "invalid evidence directory")
    result = {}
    for name, pin in stage["reports"].items():
        path = folder/name
        check(path.parent == folder and path.is_file() and not path.is_symlink(), "invalid report")
        raw = path.read_bytes()
        check(sha256(raw).hexdigest() == pin, "changed report "+name)
        result[name] = json.loads(raw)
    return result


def summarize(guard, logical, split, target=None):
    check(all(d["model"]=="Qwen3.8-27B BF16" for d in (guard, logical, split)) and
          logical["baseline"] == split["baseline"] and
          all(all(x in stack for x in ("0.30.0", "MTP1", "APC", "FULL_DECODE_ONLY"))
              for stack in (logical["baseline"],guard["stack"])), "model or stack")
    check(split["formal_pairs"] == logical["formal_pairs"] == dict(Q32=0, Q64=0)
          and not split["task_accuracy_run"] and not logical["free_exact_passed"],
          "changed checkpoint, read new pair and losslessness receipts")
    table = {}
    for index,(length, side, stage) in enumerate(((32,"sm","cm"),(64,"gm","lm"))):
        key = "Q"+str(length)
        run = logical["C_free_"+key.lower()]
        check(run["same_A_as_parent"] and not run["formal_comparison"], "comparison scope")
        a,b = guard[side]["A"], run["B"]
        gain = b["output_tok_s"]/a["output_tok_s"]-1
        limit = a["wall_s"]/GOAL
        gap = b["wall_s"]-limit
        history = split["paper31"]["prior_single"][index]
        for x, name in ((a,"A"),(b,"B")):
            check(isclose(x["output_tok_s"]*x["wall_s"],TOKENS,abs_tol=1e-6) and
                  abs(x["output_tok_s"]-history[name])<0.000051, "token or rate drift")
        check(history["n"] == length*1024 and abs(gap-history["delta_to_goal_s"])<0.00051,
              "wrong workload or remaining time")
        s = split["paper35"]["sensitivity"][key.lower()]
        steps = s["historical_steps"]
        check(steps>0 and s["cycles_per_step"]==15 and
              abs(steps*15*s["required_ms"]-gap*1000)<0.51, "step budget")
        latencies = {k:100*(1-b[k]/a[k]) for k in ("ttft_ms","tpot_ms","e2e_ms")}
        check(all(isfinite(v) for v in latencies.values()) and
              0 <= run["measured_exact"] <= 32, "invalid measurements")
        if target is not None:
            reports = rehash(target,logical["stages"][stage])
            prefix = "tw26-"+stage
            actual = reports[prefix+".json"]
            check(all(actual["B"][k]==b[k] and actual["A"][k]==a[k]
                      for k in ("output_tok_s","wall_s",*latencies)) and
                  actual["measured_exact"]==run["measured_exact"], "raw run mismatch")
            check(reports[prefix+("-audit.json" if length==32 else "-projection.json")]
                  ["eligible_steps"]==steps, "eligible step count")
        table[key] = dict(input_tokens=length*1024, output_tokens=512, concurrency=32,
                          native_tps=a["output_tok_s"], candidate_tps=b["output_tok_s"],
                          target_tps=GOAL*a["output_tok_s"], gain_pct=100*gain,
                          latency_reduction_pct=latencies, wall_limit_s=limit, gap_s=gap,
                          eligible=steps, remaining_ms_per_eligible_step=gap*1000/steps,
                          free_exact=run["measured_exact"], formal_pairs=split["formal_pairs"][key])
    return dict(diagnostic=table, evidence_rehashed=target is not None,
                scope="PAPER26 single measurements, PAPER36 checkpoint",
                accuracy_run=False, formal=False, acceptance=False)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--target",type=Path)
    print(json.dumps(summarize(*read_docs(),target=cli.parse_args().target),
                     sort_keys=True,allow_nan=False))
