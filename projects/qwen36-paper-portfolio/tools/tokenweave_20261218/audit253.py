"""Read the sealed S249 S64 default install after a nonzero APC rejection.

Run on stdin inside the original control directory with Python 3.11 -B.
Proves user packaging and actual invocation only. No timing, qualification,
stream alignment, donor attribution or promotion of the failed run.
"""
import json
from pathlib import Path

import control249 as c
from control249 import check, digest, read, tag, HERE, q, runner, score


PIN = "5aa52fa171a2e77de4620237c26bbaacf3f7d3c650640044699b247094cb4585"


def observe():
    c.guard(PIN)
    ident = read(q.E/"tw249-64-claim.json")
    check(ident == read(HERE/"identity64.json") and ident["launch"] == PIN
          and ident["key"] == c.label(64) and ident["job"] == HERE.name
          and (HERE/"failure64.json").is_file() and not (HERE/"terminal64.json").exists()
          and "ValueError: peak or APC" in (HERE/"queue64.log").read_text(), "prior rejection")
    owner = q.owner(c.label(64))
    root = owner/"candidate"
    tree = runner.tree(root)
    try:
        c.audit(PIN, 64)
    except ValueError as exc:
        # The frozen audit has already checked service, tree, deployment,
        # four ranks, all HTTP replies and their raw SSE before this point.
        if str(exc) != "peak or APC":
            raise
    else:
        raise ValueError("unexpected pass")
    t, _ = c.context(64)
    cfg = read(root/"ENTRY_PLAN.json")
    cli = root/"client"
    result = read(cli/"CLIENT_RESULT.json")
    rows, counts = [], {}
    for key, prompt, response in zip(t.h.KEYS, t.prompts, result["warmups"]+result["measured"], strict=True):
        rows.append(t.v.exact_request(cli, key, prompt, t.h.ALIAS, response))
        usage, = read(cli/key/"receipt.json")["usage"]
        tokens = usage["prompt_tokens_details"]["cached_tokens"]
        check(type(tokens) is int and 0 <= tokens < 65536, "APC counter")
        if tokens:
            counts[key] = tokens
    score.metrics(rows, result["release_ns"])
    check(t.v.peak_inflight(rows[2:]) == 32 and len(counts) == 1
          and set(counts) <= set(t.h.KEYS[2:]) and sum(counts.values()) == 60928, "observed cache")
    key, = counts
    data = dict(zip(t.h.KEYS, t.prompts, strict=True))
    shared = {other: next((i for i,(l,r) in enumerate(zip(data[key], value)) if l!=r), 65536)
              for other, value in data.items() if other != key and value[:counts[key]] == data[key][:counts[key]]}
    check(shared, "no compatible common prefix")
    samples = list(map(json.loads, (root/"capacity.jsonl").read_bytes().splitlines()))
    p = t.cap.pressure(samples)
    check(samples[0]["ns"] <= result["release_ns"] < max(r["done_ns"] for r in rows) <= samples[-1]["ns"]
          and p["apc_hits"] == sum(counts.values()) and p["apc_queries"] == 32*65536
          and p["preemptions"] == p["sample_failures"] == 0, "engine counters")
    log = "\n".join((root/("server."+x)).read_text(errors="replace") for x in ("stdout","stderr"))
    g = t.cap.geometry(log, 32*65536-p["apc_hits"])
    check(g["graph_logged"] and g["capture_reported"] and g["excess_context_rows"] == 0
          and g["warmup_context_rows"] == 2*65536 and g["context_rows"] == 32*65536-p["apc_hits"], "rows")
    hits, steps = score.qa.timeline(log, g)
    proof = c.proof249.workers(root, 64, cfg["files"], tmpdir=Path(cfg["tmp"]), archived=root/"workers")
    check(hits and proof["projection_rows"] == hits[:1] and proof["direct_calls"] > 0
          and proof["mixed_events"] == steps["mixed_steps"] and proof["resident"] == 692
          and proof["input_checks"] == proof["output_checks"] == 0, "default takeover")
    a, _ = c.prior(64)
    check(a["apc_hit_tokens"] == 0 and a["warm_apc"] == [0,0] and a["protocol"] == cfg["common"]
          and a["inputs"] == cfg["inputs"] and a["base_env"] == cfg["base_env"]
          and runner.tree(root) == tree, "A or closure changed")
    return dict(install_only=True, formal=False, accepted=False, lossless=False, rejected="peak or APC",
                primary_failure=digest(HERE/"failure64.json"), owner=owner.name, tree=tree, profile=64,
                entry=tag(cfg), wheel=c.WHEEL, proof=proof, pool=c.capacity(root,64), requests=32, peak=32,
                tokens=32*512, cache=counts, compatible_prefix=shared, cached_owner_proven=False,
                queries=p["apc_queries"], computed=g["context_rows"], native_cached=a["apc_hit_tokens"],
                client=digest(cli/"CLIENT_RESULT.json"))


if __name__ == "__main__":
    print(json.dumps(observe(), sort_keys=True, allow_nan=False))
