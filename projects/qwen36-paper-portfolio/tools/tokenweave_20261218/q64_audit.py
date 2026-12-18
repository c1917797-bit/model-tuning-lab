"""Independent Q64 replay of transport, actual step geometry and TokenWeave receipts."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import statistics

LENGTH, OUTPUT, WIDTH = 65536, 512, 32
BASELINE = "q64cap-A-natural02.yGux2Bo8"
FROZEN = "ac61bd44c17e9420c642ed16891edf8714b2184bc4db9a623c48cbf79b0e9ea6"
A_LIST = "b781155b784eeb699f7558ce258375b29c63e65bcc787842f5b091c44d51bc6f"
A_REPORT = "2c22ea7ca96052ceac82d92adbadb77d8f1c59fd0f06651127aa5fda7bdb6a7b"
A_STEPS = "5f21725126fb0953f6c71af0265ce6fed1a31aa705e22185f50d0df90a0acf6f"
PATTERN = (r"Iteration\((\d+)\): (\d+) context requests, (\d+) context tokens, "
           r"(\d+) generation requests, (\d+) generation tokens, iteration elapsed time: ([0-9.]+) ms")


def check(ok, label):
    if not ok:
        raise ValueError(label)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for buf in iter(lambda: f.read(1 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def check_list(owner, listing, *, full):
    """Check coreutils SHA-256 receipts relative to their original owner."""
    root = owner.resolve(strict=True)
    found = set()
    for line in listing.read_text().splitlines():
        m = re.fullmatch(r"([0-9a-f]{64}) [ *](.+)", line)
        check(m is not None, "malformed evidence list")
        path = (root / m[2]).resolve(strict=True)
        check(root in path.parents and path not in found and path.is_file()
              and digest(path) == m[1], "evidence drift or duplicate")
        found.add(path)
    check(found, "empty evidence")
    if full:
        check(found == {x.resolve() for x in root.rglob("*") if x.is_file()}, "incomplete manifest")


def closed(owner):
    check(read(owner/"exit_code") == 0, "unfinished or failed MAIN owner")
    check_list(owner, owner/"SHA256SUMS", full=False)


def timeline(log, stats):
    """Select the measured suffix using cap.geometry's independent warmup split."""
    rows = [tuple(map(int, row[:5]))+(float(row[5]),) for row in re.findall(PATTERN, log)]
    count = stats["steps"]
    check(0 < count < len(rows) and all(t[0] == s[0]+1 for s,t in zip(rows, rows[1:])),
          "engine step gap")
    tail = rows[-count:]
    check(tail[0][1] > 0 and not tail[0][3] and sum(x[2] for x in tail)==stats["context_rows"]
          and sum(x[2] for x in rows[:-count]) == stats["warmup_context_rows"], "measured suffix")
    hits, mixed, extra = [], [], []
    for step,p,c,d,g,ms in tail:
        check(0 < p+d <= WIDTH and 0 < c+g <= 8064 and math.isfinite(ms) and ms > 0
              and bool(p)==bool(c) and bool(d)==bool(g), "invalid engine geometry")
        if p and d:
            n = c+g
            mixed.append(n)
            if 7168 <= n <= 8064 and n % 2 == 0:
                # The worker requires max(query length) > 256. At least one such
                # prefill is guaranteed only when the aggregate proves it.
                check(c > 256*p, "ambiguous maximum query length")
                hits.append(n)
        elif (p==0 and 1<d<=WIDTH and g>2*d and g-2*(d-1)>=7168 and g%2==0):
            # A preempted prompt can be reissued as generation in the engine
            # log. It must still match each worker check in sequence.
            extra.append((step,d,g))
            hits.append(g)
    check(hits, "no eligible mixed step")
    # Full geometry remains local. Preserve its order-sensitive digest.
    return hits, dict(mixed_steps=len(mixed), eligible_steps=len(hits),
                      bypassed_steps=len(mixed)+len(extra)-len(hits), generation_replays=extra,
                      selected_rows=Counter(hits),
                      selected_total=sum(hits), mixed_total=sum(mixed),
                      geometry_sha256=hashlib.sha256(json.dumps(
                          [r[1:5] for r in tail],separators=(",",":")).encode()).hexdigest(),
                      mixed_s=sum(r[5] for r in tail if r[1] and r[3])/1000,
                      step_s=sum(r[5] for r in tail)/1000)


def inspect_workers(root, pins, hits, mode):
    check(mode in ("verify", "measure") and hits, "mode or empty selection")
    verify = mode == "verify"
    expected = hits if verify else hits[:1]
    pids = set()
    traces = {}
    for rank in range(4):
        trace = root/"q38_weave"/f"rank-{rank}.jsonl"
        events = [json.loads(row) for row in trace.read_bytes().splitlines()]
        check(len(events)==len(expected)+1, "incomplete or additional worker frames")
        head = events[0]
        check(head["rank"]==rank and head["physical"]==rank+2 and head["verify"] is verify
              and head["source"]==pins["tw_live.py"] and head["core"]==pins["tw_stream.py"]
              and type(head["pid"]) is int and head["pid"]>0, "worker identity")
        pids.add(head["pid"])
        traces[trace.name] = digest(trace)
        for i,(r,n) in enumerate(zip(events[1:],expected),1):
            check(r["step"]==i and r["n"]==n and r["k"]==((n+23)//24)*12
                  and r["calls"]==63, "cut, geometry or layer drift")
            if verify:
                check(r["checks"]==63*3 and r["failed"]==[], "same-input boundary mismatch")
            else:
                check("checks" not in r and "failed" not in r, "unexpected verification in timing")
    check(len(pids)==4, "duplicate worker")
    return dict(mode=mode, trace_sha256=traces, observed_steps_per_rank=len(expected),
                observed_layers_per_rank=63*len(expected), first_hit_only=not verify,
                same_input_boundary_checks=4*63*3*len(expected) if verify else 0,
                boundary_scope=["res2","norm2","q"] if verify else [])


def compare_streams(keys, a, b):
    check(len(keys)==len(a)==len(b)==WIDTH+2, "wrong stream count")
    differences = []
    for key, x, y in zip(keys,a,b):
        check(x["request_sha256"]==y["request_sha256"] and
              len(x["output_token_ids"])==len(y["output_token_ids"])==OUTPUT, "request mismatch")
        index = next((i for i,(p,q) in enumerate(zip(
            x["output_token_ids"],y["output_token_ids"]),1) if p!=q),None)
        if index is not None:
            differences.append(dict(key=key,first_difference=index))
    return dict(measured_exact=WIDTH-sum(r["key"] in keys[2:] for r in differences),
                exact_streams=len(keys)-len(differences), first_differences=differences)


def client(h, cap, verifier, root, prompts, role):
    """Rebuild both arms from the actual SSE, release barrier, pressure and logs."""
    folder = root/"client"
    result = read(folder/"CLIENT_RESULT.json")
    check(result["arm"]==role and result["diagnostic_only"] is True and not result["error"]
          and len(result["warmups"])==2 and len(result["measured"])==WIDTH
          and result["concurrency"]==WIDTH and len(h.KEYS)==len(prompts)==34, "client")
    raw, checked, cached = [], [], []
    for key,p,s in zip(h.KEYS,prompts,result["warmups"]+result["measured"]):
        r = verifier.exact_request(folder,key,p,h.ALIAS,s)
        rec = read(folder/key/"receipt.json")
        check(s["ok"] and not rec["error"] and rec["http_status"]==200 and rec["key"]==key
              and rec["response_id"]==r["response_id"] and rec["finish_reasons"]==["length"]
              and len(rec["output_token_ids"])==OUTPUT and all(type(t) is int and t>=0
                 for t in rec["output_token_ids"]) and len(rec["usage"])==1
              and digest(folder/key/"response.sse")==rec["sse_sha256"],"invalid SSE")
        use = rec["usage"][0]
        check(use["prompt_tokens"]==LENGTH and use["completion_tokens"]==OUTPUT, "usage")
        cached.append((use.get("prompt_tokens_details") or {}).get("cached_tokens"))
        checked.append(r)
        raw.append(rec)
    start = result["release_ns"]
    timed = checked[2:]
    first, last = min(r["submit_ns"] for r in timed),max(r["submit_ns"] for r in timed)
    check(len({r["response_id"] for r in checked}) == 34 and
          checked[0]["done_ns"] <= checked[1]["submit_ns"] <= checked[1]["done_ns"] <= start <= first
          and last < min(r["done_ns"] for r in timed) and verifier.peak_inflight(timed)==WIDTH,
          "warmup, barrier or overlap")
    wall = (max(r["done_ns"] for r in timed)-start)/1e9
    check(all(type(x) is int and x==0 for x in cached[2:]), "Q64 APC differs from native")
    samples = [json.loads(s) for s in (root/"capacity.jsonl").read_bytes().splitlines()]
    pressure = cap.pressure(samples)
    check(samples[0]["ns"]<=start and samples[-1]["ns"]>=max(r["done_ns"] for r in timed),
          "pressure interval")
    log = "\n".join((root/f"server.{k}").read_text(errors="replace") for k in ("stdout","stderr"))
    g = cap.geometry(log,WIDTH*LENGTH)
    check(g["capture_reported"] and g["graph_logged"] and g["excess_context_rows"]==0,
          "graph capture or context drift")
    hits, timing = timeline(log,g)
    check(0.90 < timing["step_s"]/wall < 1.02, "unreconciled wall")
    metrics = dict(arm=role, peak_http_inflight=WIDTH, release_spread_ms=(last-first)/1e6,
                   warm_apc=cached[:2], measured_apc=0, pressure=pressure, geometry=g,
                   wall_s=wall, output_tok_s=WIDTH*OUTPUT/wall,
                   ttft_ms=statistics.fmean(r["ttft_ns"] for r in timed)/1e6,
                   tpot_ms=statistics.fmean(float(r["tpot_ns"]) for r in timed)/1e6,
                   e2e_ms=statistics.fmean(r["done_ns"]-r["submit_ns"] for r in timed)/1e6,
                   **timing)
    return metrics, raw, hits


def changes(a,b):
    keys = ("output_tok_s","ttft_ms","tpot_ms","e2e_ms")
    check(all(math.isfinite(x[k]) and x[k]>0 for x in (a,b) for k in keys),"metric")
    return {k:dict(delta=b[k]-a[k], improvement_pct=100*(b[k]/a[k]-1)*
                   (1 if k=="output_tok_s" else -1)) for k in keys}
