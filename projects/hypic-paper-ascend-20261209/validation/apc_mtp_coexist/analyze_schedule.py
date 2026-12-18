"""Read two completed Q32 arms on the host. Emit counts only.

Reconstruct a plausible MTP1 schedule from SSE packet groups, first response
order and engine iteration totals. Validate against every available TP timing
sample. No server request identities, logits or actual draft IDs are available
here, so even a perfect reconstruction cannot certify same-schedule parity.
"""
from collections import Counter
import hashlib
from itertools import accumulate
import json
from pathlib import Path
import re
import sys

PROMPT, APC, OUTPUT, WIDTH = 32768, 16128, 512, 32
ALIGN = 896
FRAME = re.compile(r"Iteration\((\d+)\): (\d+) context requests, (\d+) context tokens, "
                   r"(\d+) generation requests, (\d+) generation tokens")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_case(folder, cold):
    r = json.loads((folder/"receipt.json").read_bytes())
    wire = (folder/"response.sse").read_bytes()
    body = (folder/"request.json").read_bytes()
    require(hashlib.sha256(body).hexdigest() == r["request_sha256"] and
            hashlib.sha256(wire).hexdigest() == r["sse_sha256"] and
            r["http_status"] == 200 and not r["error"] and r["key"] == folder.name,
            "unbound response")
    data = [l[5:].strip() for l in wire.splitlines() if l.startswith(b"data:")]
    require(data and data.pop() == b"[DONE]", "incomplete SSE")
    events = [json.loads(x) for x in data]
    choices = [c for e in events for c in e.get("choices", [])]
    chunks = [c["token_ids"] for c in choices if c.get("token_ids")]
    received = [e for e in r["events"] if e["token_ids"]]
    usage, = [e["usage"] for e in events if e.get("usage") is not None]
    ids = [t for chunk in chunks for t in chunk]
    require(r["response_id"] and all(e.get("id") in (r["response_id"], None)
            and "error" not in e for e in events) and all(c["index"] == 0 for c in choices)
            and [c["finish_reason"] for c in choices if c.get("finish_reason")] == ["length"]
            and chunks == [e["token_ids"] for e in received] and ids == r["output_token_ids"]
            and all(type(t) is int and t >= 0 for t in ids) and len(ids) == OUTPUT
            and usage["prompt_tokens"] == PROMPT and usage["completion_tokens"] == OUTPUT
            and ((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
            == (0 if cold else APC), "bad SSE framing or APC")
    widths = [len(c) for c in chunks]
    require(widths[0] == 1 and set(widths) <= {1, 2}, "not MTP1 packets")
    return dict(submit=r["submit_ns"], first=received[0]["received_ns"], end=r["done_ns"],
                request=r["request_sha256"], response=r["response_id"], ids=ids, widths=widths)


def read_arm(root):
    plan = json.loads((root/"ENTRY_PLAN.json").read_bytes())
    args = plan["argv"]
    args[args.index("--port")+1] = "PORT"
    identity = [args, plan["pins"], plan["base_env_sha"]]
    names = ["warmup-00", "warmup-01"] + [f"request-{i:02}" for i in range(WIDTH)]
    rows = [read_case(root/"client"/key, i == 0) for i, key in enumerate(names)]
    require(len({x["response"] for x in rows}) == len(rows) and
            rows[0]["end"] <= rows[1]["submit"] and rows[1]["end"] <= min(x["submit"] for x in rows[2:])
            and max(x["submit"] for x in rows[2:]) < min(x["first"] for x in rows[2:]),
            "warmup or overlap")
    logs = "\n".join((root/f"server.{k}").read_text(errors="replace") for k in ("stdout", "stderr"))
    frames = [tuple(map(int, f)) for f in FRAME.findall(logs)]
    token_sum = 0
    selected = []
    for frame in reversed(frames):
        selected.append(frame)
        token_sum += frame[2]
        if token_sum >= WIDTH*(PROMPT-APC):
            break
    selected.reverse()
    require(token_sum == WIDTH*(PROMPT-APC) and selected[0][3] == 0 and
            all(y[0] == x[0]+1 for x, y in zip(selected, selected[1:])), "iteration log gap")
    return identity, rows, [f[1:] for f in selected]


def ranks(rows, key):
    vals = [r[key] for r in rows]
    require(len(set(vals)) == len(vals), "ambiguous arrival order")
    order = sorted(range(len(rows)), key=vals.__getitem__)
    return [order.index(i) for i in range(len(rows))]


def reconstruct(frames, widths):
    """Infer ordered prefill and active decode entries before row compaction."""
    ends = [j-1 for j in range(1, len(frames)) if frames[j][2] > frames[j-1][2]]
    require(len(ends) == len(widths), "need one new decode row per prefill completion")
    cuts = [[] for _ in widths]
    progress = [APC]*len(widths)
    prefix = [list(accumulate(row)) for row in widths]
    layouts = []
    for j, (n, tokens, batch, gen) in enumerate(frames):
        pre, dec = [], []
        for i, end in enumerate(ends):
            if j <= end:
                cap = PROMPT if j == end else PROMPT//ALIGN*ALIGN
                q = min(tokens, cap-progress[i])
                if q > 0:
                    pre.append((progress[i], q))
                    progress[i] += q
                    tokens -= q
                    cuts[i].append(q)
                require(progress[i] == PROMPT if j == end else progress[i] % ALIGN == 0,
                        "unexpected prefill boundary")
            elif j-end < len(widths[i]):
                emitted = prefix[i][j-end-1]
                dec.append((PROMPT+emitted-1, min(2, OUTPUT-emitted)))
        require(tokens == 0 and len(pre) == n and len(dec) == batch and
                sum(q for _, q in dec) == gen, "layout inconsistent with engine totals")
        layouts.append((pre, dec))
    require(all(end+len(w) <= len(frames) for end, w in zip(ends, widths)), "missing tail")
    return ends, cuts, layouts


def timing(root, layouts):
    directory = root/"q38_mixed_time"
    if not directory.exists():
        return 0
    mixed = [(p, d) for p, d in layouts if p and d and max(q for _, q in p) > 256]
    samples = (2, 8, 17, 26, 35, 44, 53, 62, 69)
    for rank in range(4):
        rows = [json.loads(s) for s in (directory/f"timing-{rank}.jsonl").read_bytes().splitlines()]
        require([r["number"] for r in rows] == list(samples), "incomplete samples")
        for r in rows:
            pre, dec = mixed[r["number"]-1]
            pairs = list(zip(r["starts"], r["lengths"]))
            require(r["rank"] == rank and len(pairs) == len(r["starts"]) == len(r["lengths"])
                    and [pairs[i] for i in r["pre"]] == pre
                    and [v for i, v in enumerate(pairs) if i not in r["pre"]] == dec,
                    "measured layout mismatch")
    return len(samples)*4


def first_diff(left, right):
    return next((i for i, (x, y) in enumerate(zip(left, right)) if x != y), None)


def displacement(left, right):
    return dict(same_position=sum(i == j for i, j in zip(left, right)),
                pair_inversions=sum((left[i]-left[j])*(right[i]-right[j]) < 0
                                    for i in range(len(left)) for j in range(i)))


def analyze(roots):
    arms = [read_arm(root) for root in roots]
    require(arms[0][0] == arms[1][0] and [r["request"] for r in arms[0][1]] ==
            [r["request"] for r in arms[1][1]], "plan or request mismatch")
    left, right = [rs[2:] for _, rs, _ in arms]
    report = dict(same_schedule_certified=False, causal_attribution=False,
                  warmup_exact=sum(x["ids"] == y["ids"] for x, y in
                                   zip(arms[0][1][:2], arms[1][1][:2])))
    for key in ("submit", "first"):
        report[key] = displacement(ranks(left, key), ranks(right, key))
    a, b = [v[2] for v in arms]
    first = first_diff(a, b)
    report["geometry"] = dict(equal_steps=sum(x == y for x, y in zip(a, b)),
                              first_different_step=None if first is None else first+1)
    diffs = [first_diff(x["ids"], y["ids"]) for x, y in zip(left, right)]
    report["first_different_tokens"] = sorted(i+1 for i in diffs if i is not None)
    matched_cut = 0
    for x, y, d in zip(left, right, diffs):
        cut = first_diff(x["widths"], y["widths"])
        if d is not None and cut is not None and sum(x["widths"][:cut]) == d:
            matched_cut += 1
    report["difference_at_first_changed_packet_width"] = matched_cut
    recipes = []
    for name, root, (_, rs, frames) in zip(("A", "B"), roots, arms):
        rows = rs[2:]
        order = ranks(rows, "first")
        ends, cuts, layout = reconstruct(frames, [r["widths"] for r in sorted(rows, key=lambda x:x["first"])])
        recipes.append([cuts[o] for o in order])
        steps = [ends[o]+next(i for i, n in enumerate(accumulate(r["widths"])) if n > d)
                 for d, o, r in zip(diffs, order, rows) if d is not None]
        report[name] = dict(steps=len(frames), timing_rank_rows=timing(root, layout),
                            prefill_steps=sum(t>0 for _, t, _, _ in frames),
                            generation_requests=sum(b for _, _, b, _ in frames),
                            inferred_first_different_steps=sorted(j+1 for j in steps),
                            inferred_divergent_decode_batches=dict(Counter(frames[j][2] for j in steps)),
                            inferred_divergent_mixed_steps=sum(bool(frames[j][1]) for j in steps))
    same = [x == y for x, y in zip(*recipes)]
    report["inferred_same_prefill_lengths"] = sum(same)
    report["divergent_despite_inferred_same_lengths"] = sum(s and d is not None for s, d in zip(same, diffs))
    return report


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: analyze_schedule.py NATIVE_ARM CANDIDATE_ARM")
    print(json.dumps(analyze([Path(s) for s in sys.argv[1:]]), sort_keys=True))
