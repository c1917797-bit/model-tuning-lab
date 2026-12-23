"""Cross-check which mixed steps must include the six short S137 requests.

Conditional on a fresh isolated owner, no external KV source, normal MTP1
accounting and no other requests. Do not infer identity from packet order.
"""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import risk138 as risk


def need(v, msg):
    if not v:
        raise ValueError(msg)


def early(steps, positions, events, background=32768):
    need(steps and [x[0] for x in steps] == list(range(len(steps))), "engine gap")
    need(positions == sorted(set(positions)) and len(positions) == len(events)
         and all(0 <= i < len(steps) for i in positions), "alignment")
    event = dict(zip(positions, events))
    seen = 0
    out = []
    for i, p, c, d, g in steps:
        need(0 <= p <= c and 0 <= d <= g <= 2*d and 0 < p+d <= 32
             and bool(p) == bool(c) and bool(d) == bool(g), "unexpected engine row")
        if seen < background:
            need(d <= 6, "early background generation")
            if p and d == 6 and g == 12:
                e = event.get(i)
                need(e is not None and (e["requests"], e["scheduled"], e["spec"])
                     == (p+d, c+g, 6), "unbound frame")
                out.append(dict(step=i, previous_context=seen, context=c, decode_rows=g,
                                scheduled=c+g, direct_per_rank=len(e["hits"])))
        seen += c
    return dict(early_six_decode=out,
                all_48_layer_steps=[r["step"] for r in out if r["direct_per_rank"] == 48],
                conditional=True, individual_slots_observed=False, numerical_credit=False)


def inspect(d, arm):
    z = d/"tw137-graded.GZF9QuS7"
    marker = z/"score137.py"
    risk.pinned(marker, "16b944acce0d3bf8a96c4984eb9057fa367ac0d9918abf21e65618a56a639ff6")
    sys.path.insert(0, str(z))
    import score137 as reader
    need(Path(reader.__file__).resolve() == marker, "grade path")
    t = reader.q.setup(d)
    need(arm in ("A", "B") and len(t.batch[0]) == 32
         and [i["score_frozen_smoke"] for i, _ in t.batch[0]] == [True]*6+[False]*26
         and all(i["task"] == "long-background" and len(b["prompt"]) == 32768
                 for i, b in t.batch[0][6:]), "six short and 26 long")
    with reader.q.wave(t):
        owner, plan, stats, rows = reader.checked(d, t, arm)
    root = owner/reader.s.ROLES[arm]
    doc = json.loads((z/"grades"/(arm+".json")).read_bytes())
    need(doc["owner"] == owner.name and doc["wave"] == t.wave and doc["entry"] ==
         sha256((root/"ENTRY_PLAN.json").read_bytes()).hexdigest(), "grade binding")
    text = (root/"server.stdout").read_text(errors="replace")
    steps = [tuple(map(int, x)) for x in risk.PAT.findall(text)]
    need(steps and len(steps) == text.count("Iteration(") and stats["requests"] == 32, "trace")
    common = dict(owner=owner.name, steps=len(steps), outputs=stats["output_tokens"],
                  first_steps=steps[:7], formal=False)
    if arm == "A":
        need(doc["hits"] is None, "native")
        return common
    proc = subprocess.run([sys.executable, "-B", str(z/"score57.py"), "workers", str(d), str(owner)],
                          text=True, input=json.dumps(plan), stdout=subprocess.PIPE,
                          check=True, timeout=100)
    hit = json.loads(proc.stdout)
    need(hit == doc["hits"] and hit["ranks"] == 4 and hit["resident"] == 692, "worker replay")
    stream = root/"q38_weave"/"vtc22"/"vtc22-0.jsonl"
    events = [json.loads(r) for r in stream.read_bytes().splitlines()[2:]]
    need(sum(len(e["hits"]) for e in events)*4 == hit["vtc_direct_calls"], "hit count")
    result = early(steps, hit["vtc_steps"], events)
    return dict(common, **result, hits={k: v for k, v in hit.items() if k != "vtc_steps"})


if __name__ == "__main__":
    print(json.dumps(inspect(Path(sys.argv[1]).resolve(strict=True), sys.argv[2]),
                     allow_nan=False, sort_keys=True))
