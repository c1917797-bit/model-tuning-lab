"""S63. Reopen S60 A and S62 B on the evidence host, without a service.

Use python3 -B trace63.py "$D" after relay62 closes. The original S62
diagnostic exit is preserved (0 or 2), 1 indicates an incomplete review.
The fingerprints describe active writes across a whole batch. They cannot
identify a changed row or an internal cause of a numerical difference.
"""
from collections import Counter, defaultdict, namedtuple
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace as NS


S60 = "tw60-state.9idZHFgG"
S62 = "tw62-state.COqIN3Lw"
A = "tw60-c1a.XBCWi3SF"
B = "tw62-c1b.CU7LJwmD"
LAUNCH = "442d86f9f54d6ba2775bdc1e515af4469343bd0fd2d3c04a21e2f0ca6642832d"
ENTRY = "687af20c189a558f9671264aff584af48f26f86e5c959da88d464c68e1ae88d9"
ASCEND = ("/home/chicaihong/ascend/vllm-ascend030-runtime.ZmIQP1Jk/rootfs/"
          "vllm-workspace/vllm-ascend/vllm_ascend")
LIMITS = dict(formal=False, numerical_gate_passed=False, full_state_credit=False,
              causal_attribution=False, timing_authorized=False, batch_hashes_only=True,
              draft_model_state=False, graph_internals=False, request_level_cache_hashes=False)
Map = namedtuple("Map", "page slots sequence")
KINDS = ("ssm", "conv", "k", "v")
FOCUS = "request-20"
Q = 32768
BLOCK = 896


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def raw(path):
    need(path.is_file() and not path.is_symlink(), "invalid evidence file")
    return path.read_bytes()


def pin(path):
    return sha256(raw(path)).hexdigest()


def existing(path, body):
    need(raw(path) == body, "changed inventory or generated reader")


def terminal(d):
    stage, owner = d/S62, d.parent/B
    need(stage.resolve(strict=True) == stage and owner.resolve(strict=True) == owner
         and (d.parent/A).resolve(strict=True) == d.parent/A, "owner location")
    need(pin(stage/"launch.sha256") == LAUNCH and
         raw(stage/"relay62/identity").split() == [b"2151478", b"703106065"], "relay identity")
    status = raw(stage/"relay62/exit").strip()
    need(status in (b"0", b"2") and status == raw(stage/"audit-exit").strip(),
         "no audited terminal state")
    stat = raw(owner/"owner.procstat")
    need(stat.split()[0] == b"2152679" and stat.rsplit(b")", 1)[1].split()[19] == b"703140252"
         and raw(owner/"started_target_clock").strip() == b"2026-12-22T21:13:41Z"
         and raw(owner/"exit_code").strip() == raw(d.parent/A/"exit_code").strip() == b"0"
         and pin(owner/"Bobs/ENTRY_PLAN.json") == ENTRY, "MAIN identity")
    log = raw(stage/"relay62/log").splitlines()
    for path in (stage/"start", stage/"audit.json", stage/"evidence", owner/"SHA256SUMS"):
        need((pin(path)+"  "+path.name).encode() in log, "missing relay SHA")
    return int(status)


def reopen(d, status):
    dirs = [S62, S60, "tw42-free.HZhvNSCt", "tw47-proof.a1Rl7FRR", "tw19wd", "tw22paper"]
    sys.path[:0] = [str(d/v) for v in dirs]
    os.environ.setdefault("Q38_S62_ASCEND", ASCEND)
    import state62 as r
    s, f = r.s, r.f
    need(r.HOME == d/S62 and r.NATIVE == A and s.ROOT == d/S60
         and r.cache41.LENGTH == Q and r.depth62.BLOCK == BLOCK, "helper origin")
    f.check_list(r.HOME, r.HOME/"launch.sha256", full=False)

    # Replace each create-if-missing operation by a read-only comparison.
    materialize = r.private(s.materialize, once=existing)
    configure = r.private(s.configure, materialize=materialize)
    parent = NS(**dict(vars(s), pair=r.private(s.pair, configure=configure),
                       reopen=r.private(s.reopen, once=existing)))
    ctx, doc, a, left = r.private(r.plan, s=parent)(d/"pressure02")
    existing(r.HOME/"plan.json", r.encoded(doc))
    captured = {}

    def live(fn, **bindings):
        need(fn is f.observed, "unrecognized audit callback")
        observed = r.private(fn, **bindings)
        def read(*args):
            captured["b"] = observed(*args)
            return captured["b"]
        return read

    def audit_cache(path, arm):
        need(path == d.parent/B/"Bobs" and arm is captured["b"].arm, "detached cache")
        captured["right"] = r.cache41.audit(path, arm)
        return captured["right"]

    helpers = NS(**dict(vars(f), once=existing))
    reader = NS(**dict(vars(r.cache41), audit=audit_cache))
    repeat = r.private(r.audit, f=helpers, cache41=reader, private=live)
    report = repeat(ctx, doc, a, left, d.parent/B)
    existing(r.HOME/"audit.json", r.encoded(report))
    need(report["diagnostic_exit"] == status and report["owner"] == B
         and not any(report[k] for k in ("timing_authorized", "formal", "numerical_gate_passed")),
         "S62 verdict")
    names = {f.OBS.token_hash(row): name for row, name in zip(ctx.prompts, f.KEYS)}
    need(len(names) == 34 and f.KEYS[22] == FOCUS, "prompt identity")
    return r, a, captured["b"], left, captured["right"], report, names


def tables(root, cache, data):
    """Keep only bound page geometry, physical map equality and GDN slots."""
    summary = data["summary"]
    need(summary["owner"] == root.parent.name and summary["candidate"] is (root.name == "Bobs"),
         "cache owner")
    tables = []
    for rank, path in enumerate(cache._inventory(root/"q38_cache41", "rank")):
        body = raw(path)
        need(sha256(body).hexdigest() == summary["trace_sha256"][path.name], "cache SHA")
        head, *lines = body.splitlines()
        need(json.loads(head)["rank"] == rank and len(lines) == len(data["ranks"][rank]),
             "trace inventory")
        records = []
        for i, line in enumerate(lines):
            rec = json.loads(line, object_pairs_hook=cache._object)
            pt = data["ranks"][rank][i]
            need(rec["step"] == i+1 and rec["layout"] == pt.layout and
                 tuple(depth for _, depth in rec["sequence"]) == pt.depths, "trace geometry")
            records.append(Map(rec["page"], rec["slots"], [ids for ids, _ in rec["sequence"]]))
        tables.append(records)
    return tables


def _signature(side, i):
    return [(rank[i].layout, rank[i].mode, rank[i].depths, maps[i].page,
             tuple(map(len, maps[i].sequence))) for rank, maps in zip(side.ranks, side.maps)]


def common(a, b):
    """Draft inputs matter now. An output choice first affects the next forward."""
    n = min(len(a.layout), len(b.layout))
    for i in range(n):
        for unequal, kind in ((a.layout[i] != b.layout[i], "layout"),
                               (_signature(a, i) != _signature(b, i), "metadata"),
                               (a.drafts[i] != b.drafts[i], "draft")):
            if unequal:
                return i, dict(step=i+1, field=kind)
        if a.outputs[i] != b.outputs[i]:
            return i+1, dict(step=i+1, field="post_forward_event")
    return (n, None if len(a.layout) == len(b.layout) else dict(step=n+1, field="length"))


def differences(a, b, layers, size):
    """Order by step, then model layer, then cache41 channel order, then rank."""
    by_step = defaultdict(list)
    first, affected = {}, {k: set() for k in KINDS}
    counts = Counter()
    for i in range(size):
        pairs = [(x[i].states, y[i].states) for x, y in zip(a.ranks, b.ranks)]
        need(len(pairs) == 4 and all(len(x) == len(y) == 32*len(layers) for x, y in pairs),
             "cache width")
        if all(x == y for x, y in pairs):
            continue
        for j, (layer, kind) in enumerate(layers):
            span = slice(32*j, 32*(j+1))
            ranks = [r for r, (x, y) in enumerate(pairs) if x[span] != y[span]]
            if ranks:
                hit = dict(step=i+1, layer=layer, field=kind, ranks=ranks)
                by_step[i].append(hit)
                first.setdefault((layer, kind), hit)
                affected[kind].add(i)
                counts[kind] += len(ranks)
    return by_step, list(first.values()), {
        k: dict(changed_steps=len(affected[k]), changed_rank_layer_hashes=counts[k])
        for k in KINDS}


def side(view, data, maps, batches):
    out, drafts = batches(view.arm)
    layout = view.arm["layout"]
    need(len(data["ranks"]) == len(maps) == 4 and
         all(len(x) == len(layout) for x in [out, drafts, *data["ranks"], *maps]),
         "incomplete side")
    return NS(layout=layout, outputs=out, drafts=drafts, ranks=data["ranks"], maps=maps,
              events=view.arm["events"][22], focus=view.focus)


def spot(v, position):
    e, row = v.events[position-1], v.focus[position-1]
    frame = v.layout[e.step-1]
    _, start, q, _ = frame[e.slot]
    local = q-1 if e.role == "prefill" else int(e.role == "bonus")
    offset = sum(r[2] for r in frame[:e.slot])
    need((e.offset, e.start, e.length, row["position"], row["step"], row["slot"]) ==
         (offset, start, q, position, e.step, e.slot), "sampler focus")
    return dict(step=e.step, slot=e.slot, requests=len(frame), query_rows=sum(r[2] for r in frame),
                physical_query_row=offset+local, score_row=row["flat"],
                absolute_input=start+local, role=e.role, q=q, working_block=(start+q-1)//BLOCK)


def placement(a, b, names, size):
    """Compare by logical order. Physical cache slots may differ across owners."""
    focus, last, before = {}, None, {}
    mismatched_maps, mismatched_indices = 0, 0
    for i in range(size):
        for x, y in zip(a.maps, b.maps):
            mismatched_maps += x[i].slots != y[i].slots
            mismatched_indices += x[i].sequence != y[i].sequence
        for j, (key, _, _, _) in enumerate(a.layout[i]):
            if names[key] == FOCUS:
                focus[i] = j
                before[i] = last
                last = i
    return focus, before, dict(compared_rank_steps=4*size, mapping_hash_differences=mismatched_maps,
                               ssm_index_differences=mismatched_indices)


def details(a, b, names, i, j):
    frame = a.layout[i]
    key, p, q, _ = frame[j]
    pages = {x[i].page for x in a.maps+b.maps}
    need(len(pages) == 1, "TP page mismatch")
    page = next(iter(pages))
    return dict(request=names[key], slot=j, start=p, q=q, query_row=sum(r[2] for r in frame[:j]),
                working_block=(p+q-1)//BLOCK, kv_logical_pages=[p//page, (p+q-1)//page],
                page_size=page, depth=a.ranks[0][i].depths[j],
                matching_ssm_slot_ranks=[r for r in range(4)
                    if a.maps[r][i].sequence[j] == b.maps[r][i].sequence[j]])


def change_of_slot(v, i, j, prev, old_j):
    return [r for r in range(4) if v.maps[r][i].sequence[j][0] != v.maps[r][prev].sequence[old_j][0]]


def window_step(a, b, names, focus, before, changes, i):
    frame = a.layout[i]
    kinds = Counter(hit["field"] for hit in changes.get(i, []))
    row = dict(step=i+1, requests=len(frame), mode=a.ranks[0][i].mode,
               query_rows=sum(r[2] for r in frame), changed_layers_by_kind=dict(kinds),
               first=changes[i][0] if i in changes else None, focus=None)
    if i in focus:
        j = focus[i]
        info = details(a, b, names, i, j)
        info["emitted_positions"] = [p for p, event in enumerate(a.events, 1) if event.step == i+1]
        prev = before[i]
        if prev is not None:
            moved = [change_of_slot(v, i, j, prev, focus[prev]) for v in (a, b)]
            info.update(previous_write=prev+1, first_slot_change_ranks=moved)
        row["focus"] = info
    return row


def analyze(a, b, names, layers):
    size, stop = common(a, b)
    changes, firsts, channel_stats = differences(a, b, layers, size)
    focus, before, slots = placement(a, b, names, size)
    first = firsts[0] if firsts else None
    pivot = first["step"]-1 if first else size
    positions, centers = {}, {pivot} if first else set()
    for pos in (495, 506):
        x, y = spot(a, pos), spot(b, pos)
        same = x == y and x["step"] <= size
        item = dict(A=x, B=y, comparable=same)
        if same:
            at = x["step"]-1
            need(focus.get(at) == x["slot"], "wrong target")
            centers.add(at)
            if before[at] is not None:
                centers.add(before[at])
            item["same_sample"] = {k: a.focus[pos-1][k] == b.focus[pos-1][k]
                                   for k in ("hidden", "logits", "top", "draft", "choice")}
            item["first_cache_step_minus_sample_step"] = pivot-at if first else None
            # A matching request in a changed batch cannot identify the modified row.
            for group, kinds in (("GDN", ("ssm", "conv")), ("KV", ("k", "v"))):
                hits = [h for i in changes if i in focus and i <= at
                        for h in changes[i] if h["field"] in kinds]
                prior = [h for h in hits if h["step"] < at+1]
                item[group] = dict(prior_write_step=before[at]+1 if before[at] is not None else None,
                                   nearest_earlier_changed_batch=prior[-1] if prior else None,
                                   at_step=next((h for h in hits if h["step"] == at+1), None))
        positions[str(pos)] = item
    indices = sorted({i for center in centers for i in range(center-2, center+3) if 0 <= i < size})
    # Include every changed step, also when a later difference falls outside
    # the three sample windows or repeats a previously seen field.
    episodes = [window_step(a,b,names,focus,before,changes,i) for i in sorted(changes)]
    all_equal = stop is None and not firsts
    return dict(steps=[len(a.layout), len(b.layout)], comparable_steps=size, stopped_at=stop,
                active_hashes_equal_on_full_trajectory=all_equal,
                compared_hashes=size*4*len(layers), changed_steps=len(changes),
                changed_steps_with_focus=sum(i in focus for i in changes),
                first=first, first_per_layer_channel=firsts, kinds=channel_stats,
                changed_batches=episodes,
                before_first_or_prefix_end=dict(steps=pivot,
                    modes=dict(Counter(a.ranks[0][i].mode for i in range(pivot))),
                    request_counts=dict(Counter(str(len(a.layout[i])) for i in range(pivot)))),
                logical_rows_aligned_for_compared_steps=True, physical_maps=slots,
                first_batch=[details(a,b,names,pivot,j) for j in range(len(a.layout[pivot]))] if first else [],
                focus=FOCUS, positions=positions,
                window=[window_step(a,b,names,focus,before,changes,i) for i in indices])


def review(d):
    status = terminal(d)
    r, a, b, left, right, report, names = reopen(d, status)
    x = side(a, left, tables(d.parent/A/"Aobs", r.cache41, left), r.f.t.batches)
    y = side(b, right, tables(d.parent/B/"Bobs", r.cache41, right), r.f.t.batches)
    result = analyze(x, y, names, r.cache41.LAYERS)
    historical = report["first_by_layer"]
    first = result["first"]
    if first:
        need(historical and all(historical[k] == v for k, v in first.items()), "layer order")
    if result["stopped_at"] is None:
        raw_diff = report["raw_comparison"]["differences"]
        need(bool(first) == bool(historical) and
             all(result["kinds"][k]["changed_rank_layer_hashes"] == raw_diff.get(k, 0)
                 for k in KINDS), "S62 channel count")
    need(terminal(d) == status, "terminal drift")
    return dict(**LIMITS, stage="S63", owners=[A, B], complete=True, original_exit=status,
                original_first=historical, original_prior_exact=report["raw_comparison"]["prior_depth_exact"],
                depth_accounting=[report["plan"]["native_depth"]["ok"], report["depth"]["ok"]],
                units="steps and positions one-based, slots, layers, offsets and logical blocks zero-based",
                active_writes=result)


def main():
    try:
        need(len(sys.argv) == 2, "expected D")
        report = review(Path(sys.argv[1]).resolve(strict=True))
        text = json.dumps(report, sort_keys=True, allow_nan=False, separators=(",", ":"))
        need(not re.search("[0-9a-f]{64}", text), "unexpected private digest")
        print(text)
        return report["original_exit"]
    except Exception as exc:
        frames = []
        tb = exc.__traceback__
        while tb:
            frames.append([Path(tb.tb_frame.f_code.co_filename).name, tb.tb_lineno])
            tb = tb.tb_next
        print(json.dumps(dict(**LIMITS, complete=False, error=type(exc).__name__, frames=frames)))
        return 1


if __name__ == "__main__":
    sys.exit(main())
