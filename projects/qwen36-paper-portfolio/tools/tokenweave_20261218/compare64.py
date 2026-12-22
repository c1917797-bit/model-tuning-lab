"""S64. Reconcile selected post-forward target rows with audited Q32 arms.

Use after cache41.audit and depth62.audit. Keep audit's private fields on the
owner. Only summary and compare() are exportable. Physical mappings matter
within a run. Equal slot numbers across independent owners are not required.
"""
from collections import Counter, namedtuple
from hashlib import sha256
import json
from pathlib import Path
import re


Q = 32768
LAYERS = tuple((i, k) for i in range(64)
               for k in (("k", "v") if i % 4 == 3 else ("ssm", "conv")))
SIZE = {"ssm": 12*128*128*4, "conv": 2560*2, "k": 256*2, "v": 256*2}
NAMES = {f"request-{n:02}" for n in range(32)} | {"warmup-00", "warmup-01"}
HASH = re.compile("[0-9a-f]{64}")
Record = namedtuple("Record", "parts groups indices")
LIMITS = dict(active_target_writes_only=True, kernel_reads_observed=False,
              draft_model_state=False, full_state_credit=False, formal=False,
              timing_authorized=False, numerical_gate_passed=False)


def need(ok, msg):
    if not ok:
        raise ValueError("S64 " + msg)


def _unique(items):
    obj = dict(items)
    need(len(items) == len(obj), "duplicate key")
    return obj


def _load(line):
    need(line.endswith(b"\n"), "truncated record")
    return json.loads(line, object_pairs_hook=_unique)


def _inventory(folder):
    paths = [folder / f"rank-{r}.jsonl" for r in range(4)]
    need(folder.is_dir() and not folder.is_symlink() and set(folder.iterdir()) == set(paths)
         and all(p.is_file() and not p.is_symlink() for p in paths), "rank inventory")
    return paths


def _select(layout):
    selected, burst = [], False
    for i, frame in enumerate(layout):
        if burst and 1 < len(frame) < 32 and all(p >= Q and q in (1, 2)
                                                for _, p, q, _ in frame):
            selected.append(i)
        burst |= len(frame) == 32
    need(selected, "no selected post-burst decode steps")
    return selected


def _sampler(arm, names):
    # Equivalent pairing boundary to trace26.batches. Bind by prompt so HTTP
    # completion order cannot turn one request into another.
    layout = arm["layout"]
    need(len(names) == len(arm["events"]) == len(arm["rows"]) == 34
         and set(names.values()) == NAMES and all(HASH.fullmatch(k) for k in names),
         "request identities")
    out, drafts, decisions = ([{} for _ in layout] for _ in range(3))
    seen = set()
    for case, events in zip(arm["rows"], arm["events"]):
        need(len(case["ids"]) == len(events) == 512, "emission coverage")
        key = layout[events[0].step-1][events[0].slot][0]
        need(key in names and key not in seen, "emission identity")
        seen.add(key)
        for pos, (token, e) in enumerate(zip(case["ids"], events), 1):
            i, j = e.step-1, e.slot
            need(0 <= i < len(layout) and 0 <= j < len(layout[i]), "event location")
            prompt, p, q, count = layout[i][j]
            need(prompt == key and (p, q) == (e.start, e.length), "event layout")
            out[i].setdefault(key, []).append((token, e))
            if e.role == "bonus":
                need(j in decisions[i] and decisions[i][j][1] is True, "orphan bonus")
                continue
            need(j not in decisions[i] and ((count == 1 and type(e.accepted) is bool
                 and HASH.fullmatch(e.draft)) or
                 (count == 0 and e.accepted is None and e.draft is None)), "draft event")
            drafts[i][key] = e.draft
            decisions[i][j] = (pos, e.accepted)
    following, later = [{} for _ in layout], {}
    for i in reversed(range(len(layout))):
        frame = layout[i]
        need(len({r[0] for r in frame}) == len(frame) and
             set(decisions[i]) == {j for j, (_, p, q, _) in enumerate(frame) if p+q >= Q},
             "sampler request coverage")
        for j, (key, _, _, _) in enumerate(frame):
            need(key in names, "unknown request")
            following[i][j] = later.get(key)
            later[key] = (i, j)
    return dict(layout=layout, names=dict(names), outputs=out, drafts=drafts,
                decisions=decisions, following=following)


def _maps(raw, groups, frame):
    ids = raw["metadata_groups"]
    need(type(groups) is list and len(ids) == 64 and
         set(ids) == set(range(len(groups))) and groups[ids[0]] == raw["sequence"]
         and sha256(json.dumps(groups).encode()).hexdigest() == raw["slots"], "physical map")
    widths = [r[2] for r in frame]
    kinds = {}
    for layer, g in enumerate(ids):
        kv = layer % 4 == 3
        need(type(g) is int and kinds.setdefault(g, kv) == kv, "mixed map type")
    for g, group in enumerate(groups):
        need(type(group) is list, "slot list")
        if kinds[g]:
            need(len(group) == sum(widths) and all(type(v) is int and v >= 0 for v in group)
                 and len(set(group)) == len(group), "KV map")
        else:
            need(len(group) == len(frame), "GDN map length")
            slots = set()
            for (line, depth), (_, prior), width in zip(group, raw["sequence"], widths):
                need(type(depth) is int and depth == prior and type(line) is list
                     and len(line) == width and all(type(v) is int and v > 0 for v in line)
                     and not slots.intersection(line) and len(set(line)) == width, "GDN map")
                slots.update(line)
    return tuple(ids)


def _record(doc, header, raw, frame, point):
    expected = dict(header, schema=64, step=raw["step"], layout=raw["layout"],
                    mode=raw["mode"], replay=raw["replay"])
    need(set(doc) == set(expected) | {"rows", "states", "groups"}
         and all(type(doc[k]) is type(v) and doc[k] == v for k, v in expected.items()),
         "row header or step")
    ids = _maps(raw, doc["groups"], frame)
    states, parts = doc["states"], doc["rows"]
    need(type(parts) is type(states) is list and states == raw["states"]
         and len(parts) == len(states) == len(LAYERS) and len(point.states) == 32*len(LAYERS),
         "state binding")
    width = sum(r[2] for r in frame)
    channels = []
    for c, ((layer, kind, size, digest), rows) in enumerate(zip(states, parts)):
        n = width + (2*len(frame) if kind == "conv" else 0)
        need(type(layer) is int and (layer, kind) == LAYERS[c] and type(size) is int
             and size == n*SIZE[kind] and digest == point.states[c*32:(c+1)*32].hex()
             and type(rows) is list and len(rows) == n and all(HASH.fullmatch(v) for v in rows),
             "state digest, active size or row count")
        channels.append(bytes.fromhex("".join(rows)))
    return Record(channels, doc["groups"], ids)


def _audit(root, arm, data, names):
    result = _sampler(arm, names)
    layout = result["layout"]
    selected = _select(layout)
    summary, ranks = data["summary"], data["ranks"]
    need(root.name in ("Aobs", "Bobs") and not root.is_symlink()
         and root.parent.name == summary["owner"] == arm["summary"]["owner"]
         and summary["candidate"] is (root.name == "Bobs") and HASH.fullmatch(summary["source"])
         and len(ranks) == summary["ranks"] == 4 and len(layout) == summary["steps"]
         and all(len(r) == len(layout) for r in ranks), "source or owner")
    checks = _inventory(root / "q38_cache41")
    paths = _inventory(root / "q38_row64")
    need(set(summary["trace_sha256"]) == {p.name for p in checks}, "cache inventory")
    records, geometry, pins = [], [], {}
    signatures = [sha256(json.dumps([r[:3] for r in frame], separators=(",", ":")).encode())
                  .hexdigest() for frame in layout]
    pick = set(selected)
    for r, (base, path) in enumerate(zip(checks, paths)):
        rank_rows, meta = {}, []
        proof, checksum = sha256(), sha256()
        with base.open("rb") as f, path.open("rb") as g:
            first = f.readline()
            proof.update(first)
            head = _load(first)
            expected = dict(schema=41, source=summary["source"], length=Q, rank=r,
                            logical=r, physical=r+2, pid=head["pid"], candidate=summary["candidate"])
            need(type(head["pid"]) is int and head["pid"] > 0 and head == expected
                 and all(type(head[k]) is type(v) for k, v in expected.items()), "cache header")
            for i, frame in enumerate(layout):
                line = f.readline()
                proof.update(line)
                raw = _load(line)
                pt = ranks[r][i]
                widths = tuple(len(ls) for ls, _ in raw["sequence"])
                need(raw["step"] == i+1 and raw["layout"] == signatures[i] == pt.layout
                     and pt.mode == raw["mode"] and
                     (pt.mode, raw["replay"]) in (("NONE", 0), ("FULL", 1))
                     and tuple(d for _, d in raw["sequence"]) == pt.depths
                     and widths == tuple(q if p >= Q else 1 for _, p, q, _ in frame),
                     "reopened cache geometry")
                meta.append((pt.mode, pt.depths, raw["page"], widths))
                if i in pick:
                    line = g.readline()
                    checksum.update(line)
                    rank_rows[i] = _record(_load(line), head, raw, frame, pt)
            need(not f.read(1) and not g.read(1) and
                 proof.hexdigest() == summary["trace_sha256"][base.name], "trace length or SHA")
        pins[path.name] = checksum.hexdigest()
        records.append(rank_rows)
        geometry.append(meta)
    totals = Counter()
    for i in selected:
        tokens = sum(row[2] for row in layout[i])
        for kind, n in (("k", 16), ("v", 16), ("ssm", 48), ("conv", 48)):
            totals[kind] += 4*n*(tokens + (2*len(layout[i]) if kind == "conv" else 0))
    result.update(records=records, geometry=geometry, ranks=ranks, selected=selected,
                  owner=summary["owner"], source=summary["source"], candidate=summary["candidate"])
    result["summary"] = dict(**LIMITS, steps=len(layout), selected_steps=len(selected),
                             first=selected[0]+1, last=selected[-1]+1, ranks=4,
                             channels=len(LAYERS), row_counts=dict(totals), trace_sha256=pins)
    return result


def audit(root, arm, data, names):
    try:
        return _audit(Path(root), arm, data, names)
    except (OSError, KeyError, TypeError, IndexError, AttributeError) as exc:
        raise ValueError("invalid S64 evidence") from exc


def _common(a, b):
    n = min(len(a["layout"]), len(b["layout"]))
    for i in range(n):
        for field in ("layout", "drafts"):
            if a[field][i] != b[field][i]:
                return i, dict(step=i+1, field=field)
        if any(x[i] != y[i] for x, y in zip(a["geometry"], b["geometry"])):
            return i, dict(step=i+1, field="metadata")
        if a["outputs"][i] != b["outputs"][i]:
            return i+1, dict(step=i+1, field="post_forward_event")
    return n, (None if len(a["layout"]) == len(b["layout"]) else dict(step=n+1, field="length"))


def _span(frame, kind):
    for j, (_, _, q, _) in enumerate(frame):
        for k in range(-2 if kind == "conv" else 0, q):
            yield j, k


def _hash_at(rec, c, at):
    return rec.parts[c][32*at:32*(at+1)]


def _next(s, i, r, c, j, k, row, end):
    """Report metadata predictions and post-update carry. Never claim kernel reads."""
    layer, kind = LAYERS[c]
    _, p, q, _ = s["layout"][i][j]
    _, accepted = s["decisions"][i][j]
    emitted = 1 + int(accepted is True)
    nxt = s["following"][i][j]
    d = dict(accepted=accepted, next_step=None, state_expected=None, read_observed=None)
    if nxt is None:
        return dict(d, status="request_finished")
    t, u = nxt
    frame = s["layout"][t]
    _, start, width, _ = frame[u]
    depth = s["ranks"][r][t].depths[u]
    d.update(next_step=t+1, next_slot=u, next_paired=t < end, next_depth=depth,
             cursor_delta=start-p)
    if start-p != emitted:
        return dict(d, status="cursor_mismatch")
    # Expected history refers to the previous input rows in the next update.
    # A sampled bonus is not an input row in the previous update.
    d["state_expected"] = (k == emitted-1 if kind == "ssm" else
                           emitted-2 <= k < emitted if kind == "conv" else k < emitted)
    rank = s["records"][r]
    if t not in rank or t != i+1:
        return dict(d, status="no_adjacent_mapping")
    old, new = rank[i], rank[t]
    before = old.groups[old.indices[layer]]
    after = new.groups[new.indices[layer]]
    if kind in ("k", "v"):
        d.update(next_write_reuses_kv_slot=before[row] in after)
        return dict(d, status="kv_writes_only")
    ids, _ = before[j]
    later, prior = after[u]
    d["same_base"] = ids[0] == later[0]
    if kind == "conv" and d["state_expected"]:
        # For rows carried into the next post-write history, check both
        # fingerprints, even if a block boundary forced a physical move.
        idx = sum(2+v[2] for v in frame[:u]) + 2 + k - emitted
        d["next_history_equal"] = _hash_at(old, c, row) == _hash_at(new, c, idx)
    if ids[0] != later[0] or prior != emitted:
        return dict(d, status="slot_move_or_depth_change")
    if kind == "ssm":
        if prior > len(later):
            return dict(d, status="next_source_outside_active_map")
        d["matches_next_depth_slot"] = ids[k] == later[prior-1]
    return dict(d, status="metadata_only")


def _hit(a, b, i, r, c, j, k, row, end):
    layer, kind = LAYERS[c]
    frame = a["layout"][i]
    prompt, p, q, _ = frame[j]
    local = k+2 if kind == "conv" else k
    first = local*SIZE[kind]
    pos = a["decisions"][i][j][0]
    return dict(step=i+1, rank=r, layer=layer, field=kind, request=a["names"][prompt],
                slot=j, q=q, batch_channel_row=row, request_channel_row=local,
                role="history" if k < 0 else "current" if k == 0 else "draft",
                absolute_input=p+k, request_byte_range=[first, first+SIZE[kind]],
                query_row=None if k < 0 else sum(x[2] for x in frame[:j])+k,
                first_output_position=pos,
                A=_next(a, i, r, c, j, k, row, end),
                B=_next(b, i, r, c, j, k, row, end))


def compare(left, right):
    a, b = left, right
    need(a["owner"] != b["owner"] and not a["candidate"] and b["candidate"]
         and a["source"] == b["source"] and a["names"] == b["names"], "independent paired arms")
    end, stop = _common(a, b)
    for side in (a, b):
        need(len(side["records"]) == 4 and side["selected"] == _select(side["layout"])
             and all(list(rank) == side["selected"] for rank in side["records"]),
             "row coverage drift")
    selected = [i for i in a["selected"] if i < end]
    need(selected == [i for i in b["selected"] if i < end], "paired selection")
    first = None
    by_step, by_request, by_field = {}, {}, {}
    counts, decisions, persistence = Counter(), Counter(), Counter()
    channels = total = 0
    for i in selected:
        frame = a["layout"][i]
        for c, (layer, kind) in enumerate(LAYERS):
            span = list(_span(frame, kind))
            total += 4*len(span)
            for r in range(4):
                x, y = (side["records"][r][i].parts[c] for side in (a, b))
                h, g = (side["ranks"][r][i].states[32*c:32*(c+1)] for side in (a, b))
                need(len(x) == len(y) == 32*len(span) and (x == y) == (h == g),
                     "inconsistent row and whole-channel equality")
                if x == y:
                    continue
                channels += 1
                for n, (j, k) in enumerate(span):
                    if x[32*n:32*(n+1)] == y[32*n:32*(n+1)]:
                        continue
                    hit = _hit(a, b, i, r, c, j, k, n, end)
                    first = first or hit
                    by_step.setdefault(i, hit)
                    by_request.setdefault(hit["request"], hit)
                    by_field.setdefault(kind, hit)
                    counts[kind+"_"+hit["role"]] += 1
                    for label in ("A", "B"):
                        event = hit[label]
                        decisions[f"{label}_accepted_{event['accepted']}"] += 1
                        persistence[f"{label}_expected_{event['state_expected']}"] += 1
                        if "next_history_equal" in event:
                            persistence[f"{label}_next_history_equal_{event['next_history_equal']}"] += 1
    unpaired = [len(side["selected"])-len(selected) for side in (a, b)]
    unselected = set(range(end)).difference(selected)
    outside = sum(any(x[i].states != y[i].states for x, y in zip(a["ranks"], b["ranks"]))
                  for i in unselected)
    exact = bool(selected and not any(unpaired) and not channels and stop is None and not outside)
    return dict(**LIMITS, exact=exact, prefix_steps=end, stop=stop, paired_steps=len(selected),
                unpaired_selected_steps=unpaired, changed_unselected_steps=outside,
                paired_rows=total, changed_rows=sum(counts.values()), changed_channels=channels,
                changed_by_role=dict(counts), acceptance_over_changed_rows=dict(decisions),
                next_over_changed_rows=dict(persistence), first=first,
                first_by_step=list(by_step.values()), first_by_request=list(by_request.values()),
                first_by_field=by_field,
                units="Steps and output positions one-based. Other indices zero-based. "
                      "Byte ranges are request-relative active spans [start,end), not changed byte counts.",
                when_not_observed="No input read probe. Expected selection follows sampler depth. "
                                  "Conv carry compares post-write history only.")
