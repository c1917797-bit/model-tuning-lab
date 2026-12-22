"""S69. Reconcile one actual FIA at each of L3 and L11 on Q32 tail batches.

Use after cache41.audit and compare64.audit on each original owner. Only
audit()['summary'] and compare() are exportable. The observed tensors are
pre-call snapshots and returned rows, not a proof of every device read,
kernel dependency, or a cause of a subsequent state/score divergence.
"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import compare64 as row


LAYERS = (3, 11)
WIDTHS = (2,)*12 + (1,)
CUMULATIVE = list(range(2, 25, 2)) + [25]
VERSIONED = ("query", "key", "value", "mask", "table")
LIMITS = dict(formal=False, timing_authorized=False, numerical_gate_passed=False,
              causal_attribution=False, all_dependencies_observed=False,
              kernel_reads_observed=False, full_state_credit=False, draft_model_state=False,
              scope="Q32 NONE, 13 requests, 25 rows, L3/L11, visible FIA boundaries only")


def need(ok, reason):
    if not ok:
        raise ValueError("S69 " + reason)


def digest(x):
    return type(x) is str and row.HASH.fullmatch(x) is not None


def fields(obj, expected, extra, reason):
    need(type(obj) is dict and set(obj) == set(expected) | set(extra) and
         all(type(obj[k]) is type(v) and obj[k] == v for k, v in expected.items()), reason)


def seal(path, expected):
    h = sha256()
    with path.open("rb") as stream:
        first = stream.readline()
        h.update(first)
        for block in iter(lambda: stream.read(1024*1024), b""):
            h.update(block)
    need(h.hexdigest() == expected, "parent file changed")
    return first


def targets(rows):
    selected = []
    ranks = rows["ranks"]
    need(len(ranks) == len(rows["records"]) == len(rows["geometry"]) == 4 and
         all(len(r) == len(rows["layout"]) for r in ranks + rows["geometry"]), "rank depth")
    for i, frame in enumerate(rows["layout"]):
        if tuple(x[2] for x in frame) != WIDTHS or not all(row.Q <= p < row.Q+511
                for _, p, _, _ in frame):
            continue
        modes = {r[i].mode for r in ranks}
        need(modes in ({"NONE"}, {"FULL"}), "inconsistent dispatch")
        if modes == {"FULL"}:
            continue
        need(i in rows["selected"] and all(type(p) is type(q) is type(n) is int and n == q-1
             and rows["names"][key].startswith("request-") for key, p, q, n in frame),
             "missing S64 batch or wrong MTP geometry")
        sig = sha256(json.dumps([x[:3] for x in frame], separators=(",", ":")).encode()).hexdigest()
        for r, rank in enumerate(ranks):
            pt = rank[i]
            need(i in rows["records"][r] and pt.layout == sig and len(pt.depths) == 13 and
                 rows["geometry"][r][i] == ("NONE", pt.depths, 128, WIDTHS), "batch layout")
        selected.append(i)
    need(selected, "no audited 13-request 25-row NONE batch")
    return selected


def validate_call(c, layer, frame, record, missing):
    lengths = [start+q for _, start, q, _ in frame]
    expected = dict(layer=layer, score_calls=1, same_stream=True, operands_bound=True,
                    returned_original=True, input_layout="TND", sparse_mode=3, num_heads=6,
                    num_key_value_heads=1, block_size=128, scale=0.0625,
                    actual_seq_lengths=CUMULATIVE, actual_seq_lengths_kv=lengths,
                    mask_shape=[2048, 2048])
    fields(c, expected, ("mask", "mask_dtype", "table_dtype", "table_shape", "versions", "slots"),
           "FIA signature")
    shape = c["table_shape"]
    need(digest(c["mask"]) and c["mask_dtype"] in ("torch.bool", "torch.int8", "torch.uint8")
         and c["table_dtype"] in ("torch.int32", "torch.int64") and type(shape) is list
         and len(shape) == 2 and all(type(x) is int for x in
             shape + c["mask_shape"] + c["actual_seq_lengths"] + c["actual_seq_lengths_kv"])
         and shape[0] >= 13 and shape[1] >= (max(lengths)+127)//128, "mask or block table")
    versions = c["versions"]
    need(type(versions) is list and len(versions) == 3 and
         all(type(v) is list and len(v) == 5 and all(x is None or
             type(x) is int and x >= 0 for x in v) for v in versions) and
         versions[0] == versions[1] == versions[2], "operand version drift")
    missing.update(k for k, x in zip(VERSIONED, versions[0]) if x is None)
    slots = c["slots"]
    need(type(slots) is list and len(slots) == 13, "slot inventory")
    for j, (s, width, n) in enumerate(zip(slots, WIDTHS, lengths)):
        first = 2*j
        fields(s, dict(slot=j, first=first, width=width, n=n),
               ("table", "key", "value", "query", "score"), "slot geometry")
        need(digest(s["table"]) and all(type(s[k]) is list and len(s[k]) == width and
             all(digest(x) for x in s[k]) for k in ("query", "score")), "Q, score or table digest")
        for field in ("key", "value"):
            v = s[field]
            channel = row.LAYERS.index((layer, field[0]))
            need(type(v) is dict and set(v) == {"history", "target", "draft"} and
                 digest(v["history"]) and (width == 2 or v["draft"] is None) and
                 len(record.parts[channel]) == 25*32, "KV history or row count")
            for k, part in enumerate(("target", "draft")[:width]):
                need(digest(v[part]) and bytes.fromhex(v[part]) == row._hash_at(
                     record, channel, first+k), "FIA and S64 KV row mismatch")


def _audit(root, arm, cache, rows):
    summary = cache["summary"]
    role = root.name
    need(root.is_dir() and not root.is_symlink() and role in ("Aobs", "Bobs") and
         root.parent.name == summary["owner"] == rows["owner"] == arm["summary"]["owner"]
         and summary["candidate"] is rows["candidate"] is (role == "Bobs")
         and digest(rows["source"]) and rows["source"] == summary["source"]
         and cache["ranks"] == rows["ranks"] and summary["ranks"] == 4 and
         summary["steps"] == len(arm["layout"]) and rows["selected"] == row._select(arm["layout"]),
         "arm, owner or cache")
    sampler = row._sampler(arm, rows["names"])
    need(all(sampler[k] == rows[k] for k in sampler), "sampler or prefix")
    selected = targets(rows)
    paths = row._inventory(root/"q38_tap69")
    cache_paths = row._inventory(root/"q38_cache41")
    row_paths = row._inventory(root/"q38_row64")
    batches, pins, pids, missing = [], {}, set(), Counter()
    for r, path in enumerate(paths):
        head = row._load(seal(cache_paths[r], summary["trace_sha256"][path.name]))
        seal(row_paths[r], rows["summary"]["trace_sha256"][path.name])
        pid = head["pid"]
        fields(head, dict(schema=41, rank=r, source=rows["source"], length=row.Q, logical=r,
                          physical=r+2, pid=pid, candidate=rows["candidate"]), (), "cache header")
        need(type(pid) is int and pid > 0 and pid not in pids, "worker pid")
        pids.add(pid)
        active = {}
        h = sha256()
        with path.open("rb") as reader:
            for i in selected:
                line = reader.readline()
                h.update(line)
                doc = row._load(line)
                fields(doc, dict(head, schema=69, step=i+1, layout=rows["ranks"][r][i].layout,
                                 mode="NONE", replay=0), ("calls",), "tap header or step")
                calls = doc["calls"]
                need(type(calls) is list and len(calls) == 2, "layer inventory")
                for c, layer in zip(calls, LAYERS):
                    validate_call(c, layer, rows["layout"][i], rows["records"][r][i], missing)
                active[i] = calls
            need(not reader.read(1), "extra tap rows")
        pins[path.name] = h.hexdigest()
        batches.append(active)
    n = len(selected)*4*len(LAYERS)
    histories = 8*sum(p for i in selected for _, p, _, _ in rows["layout"][i])
    summary = dict(**LIMITS, trace_sha256=pins, selected_steps=len(selected),
                   steps=[i+1 for i in selected], ranks=4, layers=list(LAYERS), calls=n,
                   queries=n*25, scores=n*25, slot_masks_or_tables=dict(masks=n, tables=n*13),
                   history_rows_per_kv=histories, history_spans_per_kv=n*13,
                   active_rows_matched_to_postwrite_per_kv=n*25,
                   unreadable_versions=dict(missing), all_versions_readable=not missing)
    return dict(summary=summary, rows=rows, selected=selected, batches=batches,
                seal=_bound(batches))


def audit(root, arm, cache, rows):
    try:
        return _audit(Path(root), arm, cache, rows)
    except (OSError, KeyError, TypeError, IndexError, AttributeError) as exc:
        raise ValueError("invalid S69 evidence") from exc


def _bound(batches):
    return sha256(json.dumps(batches, sort_keys=True, allow_nan=False).encode()).digest()


def _changes(x, y):
    """Separate logical input changes from physical table placement."""
    inputs, tables, outputs = [], [], []
    for field in ("mask", "mask_dtype", "table_dtype", "table_shape"):
        if x[field] != y[field]:
            (tables if field.startswith("table") else inputs).append((field, None, None))
    for j, (a, b) in enumerate(zip(x["slots"], y["slots"])):
        if a["table"] != b["table"]:
            tables.append(("table", j, None))
        for kind in ("key", "value"):
            for name, k in (("history", None), ("target", 0), ("draft", 1)):
                if a[kind][name] != b[kind][name]:
                    inputs.append((kind+"_"+name, j, k))
        for key, group in (("query", inputs), ("score", outputs)):
            for k, (p, q) in enumerate(zip(a[key], b[key])):
                if p != q:
                    group.append((key, j, k))
    return inputs, tables, outputs


def _describe(rows, i, layer, rank, event):
    field, j, k = event
    rec = dict(step=i+1, layer=layer, rank=rank, field=field, slot=j)
    if j is not None:
        key, start, width, _ = rows["layout"][i][j]
        pos, accepted = rows["decisions"][i][j]
        rec.update(request=rows["names"][key], start=start, width=width,
                   first_output_position=pos, draft_accepted_A=accepted)
        if k is not None:
            rec.update(query_row=2*j+k, absolute_input=start+k,
                       role="draft" if k else "target")
    return rec


def compare(left, right):
    a, b = left["rows"], right["rows"]
    need(a["owner"] != b["owner"] and a["candidate"] is False and b["candidate"] is True
         and a["source"] == b["source"] and a["names"] == b["names"], "independent arms")
    for side in (left, right):
        need(side["selected"] == targets(side["rows"]) and len(side["batches"]) == 4 and
             all(list(r) == side["selected"] for r in side["batches"]) and
             _bound(side["batches"]) == side["seal"], "tap coverage drift")
    # Changed drafts and scheduling invalidate the current forward. An
    # emission mismatch invalidates the following forward, not this one.
    end, stop = row._common(a, b)
    selected = [i for i in left["selected"] if i < end]
    need(selected == [i for i in right["selected"] if i < end], "paired selection")
    unpaired = [len(side["selected"]) - len(selected) for side in (left, right)]
    by_step, first, changes = [], {}, Counter()
    for i in selected:
        report = dict(step=i+1, layers=[], focus=None)
        for j, (key, p, q, _) in enumerate(a["layout"][i]):
            if a["names"][key] == "request-20":
                report["focus"] = dict(request="request-20", slot=j, start=p, width=q,
                    first_output_position=a["decisions"][i][j][0], first_row=2*j)
        for l, layer in enumerate(LAYERS):
            stats, sample = Counter(), {}
            for r in range(4):
                x, y = [s["batches"][r][i][l] for s in (left, right)]
                inp, table, score = _changes(x, y)
                readable = None not in x["versions"][0]+y["versions"][0]
                stats["calls"] += 1
                stats["calls_with_unavailable_version"] += int(not readable)
                stats["same_logical_input_calls"] += int(not inp)
                stats["same_table_calls"] += int(not table)
                stats["same_score_calls"] += int(not score)
                stats["changed_scores"] += len(score)
                stats["changed_scores_same_logical_inputs"] += len(score) if not inp else 0
                stats["changed_scores_same_visible_inputs"] += len(score) if not inp and not table else 0
                for kind, group in (("input", inp), ("table", table), ("score", score)):
                    if not group:
                        continue
                    changes.update(e[0] for e in group)
                    hit = _describe(a, i, layer, r, group[0])
                    hit.update(same_logical_inputs=not inp, same_table=not table,
                               versions_readable=readable)
                    sample.setdefault(kind, hit)
                    first.setdefault(kind, hit)
                    if kind == "score" and not inp and not table:
                        first.setdefault("score_same_visible_inputs", hit)
            report["layers"].append(dict(layer=layer, first=sample, **stats))
        by_step.append(report)
    readable = all(s["summary"]["all_versions_readable"] for s in (left, right))
    complete = bool(selected and stop is None and not any(unpaired))
    return dict(**LIMITS, prefix_steps=end, stop=stop, paired_steps=len(selected),
                comparable=bool(selected), unpaired_selected_steps=unpaired,
                compared_calls=8*len(selected), compared_scores=200*len(selected),
                full_pair_coverage=complete, all_versions_readable=readable,
                exact=complete and not changes and readable, changed_by_field=dict(changes),
                first=first, by_step=by_step,
                units="Steps and output positions one-based. Other indices zero-based. "
                      "History uses one digest per active prefix per operand and slot. "
                      "Physical page tables are compared separately from logical content.")
