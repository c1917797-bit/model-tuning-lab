"""S71. Localize the two observed FIA boundaries without running inference.

Inputs are read69.audit results, freshly obtained by the original owner-side
reader. Never serialize those objects. Only the return of compare is public.
Changing or missing runtime counters cannot be repaired by this analysis.
"""
from collections import Counter
import json
import re

import compare64 as row
import read69 as tap


FOCUS = "request-20"
TAGS = ("target", "draft")


def need(ok, reason):
    if not ok:
        raise ValueError("S71 " + reason)


def validate(side):
    rows = side["rows"]
    need(set(rows["names"].values()) == row.NAMES and len(rows["names"]) == 34,
         "unexpected request set")
    missed = Counter()
    for rank, worker in enumerate(side["batches"]):
        for i, calls in worker.items():
            need(len(calls) == len(tap.LAYERS), "missing layer")
            for layer, call in zip(tap.LAYERS, calls):
                tap.validate_call(call, layer, rows["layout"][i], rows["records"][rank][i], missed)
    summary = side["summary"]
    need(summary["unreadable_versions"] == dict(missed)
         and summary["all_versions_readable"] is (not missed)
         and summary["calls"] == 8*len(side["selected"])
         and summary["steps"] == [i+1 for i in side["selected"]], "tap receipt")
    return dict(missed)


def identify(a, b, i):
    frame = a["layout"][i]
    slots = [j for j, (key, _, _, _) in enumerate(frame) if a["names"][key] == FOCUS]
    need(len(slots) <= 1, "duplicate focus")
    if not slots:
        return None
    j, = slots
    _, p, q, _ = frame[j]
    pa, aa = a["decisions"][i][j]
    pb, ab = b["decisions"][i][j]
    need(pa == pb and type(pa) is int and 1 <= pa <= 512 and
         all(type(x) is bool if q == 2 else x is None for x in (aa, ab)), "focus events")
    return dict(request=FOCUS, slot=j, start=p, width=q, target_row=2*j,
                draft_row=2*j+1 if q == 2 else None,
                matches_22_23=(j == 11 and q == 2), first_output_position=pa,
                draft_accepted=[aa, ab])


def writes(a, b, i, layer, rank, focus):
    """Report changed logical slots by active post-forward channel and role."""
    x, y = (s["records"][rank][i] for s in (a, b))
    frame = a["layout"][i]
    changed = {}
    for kind in (("k", "v") if layer % 4 == 3 else ("ssm", "conv")):
        c = row.LAYERS.index((layer, kind))
        if x.parts[c] == y.parts[c]:
            continue
        for n, (j, k) in enumerate(row._span(frame, kind)):
            if row._hash_at(x, c, n) != row._hash_at(y, c, n):
                tag = TAGS[k] if k >= 0 else "history_"+str(-k)
                changed.setdefault(kind+"_"+tag, []).append(j)
    return dict(layer=layer, changed_slots=changed,
                focus_fields=sorted(k for k, slots in changed.items()
                                    if focus and focus["slot"] in slots),
                other_slots=sorted({j for slots in changed.values() for j in slots
                                    if not focus or j != focus["slot"]}))


def rank_view(left, right, i, l, r, focus):
    layer = tap.LAYERS[l]
    a, b = left["rows"], right["rows"]
    x, y = [s["batches"][r][i][l] for s in (left, right)]
    inputs, tables, outputs = tap._changes(x, y)
    changes = {}
    global_changes = []
    for field, j, k in inputs + tables:
        if j is None:
            global_changes.append(field)
        else:
            name = field if field != "query" else "query_"+TAGS[k]
            changes.setdefault(name, []).append(j)
    matching = not inputs and not tables
    score_rows = [2*j+k for _, j, k in outputs]
    scores = dict(target=None, draft=None, other_rows=[])
    if focus:
        for tag in TAGS:
            n = focus[tag+"_row"]
            if n is not None:
                scores[tag] = n in score_rows
    scores["other_rows"] = [n for n in score_rows if not focus or n//2 != focus["slot"]]
    kv = writes(a, b, i, layer, r, focus)
    key_map = {name+"_"+tag: name[0]+"_"+tag for name in ("key", "value") for tag in TAGS}
    need({key_map[k]: v for k, v in changes.items() if k in key_map} == kv["changed_slots"],
         "KV pre-call and post-write mismatch")
    missing = [[k for k, v in zip(tap.VERSIONED, z["versions"][0]) if v is None] for z in (x, y)]
    return dict(rank=r, physical=2+r, unreadable_versions=missing,
                logical_inputs_equal=not inputs, table_equal=not tables,
                all_13_visible_inputs_equal=matching, global_changes=global_changes,
                input_slot_changes=changes, score_rows_changed=score_rows,
                focus_score_changed=scores, same_layer_kv=kv,
                next_gdn=writes(a, b, i, layer+1, r, focus))


def layer_view(left, right, i, l, focus):
    layer = tap.LAYERS[l]
    ranks = [rank_view(left, right, i, l, r, focus) for r in range(4)]
    logical = all(x["logical_inputs_equal"] for x in ranks)
    tables = all(x["table_equal"] for x in ranks)
    scores = [x["rank"] for x in ranks if x["score_rows_changed"]]
    target = [x["rank"] for x in ranks if x["focus_score_changed"]["target"]]
    draft = [x["rank"] for x in ranks if x["focus_score_changed"]["draft"]]
    next_writes = [x["rank"] for x in ranks if x["next_gdn"]["changed_slots"]]
    if not logical:
        branch = "check_logical_input_producers"
    elif not tables:
        branch = "check_physical_table_and_page_layout"
    elif target:
        branch = "check_target_fia_return_and_dependencies"
    elif draft:
        branch = ("check_rejected_draft_separately_and_trace_target_consumer"
                  if focus["draft_accepted"] == [False, False] else "check_draft_fia_return")
    elif scores:
        branch = "check_other_slot_scores"
    elif next_writes:
        branch = "check_attention_gate_o_reductions_and_gdn_entry"
    else:
        branch = "no_visible_change"
    return dict(layer=layer, ranks=ranks, next_action=branch, logical_inputs_equal=logical,
                all_tables_equal=tables, all_ranks_visible_inputs_equal=logical and tables,
                changed_score_ranks=scores, changed_target_ranks=target, changed_draft_ranks=draft,
                next_layer_changed_ranks=next_writes)


def first_write(a, b, i, focus):
    """First by model layer, channel, rank, then active row. Not device time."""
    any_row = own = None
    frame = a["layout"][i]
    for c, (layer, kind) in enumerate(row.LAYERS):
        for r in range(4):
            x, y = (s["records"][r][i] for s in (a, b))
            if x.parts[c] == y.parts[c]:
                continue
            for n, (j, k) in enumerate(row._span(frame, kind)):
                if row._hash_at(x, c, n) == row._hash_at(y, c, n):
                    continue
                key, start, _, _ = frame[j]
                event = dict(step=i+1, layer=layer, field=kind, rank=r, request=a["names"][key],
                             slot=j, role=TAGS[k] if k >= 0 else "history", absolute_input=start+k,
                             query_row=2*j+k if k >= 0 else None)
                any_row = any_row or event
                if focus and j == focus["slot"]:
                    own = event
                if not focus or own:
                    return any_row, own
    return any_row, own


def classify(layers, first):
    # A later visible split cannot explain a divergence already present
    # upstream. Examination order is a triage choice, not causal evidence.
    for view in layers:
        if first and first["layer"] < view["layer"]:
            return "trace_earlier_active_write", first["layer"]
        if view["next_action"] != "no_visible_change":
            return view["next_action"], view["layer"]
    if first:
        return "trace_later_active_write", first["layer"]
    return "no_visible_change", None


def compare(left, right):
    """Revalidate both readers. Only examine paired forwards before the cut."""
    taps = tap.compare(left, right)
    a, b = left["rows"], right["rows"]
    states = row.compare(a, b)
    missing = [validate(s) for s in (left, right)]
    need((taps["prefix_steps"], taps["stop"]) == (states["prefix_steps"], states["stop"]),
         "prefix drift")
    first = {e["step"]: e for e in states["first_by_step"]}
    by_step = []
    for i in left["selected"]:
        if i >= taps["prefix_steps"]:
            continue
        focus = identify(a, b, i)
        layers = [layer_view(left, right, i, l, focus) for l in range(2)]
        earliest, own = first_write(a, b, i, focus)
        old = first.get(i+1)
        need((earliest is None) == (old is None) and (not old or
             all(earliest[k] == old[k] for k in ("layer", "field", "rank", "slot", "query_row"))),
             "S64 first write")
        action, at = classify(layers, earliest)
        by_step.append(dict(step=i+1, focus=focus, layers=layers, first_active_write=earliest,
                            first_focus_write=own, next_action=action, inspect_layer=at))
    need(len(by_step) == taps["paired_steps"], "paired steps")
    priority = next((p for p in by_step if p["focus"] and p["next_action"] != "no_visible_change"), None)
    if priority:
        action = priority["next_action"]
    elif not by_step:
        action = "no_comparable_forward"
    elif not any(p["focus"] for p in by_step):
        action = "focus_not_in_comparable_batch"
    elif not taps["full_pair_coverage"]:
        action = "check_trajectory_boundary"
    elif not states["exact"]:
        action = "check_unobserved_steps"
    elif any(missing):
        action = "retain_unreadable_version_failure"
    else:
        action = "no_visible_change"
    doc = dict(**tap.LIMITS, stage="S71", focus_request=FOCUS, prefix_steps=taps["prefix_steps"],
               stop=taps["stop"], paired_steps=len(by_step), full_pair_coverage=taps["full_pair_coverage"],
               unreadable_versions=missing, original_tap_exact=taps["exact"],
               original_row_exact=states["exact"], exact=bool(taps["exact"] and states["exact"]
                   and any(p["focus"] for p in by_step)), by_step=by_step, next_action=action,
               inspect_layer=priority["inspect_layer"] if priority else None,
               inspect_step=priority["step"] if priority else None,
               units="Step and output positions one-based. Layers, slots and query rows zero-based. "
                     "Arm lists use A, B order. History denotes an active span, not a row witness. "
                     "First write follows layer, channel, rank, row ordering. "
                     "No causal or complete dependency inference.")
    need(not re.search("[0-9a-f]{64}", json.dumps(doc, allow_nan=False)), "non-public field")
    return doc
