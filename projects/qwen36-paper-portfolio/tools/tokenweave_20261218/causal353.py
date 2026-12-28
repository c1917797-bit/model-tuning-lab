"""Bound mixed arithmetic opportunities before a first changed MMLU token.

Offline diagnostics for the frozen 0.2.0 free A/B records. Counts describe
whole packets, never a causal assignment to a row or a change to the score.
"""
from collections import Counter
from itertools import zip_longest
import json
from pathlib import Path
import sys

from capacity223 import FINAL, OLD, STAGES, manifest
from context329 import full_reuse
from duplicate328 import observation
from intake220 import batch_rows
from pair186 import WHEEL
from proof310 import answers, read, need
from q64_audit import check_list, digest
from ranks173 import workers
from roll187 import interval


def timeline(packets, events):
    """Relate rank-consensus events to packet steps, or retain ambiguity.

    The scheduler must have a draft and a query >2 to enter the VTC wrapper.
    A shape match by itself never proves a write. Require the complete ordered
    sequence. If it cannot be mapped, keep unknowns unless no write occurred
    anywhere in the service. No retirement-barrier step is mixed.
    """
    coords = [(i, s, p+d, c+g, g-d) for i, steps in enumerate(packets)
              for s, (p, c, d, g) in enumerate(steps) if p and d and g>d]
    actual = [(e["requests"], e["scheduled"], e["spec"]) for e in events]
    matched = [item[2:] for item in coords] == actual
    hits = [[] for _ in packets]
    if matched:
        for (i, s, *_), event in zip(coords, events, strict=True):
            if event["hits"]:
                hits[i].append(s)
    elif any(e["hits"] for e in events):
        hits = [None] * len(packets)
    return hits, matched


def candidates(steps):
    # Superset of the measured projection guard. No assertion about FX or
    # query lengths. The measure-mode file only contains the first invocation.
    return [s for s, (p, c, d, g) in enumerate(steps)
            if p and d and 7168 <= c+g <= 8064 and (c+g) % 2 == 0]


def bound(steps, layout, slot, pos, have_b):
    """Latest included B step, under FIFO and ordinary greedy MTP1.

    A completed prompt produces one token. Only advance a bound if all
    requests admitted earlier decode at every step up to that bound. At least
    one token is then emitted per decode for a still-live request. With a
    missing token, a split prompt or uncertain progress, use the whole packet.
    """
    end = len(steps)-1
    if not layout or not have_b:
        return end, "packet"
    first = layout[slot][0]
    if pos == 1:
        return first, "fifo_prefill"
    stop = first+pos-1
    if stop >= end:
        return end, "packet"
    active = sum(row[0] for row in steps[:first+1])
    for n, _, d, _ in steps[first+1:stop+1]:
        if active != d:
            return end, "packet"
        active += n
    return stop, "fifo_all_active"


def exposure(steps, projections, writes, limit):
    need(0 <= limit < len(steps), "step bound")
    p = any(s <= limit for s in projections)
    if writes is None:
        return "unknown_vtc"
    v = any(s <= limit for s in writes)
    return ("neither", "projection_possible", "vtc_hit", "both")[p+2*v]


def records(l, key, i, pin):
    old = l.parent/OLD
    job = (l/"tw200-fill.Sf0MITCl" if i < 20 else
           old/"tw180-release.PXYluumt" if i <= 95 else l/"tw195-resume.4gXHL2fW")
    part = job/key/f"part-{i:03d}"
    a, b = [read(part/(arm+".score.json")) for arm in "AB"]
    need(manifest(part, [a["owner"], b["owner"]]) == pin and
         a["arm"] == "A" and b["arm"] == "B" and b["wheel"] == WHEEL, "stage")
    left = (old if i < 20 else job.parent)/a["owner"]/"native"
    right = job.parent/b["owner"]/"candidate"
    for root in (left, right):
        check_list(root.parent, part/(root.parent.name+".evidence"), full=True)
    plan = read(right/"ENTRY_PLAN.json")
    need(plan["wheel"] == WHEEL and plan["plugin_env"]["Q38_WEAVE_MODE"] == "measure"
         and not read(left/"ENTRY_PLAN.json")["plugin_env"], "entry")
    proof = workers(right, int(key), plan["plugin_hashes"], mode="measure")
    events = list(map(json.loads, (right/"q38_weave/vtc22/vtc22-0.jsonl").read_bytes().splitlines()))[2:]
    need(proof["direct_calls"] == b["proof"]["direct_calls"] == 4*sum(len(e["hits"]) for e in events)
         and proof["mixed_events"] == len(events), "rank consensus")
    pairs = list(zip(batch_rows(left, i, a["scored"]), batch_rows(right, i, b["scored"]), strict=True))
    hits, mapped = timeline([q[2] for p, q in pairs], events)
    fallbacks = Counter()
    for event in events:
        fallbacks.update(event["fallback"])
    need(sum(fallbacks.values()) * 4 + proof["direct_calls"] == 4 * len(events) * 48,
         "all VTC opportunities")
    return left, right, pairs, hits, mapped, proof, fallbacks


def profile(l, key, ref, expanded):
    need(ref["indices"] == list(STAGES), "stages")
    totals, categories = Counter(), Counter()
    focus, unresolved, lost, explicit = [], [], [], []
    fallback = Counter()
    for i, pin in zip(STAGES, ref["receipts"], strict=True):
        left, right, pairs, hits, mapped, proof, reasons = records(l, key, i, pin)
        fallback.update(reasons)
        if not mapped:
            unresolved.append(i)
        totals.update(services=1, tp4_direct_calls=proof["direct_calls"],
                      vtc_events_per_rank=proof["mixed_events"])
        cursor = 1483+interval(i)[0]
        prior_clear = True
        eligible = []
        for (p, q), writes in zip(pairs, hits, strict=True):
            name = f"batch-{cursor:05d}"
            file = left/name/"REQUEST.json"
            need(p[:2] == q[:2] and p[0] == cursor and digest(file) == p[1], "packet")
            req = read(file)
            prompts = req["prompt"]
            us, vs = [answers(r/name, req) for r in (left, right)]
            steps = q[2]
            projected = candidates(steps)
            eligible.extend(steps[s][1]+steps[s][3] for s in projected)
            layout = full_reuse(list(map(len, prompts)), steps, q[3])
            packet = exposure(steps, projected, writes, len(steps)-1)
            totals.update(packets=1, packets_neither=int(packet == "neither"),
                          packets_vtc_hit=int(bool(writes)), packets_projection_possible=int(bool(projected)))
            for j, (prompt, u, v, x, y) in enumerate(zip(prompts, us, vs, p[4], q[4], strict=True)):
                idx = cursor+j
                need(x["ordinal"] == y["ordinal"] == idx, "ordinal")
                observation(req, prompt, u, x)
                observation(req, prompt, v, y)
                totals["rows"] += 1
                frozen = x["correct"] and not y["correct"]
                aux = x["last"] is True and y["last"] is False
                if frozen:
                    lost.append(idx)
                if aux:
                    explicit.append(idx)
                if u[0] == v[0]:
                    need(not (frozen or aux), "changed score without changed IDs")
                    continue
                pos = next(t for t, (a, b) in enumerate(zip_longest(u[0], v[0]), 1) if a != b)
                end, rule = bound(steps, layout, j, pos, pos <= len(v[0]))
                tag = exposure(steps, projected, writes, end)
                categories[tag] += 1
                clear = tag == "neither"
                totals.update(changed=1, first_token=int(pos == 1), no_path_in_packet=int(packet == "neither"),
                              no_path_through_bound=int(clear), no_path_since_start=int(clear and prior_clear),
                              no_path_zero_packet_gap=int(clear and q[3] == 0),
                              frozen=int(frozen), frozen_clear=int(frozen and clear),
                              explicit=int(aux), explicit_clear=int(aux and clear))
                if frozen or aux or idx in expanded:
                    focus.append(dict(ordinal=idx, frozen=frozen, explicit=aux, first_diff=pos,
                                      literal_explicit=idx in expanded,
                                      packet_start=cursor, b_apc_gap=q[3], prior_packets_clear=prior_clear,
                                      b_step_bound=end+1, rule=rule, through_bound=tag, whole_packet=packet,
                                      projection_possible_steps=[s+1 for s in projected],
                                      vtc_hit_steps=None if writes is None else [s+1 for s in writes]))
            cursor += len(prompts)
            prior_clear = prior_clear and packet == "neither"
        need(cursor == 1483+interval(i)[1], "coverage")
        need(all(n in eligible for n in proof["projection_rows"]), "unexplained first projection")
    need(totals["rows"] == 14042 and totals["packets"] == 439 and
         totals["changed"] == 14042-ref["exact"] and lost == ref["frozen"]["lost"] and
         explicit == sorted(ref["diagnostic_ordinals"]["explicit_loss"]), "frozen totals")
    need([r["ordinal"] for r in focus if r["literal_explicit"]] == expanded, "literal losses")
    return dict(totals=totals, through_bound=categories, unmapped_stages=unresolved, focus=focus,
                fallback_per_rank=fallback)


def audit(l, review, supplemental):
    refs = read(review, FINAL)["profiles"]
    extra = read(supplemental, "1c05c4cab5da290ecf117595fb6f0057ec4cae2ae009b5b417b5891202f57708")
    need(extra["review"] == FINAL and extra["wheel"] == WHEEL, "S352 review")
    profiles = {k:profile(l, k, refs[k], extra["profiles"][k]["literal_transitions"]["correct_to_wrong"])
                for k in ("32","64")}
    return dict(profiles=profiles, formal=False, lossless=False,
                steps="1-based within B packet, inclusive. Through-bound is conditional on FIFO and MTP1.",
                scope="Packet-level opportunity only. Prior APC, timing and resident packing are not excluded.")


if __name__ == "__main__":
    need(len(sys.argv) == 4, "usage: causal353.py L review-mmlu.json gold352-summary.json")
    print(json.dumps(audit(*map(Path,sys.argv[1:])), sort_keys=True, allow_nan=False))
