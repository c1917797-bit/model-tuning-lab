"""State of every Q64 sampling decision. Diagnostic only.

Add render(q64free27.render(...)) to the observer in each arm. Pass an
already audited audit_observe.arm to audit(owner/role, arm). Keep returned
rows on the evidence host. Only its summary and compare() are for export.
The hidden rows belong to the sampler. They do not prove KV or GDN state.
"""
from collections import Counter
from hashlib import sha256
from itertools import zip_longest
import json
from pathlib import Path
import re

import audit_observe as obs
import first22_probe as first
from free_compare import check, KEYS

LENGTH = 65536
# q64free27.render with the sole variable, the focus prompt, zeroed.
PARENT = "9591c7536ada1d54d92b46acba6570f79ed72e6a9ab46dae8c7f89205f136e4b"
FOCUS = b"        point27=_snapshot26(self,rows,logits,meta) if rank==0 else None\n"
OUTPUT = b"trace27=_commit26(point27,results,tokens) if rank==0 else None"
BEFORE = b"        state38=_snapshot38(self,rows,logits,meta) if rank==0 else None\n" + FOCUS
WRITE = OUTPUT + b',**({"state38":state38} if rank==0 else {}))'
# OUTPUT includes the trace expression only. Its enclosing dict supplies the
# closing parenthesis in the original observer.
EXTRA = rb'''

def _snapshot38(runner, rows, logits, meta):
    import numpy as np
    import torch

    # The outer sample_tokens hook supplies the gathered table. The original
    # sampler may change logits in place, so finish the hashes before calling it.
    if all(start+q < 65536 for _,start,q,_ in rows):
        return None
    h = _state26.get()
    targets, bonus = [], []
    total = 0
    for _,_,_,n in rows:
        _check22(n in (0,1), "state38 MTP1")
        if n:
            targets.append(total)
        total += n
        bonus.append(total)
        total += 1
    if meta is not None:
        _check22(meta.target_logits_indices.detach().cpu().flatten().tolist() == targets
                 and meta.bonus_logits_indices.detach().cpu().flatten().tolist() == bonus,
                 "state38 score map")
    else:
        _check22(not targets, "state38 missing MTP map")
    _check22(h is not None and h.ndim == logits.ndim == 2 and
             h.shape == (total,5120) and h.dtype == torch.bfloat16 and
             logits.shape[0] == total and logits.shape[1] >= 2 and
             logits.dtype in (torch.float32,torch.bfloat16), "state38 ABI")
    h = h.detach().cpu().contiguous()
    y = logits.detach().cpu().contiguous()
    points = []
    b = runner.input_batch
    for slot,(key,start,q,count) in enumerate(rows):
        if start+q < 65536:
            # This slot still consumes a flat score index, but no real sample.
            points.append(None)
            continue
        before = 0 if start < 65536 else start+1-65536
        _check22(0 <= before < 512 and int(b.num_prompt_tokens[slot]) == 65536 and
                 int(b.num_tokens_no_spec[slot]) == 65536+before, "state38 cursor")
        ids = np.asarray(b.token_ids_cpu[slot][:65536+before+count], dtype="<u4")
        _check22(sha256(ids[:65536].tobytes()).hexdigest() == key, "state38 prompt")
        prefix = sha256(ids[65536:65536+before].tobytes()).hexdigest()
        draft = sha256(ids[-1:].tobytes()).hexdigest() if count else None
        scores = []
        for flat in range(bonus[slot]-count, bonus[slot]+1):
            z = y[flat].float().numpy()
            valid = bool(np.isfinite(h[flat].float().numpy()).all() and
                         not np.isnan(z).any() and not np.isposinf(z).any() and
                         np.isfinite(z).sum() >= 2)
            scores.append([flat, sha256(h[flat].view(torch.uint8).numpy()).hexdigest(),
                           sha256(y[flat].view(torch.uint8).numpy()).hexdigest(), valid])
        points.append([prefix,draft,scores])
    return dict(width=int(y.shape[1]), dtype=str(y.dtype), points=points)
'''


def render(rendered):
    """Only alter the sampler payload in the pinned Q64 observer."""
    prompts = re.findall(rb"(?m)^_PROMPT26='([0-9a-f]{64})'$", rendered)
    check(len(prompts) == 1 and
          sha256(rendered.replace(prompts[0], b"0"*64)).hexdigest() == PARENT,
          "state38 observer drift")
    check(rendered.count(FOCUS) == rendered.count(OUTPUT+b")") == 1, "state38 anchors")
    body = rendered.replace(FOCUS, BEFORE).replace(OUTPUT+b")", WRITE) + EXTRA
    compile(body, "<tw_observe.state38>", "exec")
    return body


def _open(root, arm):
    summary = arm["summary"]
    plan = root/"ENTRY_PLAN.json"
    check(root.name in ("Aobs", "Bobs") and root.parent.name == summary["owner"]
          and obs.digest(plan) == summary["plan_sha256"], "owner or plan")
    source = (root/"site"/"tw_observe.py").read_bytes()
    pin = sha256(source).hexdigest()
    check(pin == obs.read(plan)["plugin_hashes"]["tw_observe.py"] and
          source.endswith(EXTRA) and render(source[:-len(EXTRA)].replace(BEFORE, FOCUS)
                                           .replace(WRITE, OUTPUT+b")")) == source, "observer")
    frames, pids, pins = obs.trace(root/"q38_observe", LENGTH, pin)
    check(pins == summary["trace_sha256"] and
          [f["rows"] for f in frames] == arm["layout"], "changed sampler")
    for rank in (1, 2, 3):
        data = (root/"q38_observe"/f"sample-{rank}.jsonl").read_bytes()
        check(b'"state38"' not in data, "state on non-sampler rank")
    # Cross-check the first hidden and logits digests in the original first22
    # file, collected independently of the new payload.
    initial = (root/"q38_first22"/"rank-0.jsonl").read_bytes()
    head, *items = map(json.loads, initial.splitlines())
    check(sha256(initial).hexdigest() == summary["first_trace_sha256"] and
          (head["source"], head["pid"], head["length"], head["rank"]) ==
          (pin, pids[0], LENGTH, 0), "first-emission receipt")
    records = first._bind(arm, items)
    cases = {records[k]["prompt"]: row for k, row in zip(KEYS, arm["rows"])}
    check(len(cases) == len(KEYS) == 34, "request coverage")
    events, _, _, _ = obs.bind(frames, cases, LENGTH,
                               [obs.geometry(f["rows"], LENGTH) for f in frames])
    check(list(events.values()) == arm["events"], "sampler event drift")
    return frames, records, pin


def _scores(frames, records, arm, pin):
    slots = {records[k]["prompt"]: k for k in KEYS}
    ids = {k: row["ids"] for k, row in zip(KEYS, arm["rows"])}
    committed = {k: [] for k in KEYS}
    extras = {k: {} for k in KEYS}
    counts = Counter()
    abi = None
    for f in frames:
        step, rows, block = f["step"], f["rows"], f["state38"]
        active = [start+q >= LENGTH for _,start,q,_ in rows]
        if not any(active):
            check(block is None and f["trace27"] is None, "invalid prefill payload")
            counts["inactive_slots"] += len(rows)
            continue
        dtype, width = block["dtype"], block["width"]
        if abi is None:
            abi = dtype, width
        check(dtype in ("torch.bfloat16", "torch.float32") and type(width) is int and
              width >= 2 and abi == (dtype,width) and len(block["points"]) == len(rows),
              "score ABI or batch size")
        flat = 0
        focus = f["trace27"]
        for slot, ((key,start,q,n),result,point) in enumerate(zip(rows,f["results"],block["points"])):
            begin = flat
            flat += n + 1
            if not active[slot]:
                check(point is None, "score for inactive slot")
                counts["inactive_slots"] += 1
                continue
            name = slots[key]
            pos = len(committed[name])
            prefix, draft, scores = point
            check(prefix == obs.token_hash(ids[name][:pos]) and draft == result[4] and
                  len(scores) == n+1 and pos == (0 if start < LENGTH else start+1-LENGTH),
                  "wrong prefix, cursor, draft or score count")
            take = min(result[0], 512-pos)
            for j, (index, hidden, logits, valid) in enumerate(scores):
                check(type(index) is int and index == begin+j and valid is True and
                      all(re.fullmatch("[0-9a-f]{64}", s) for s in (hidden,logits)),
                      "score row index, domain or digest")
                if pos+j == 0:
                    first_row = records[name]
                    check(first_row["hidden"]["sha256"] == hidden and
                          first_row["logits"] == dict(sha256=logits, dtype=dtype, width=width),
                          "first emission drift")
                if focus is not None and focus["slot"] == slot and j < take:
                    old = focus["scores"][j]
                    check(old["flat"] == index and old["hidden"]["sha256"] == hidden and
                          old["logits"]["sha256"] == logits, "trace27 drift")
                if j < take:
                    committed[name].append((hidden,logits))
                else:
                    check(n == j == take == 1, "unmapped score")
                    why = "clipped" if result[1] else "rejected"
                    counts[why] += 1
                    # Link an unused bonus to its preceding target, including
                    # the last target at position 512 when both tokens won.
                    extras[name][pos+1] = (why, hidden, logits, result[3])
    check(all(len(x) == 512 for x in committed.values()), "incomplete committed state")
    summary = dict(owner=arm["summary"]["owner"], source=pin, warmup=1024, measured=16384,
                   committed=34*512, unused_bonus=counts["rejected"]+counts["clipped"],
                   rejected_bonus=counts["rejected"], clipped_bonus=counts["clipped"],
                   inactive_slots=counts["inactive_slots"], logits_dtype=abi[0], vocab=abi[1],
                   steps=len(frames), formal=False, scope="gathered sample rows on rank zero")
    return dict(summary=summary, committed=committed, extras=extras, arm=arm)


def audit(root, arm):
    """Validate host evidence after the existing Q64 observer audit."""
    try:
        frames, records, pin = _open(Path(root), arm)
        return _scores(frames, records, arm, pin)
    except (OSError, KeyError, TypeError, IndexError, AttributeError) as exc:
        raise ValueError("state38 malformed evidence") from exc


def _first(a, b):
    return next((i for i,(l,r) in enumerate(zip_longest(a,b),1) if l != r), None)


def _decisions(arm):
    outputs = [[] for _ in arm["layout"]]
    drafts = [[] for _ in outputs]
    for i, (events, case) in enumerate(zip(arm["events"], arm["rows"])):
        for event, token in zip(events, case["ids"]):
            if event.role != "bonus":
                drafts[event.step-1].append((i,event.draft))
            outputs[event.step-1].append((i,event,token))
    return drafts, outputs


def compare(left, right):
    """Report differences, keeping indices and counts but no model values."""
    a, b = left["arm"], right["arm"]
    x, y = left["summary"], right["summary"]
    check(x["owner"] != y["owner"] and a["release"] != b["release"] and
          a["pid"] != b["pid"] and a["summary"]["sse_set_sha256"] != b["summary"]["sse_set_sha256"]
          and all(x[k] == y[k] for k in ("source","logits_dtype","vocab","committed"))
          and all((l["request"],l["cached"]) == (r["request"],r["cached"])
                  for l,r in zip(a["rows"],b["rows"])), "independence, ABI or inputs")
    ad, ao = _decisions(a)
    bd, bo = _decisions(b)
    layout, drafts, output = _first(a["layout"], b["layout"]), _first(ad,bd), _first(ao,bo)
    # A decision changes subsequent steps, a draft or layout changes this one.
    end = min([len(ao),len(bo)] + [k-1 for k in (layout,drafts) if k] +
              ([output] if output else []))
    differences, first_change = {}, None
    changed = Counter()
    comparable = 0
    for i, name in enumerate(KEYS):
        le, revents = a["events"][i], b["events"][i]
        lv, rv = left["committed"][name], right["committed"][name]
        lx, rx = left["extras"][name], right["extras"][name]
        check(len(le) == len(revents) == len(lv) == len(rv) == 512, "coverage")
        per = {}
        for j,(u,v) in enumerate(zip(le,revents)):
            position = j+1
            same_context = (u.step == v.step <= end and u.slot == v.slot and
                            u.offset == v.offset and u.draft == v.draft)
            comparable += int(same_context)
            flags = dict(hidden=lv[j][0] != rv[j][0], logits=lv[j][1] != rv[j][1],
                         unused_bonus=lx.get(position) != rx.get(position),
                         ids=a["rows"][i]["ids"][j] != b["rows"][i]["ids"][j],
                         events=u != v)
            fields = [k for k, diff in flags.items() if diff]
            if not fields:
                continue
            changed.update(fields)
            for k in fields:
                per.setdefault(k,position)
            when = min(u.step,v.step)
            if first_change is None or when < first_change["step"]:
                first_change = dict(request=name, position=position, fields=fields,
                                    step=when, steps=[u.step,v.step], slots=[u.slot,v.slot],
                                    matched_batch_inputs=same_context)
        if per:
            differences[name] = per
    if layout and (first_change is None or layout < first_change["step"]):
        first_change = dict(step=layout, fields=["layout"], matched_batch_inputs=False)
    return dict(ordered_exact=not changed and not layout and not drafts and not output,
                committed_exact=not changed["hidden"] and not changed["logits"],
                bonus_exact=not changed["unused_bonus"], first_difference=first_change,
                differing_positions=dict(changed), per_request_first=differences,
                same_layout=layout is None, layout_first=layout, drafts_first=drafts,
                output_or_event_first=output, matched_through_step=end,
                comparable_committed=comparable, committed=34*512,
                formal=False, full_model_state=False, causal_attribution=False)
