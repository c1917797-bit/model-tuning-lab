"""Reopen S41 post-forward target-cache receipts on their original host.

audit(root, arm) takes the independently audited arm, not an exported summary.
Only the summary and compare() output may leave the evidence host. The values
cover active target writes, not draft-model state or operations inside a graph.
"""
from collections import Counter, namedtuple
from hashlib import sha256
import json
from pathlib import Path
import re

import audit_observe as obs
from free_compare import check

LENGTH = 65536
LAYERS = tuple((i,k) for i in range(64)
               for k in (("k","v") if i%4 == 3 else ("ssm","conv")))
FIELDS = set("step layout mode replay page slots shared_bases active_bytes sequence metadata_groups channels states".split())
Point = namedtuple("Point","layout mode depths states")


def _sha(data):
    return sha256(data).hexdigest()


def _hash(s):
    return isinstance(s,str) and re.fullmatch("[0-9a-f]{64}",s) is not None


def _file(path):
    check(path.is_file() and not path.is_symlink(), "invalid evidence file "+path.name)
    return path.read_bytes()


def _inventory(folder, prefix):
    paths = [folder/f"{prefix}-{i}.jsonl" for i in range(4)]
    check(folder.is_dir() and not folder.is_symlink() and set(folder.iterdir()) == set(paths)
          and all(p.is_file() and not p.is_symlink() for p in paths), prefix+" inventory")
    return paths


def _sampler(root, arm):
    s = arm["summary"]
    plan = _file(root/"ENTRY_PLAN.json")
    check(root.name in ("Bobs","Aobs") and root.parent.name == s["owner"]
          and not root.is_symlink() and _sha(plan) == s["plan_sha256"], "owner or plan")
    plan = json.loads(plan)
    source = _file(root/"site"/"tw_observe.py")
    pin = _sha(source)
    ext = _file(Path(__file__).with_name("cache41_probe.py"))
    check(source.endswith(ext) and pin == plan["plugin_hashes"]["tw_observe.py"]
          and plan["sources41"]["cache41_probe.py"] == _sha(ext)
          and plan["sources41"]["cache41.py"] == _sha(_file(Path(__file__))),
          "cache observer or auditor")
    _inventory(root/"q38_observe","sample")
    frames, pids, pins = obs.trace(root/"q38_observe", LENGTH, pin)
    check(pins == s["trace_sha256"] and [f["rows"] for f in frames] == arm["layout"],
          "sampler drift")
    # Bind the original first-emission slot to its HTTP stream in request order.
    check(len(arm["events"]) == len(arm["rows"]) == 34, "request inventory")
    cases = {}
    for events, case in zip(arm["events"],arm["rows"]):
        first = events[0]
        prompt = frames[first.step-1]["rows"][first.slot][0]
        cases[prompt] = case
    events, _, _, _ = obs.bind(frames, cases, LENGTH,
                               [obs.geometry(f["rows"], LENGTH) for f in frames])
    check(list(events.values()) == arm["events"], "sampler events")
    return frames, pids, pin


def _contexts(frames):
    previous = {}
    for i, f in enumerate(frames,1):
        rows, results = f["rows"], f["results"]
        check(f["step"] == i and 0 < len(rows) == len(results) <= 32, "sample count")
        prior = []
        for (key,start,q,count), result in zip(rows,results):
            check(_hash(key) and all(type(x) is int for x in (start,q,count,result[0]))
                  and start >= 0 and q > 0 and count in (0,1)
                  and (start < LENGTH and start+q <= LENGTH and not count or
                       start >= LENGTH and q == count+1), "sample layout")
            prior.append(previous.get(key))
            if start+q >= LENGTH:
                # The current decision can only affect the next step for this request.
                previous[key] = (i,result[0])
        layout = _sha(json.dumps([r[:3] for r in rows], separators=(",",":")).encode())
        yield rows, layout, prior


def _point(record, step, rank, context, stats, errors):
    rows, layout, prior = context
    check(set(record) == FIELDS and type(record["step"]) is int and record["step"] == step
          and record["layout"] == layout, "cache step or layout")
    mode, replay = record["mode"], record["replay"]
    check(type(replay) is int and (mode,replay) in (("FULL",1),("NONE",0)), "graph replay")
    check(record["channels"] == 2560 and type(record["channels"]) is int
          and type(record["page"]) is int and record["page"] in (64,128,256,512,896)
          and _hash(record["slots"]), "KV or conv geometry")
    group = record["metadata_groups"]
    seen = {}
    check(type(group) is list and len(group) == 64, "metadata layer count")
    for i, g in enumerate(group):
        check(type(g) is int and 0 <= g <= len(seen) and
              seen.setdefault(g,i%4==3) == (i%4==3), "metadata type or order")
    seq = record["sequence"]
    check(type(seq) is list and len(seq) == len(rows), "GDN row coverage")
    used = set()
    depths = []
    for slot, ((_,start,q,_),(ids,accepted),prev) in enumerate(zip(rows,seq,prior)):
        width = 1 if start < LENGTH else q
        check(type(ids) is list and len(ids) == width and
              all(type(x) is int and x > 0 for x in ids) and len(set(ids)) == width
              and not used.intersection(ids), "SSM active slots")
        used.update(ids)
        check(type(accepted) is int and accepted in (0,1,2) and
              (start >= LENGTH if accepted else width == 1), "spec depth")
        depths.append(accepted)
        if accepted:
            stats["spec_rows"] += 1
            if prev is None or prev[1] != accepted:
                stats["prior_mismatches"] += 1
                if len(errors) < 8:
                    errors.append(dict(step=step, rank=rank, slot=slot, actual=accepted,
                                       previous_step=prev[0] if prev else None,
                                       expected=prev[1] if prev else None))
    kv = sum(row[2] for row in rows)
    ssm = len(used)
    conv = ssm+2*len(rows)
    sizes = dict(k=kv*256*2, v=kv*256*2, ssm=ssm*12*128*128*4, conv=conv*2560*2)
    size=(sizes["k"]+sizes["v"])*16+(sizes["ssm"]+sizes["conv"])*48
    check(type(record["shared_bases"]) is int and 0<=record["shared_bases"]<128 and
          type(record["active_bytes"]) is int and record["active_bytes"]==size, "active byte range")
    stats["steps_with_shared_bases"]+=int(record["shared_bases"]>0)
    states = record["states"]
    check(type(states) is list and len(states) == len(LAYERS), "cache layer count")
    digests = bytearray()
    for (i,k,n,h), expected in zip(states,LAYERS):
        check(type(i) is int and (i,k) == expected and type(n) is int
              and n == sizes[k] and _hash(h), "cache layer, bytes or digest")
        digests.extend(bytes.fromhex(h))
    pure = all(row[1] >= LENGTH for row in rows)
    stats.update(kv_rows=kv, ssm_rows=ssm, conv_rows=conv, full=replay,
                 full_decode=int(pure and replay), prefill=int(not pure),
                 state_bytes=(sizes["k"]+sizes["v"])*16+(sizes["ssm"]+sizes["conv"])*48)
    return Point(layout,mode,tuple(depths),bytes(digests))


def _object(pairs):
    result = dict(pairs)
    check(len(result) == len(pairs), "duplicate cache field")
    return result


def _audit(root, arm):
    frames, pids, pin = _sampler(root,arm)
    contexts = list(_contexts(frames))
    paths = _inventory(root/"q38_cache41","rank")
    ranks, pins, stats, errors = [], {}, Counter(), []
    for rank, path in enumerate(paths):
        raw = _file(path)
        pins[path.name] = _sha(raw)
        header, *lines = raw.splitlines()
        head = json.loads(header,object_pairs_hook=_object)
        expected = dict(schema=41,source=pin,length=LENGTH,rank=rank,pid=pids[rank],
                        logical=rank,physical=rank+2,candidate=root.name=="Bobs")
        check(head == expected and all(type(head[k]) is type(v) for k,v in expected.items()),
              "cache rank, pid or source")
        check(len(lines) == len(contexts) > 0, "missing or extra cache step")
        points = []
        for step, (line, context) in enumerate(zip(lines,contexts),1):
            point = _point(json.loads(line,object_pairs_hook=_object),step,rank,context,stats,errors)
            if rank:
                first = ranks[0][step-1]
                check(first.mode == point.mode, "TP dispatch mismatch")
                if first.depths != point.depths:
                    stats["rank_depth_mismatches"] += 1
            points.append(point)
        ranks.append(points)
    check(stats["full_decode"] and stats["prefill"] and stats["spec_rows"],
          "missing FULL decode, prefill or MTP coverage")
    prior = not stats["prior_mismatches"] and not stats["rank_depth_mismatches"]
    summary = dict(owner=root.parent.name, candidate=root.name=="Bobs", source=pin,
                   trace_sha256=pins, steps=len(frames), ranks=4, layers=64,
                   hashes=len(frames)*4*len(LAYERS), totals_over_ranks=dict(stats),
                   prior_depth_exact=prior, first_depth_mismatches=errors,
                   target_active_writes_only=True, draft_model_state=False,
                   graph_internals=False, formal_performance=False)
    return dict(summary=summary,ranks=ranks)


def audit(root,arm):
    try:
        return _audit(Path(root),arm)
    except (OSError, KeyError, TypeError, IndexError, AttributeError) as exc:
        raise ValueError("invalid cache evidence") from exc


def compare(left,right):
    """Compare active logical rows in layer order. Physical slot numbers may change."""
    a,b = left["summary"],right["summary"]
    check(a["owner"] != b["owner"] and a["candidate"] != b["candidate"] and
          a["source"] == b["source"], "independent arms or observer")
    for doc in (left,right):
        check(len(doc["ranks"]) == 4 and all(len(r) == doc["summary"]["steps"] > 0
              for r in doc["ranks"]), "cache count drift")
    differences = Counter()
    first = None
    if a["steps"] != b["steps"]:
        differences["missing_steps"] = abs(a["steps"]-b["steps"])
    for index in range(min(a["steps"],b["steps"])):
        for rank in range(4):
            x,y = left["ranks"][rank][index],right["ranks"][rank][index]
            for key in ("layout","mode","depths"):
                if getattr(x,key) != getattr(y,key):
                    differences[key] += 1
                    first = first or dict(step=index+1,rank=rank,field=key)
            check(len(x.states) == len(y.states) == 32*len(LAYERS), "digest coverage")
            if x.layout != y.layout or x.states == y.states:
                continue
            for j,(layer,kind) in enumerate(LAYERS):
                k = j*32
                if x.states[k:k+32] != y.states[k:k+32]:
                    differences[kind] += 1
                    first = first or dict(step=index+1,rank=rank,field=kind,layer=layer)
    prior = a["prior_depth_exact"] is True and b["prior_depth_exact"] is True
    return dict(exact=not differences and prior, first_difference=first,
                differences=dict(differences), prior_depth_exact=prior,
                target_active_writes_only=True, draft_model_state=False, graph_internals=False)
