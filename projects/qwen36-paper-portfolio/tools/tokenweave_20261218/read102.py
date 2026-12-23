"""Private, read-only S102 receipt review. Usage: python3 -B read102.py ABS_PROJECT

A transition checks B's selected input bytes, not a read inside a kernel.
A/B equality is tested at the sealed whole-layer level only. No raw bytes,
request identifiers, prompt or token hashes, or slot addresses are returned.
"""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import isfinite, prod
from pathlib import Path
import re
import struct
import sys

LENGTH, BLOCK, CELL = 32768, 896, 12*128*128*4
LAYERS = tuple(i for i in range(64) if i % 4 != 3)
A_PINS = (
    "defe22d48dee299a3ea549e5c5eefa0ddce05542dbc1db2a7ed5a639b8b202cd",
    "d9dc942e426077a9e0613402d00b3ca53b88ff4701378d0f7804ed96c94a4a7b",
    "34ae2efe9939d25cfe9e56ffe731252ad300633a997b3740f6218aa76aac7a7b",
    "dd8a8c6caa8689e616985cdd66f1a9f8750277640a65e5550b1b74be504682cf")
TENSORS = ("q", "k", "v", "g", "beta", "actual_seq_lengths", "ssm_state_indices",
           "num_accepted_tokens", "pre", "post", "out")
WIDTH = {"torch.bfloat16": 2, "torch.float32": 4, "torch.int32": 4, "torch.int64": 8}


def need(ok, what):
    if not ok:
        raise ValueError("S102 " + what)


def sha(data):
    return sha256(data).hexdigest()


def pin(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value) is not None


def read(path, digest=None):
    need(path.resolve(strict=True) == path and path.is_file(), "file binding")
    data = path.read_bytes()
    need(digest is None or sha(data) == digest, "file SHA")
    return data


def unique(pairs):
    d = dict(pairs)
    need(len(d) == len(pairs), "duplicate field")
    return d


def parse(raw):
    return json.loads(raw, object_pairs_hook=unique)


def verify_capture(fetch, rank, step, layer, d, item, a, b):
    """Match the saved manifest, real integer arguments, row hashes and complete B post."""
    header = item["header"]
    need(pin(header), "capture pin")
    m = parse(fetch("meta.json", header))
    seq = item["logical"]
    slots = [slot for ids, _ in seq[:d] for slot in ids]
    acc = [depth for _, depth in seq[:d]]
    need((m["rank"], m["step"], m["layer"]) == (rank, step, layer)
         and m["slots"] == slots and m["accepted"] == acc and (m["a_sha"], m["b_sha"]) == (a, b)
         and m["cache_shape"][1:] == [12, 128, 128] and max(slots) < m["cache_shape"][0]
         and m["cache_stride"][1:] == [16384, 128, 1] and m["cache_stride"][0]*4 >= CELL
         and isfinite(m["scale"]) and m["scale"] > 0 and set(m["tensors"]) == set(TENSORS),
         "capture identity")
    for name in TENSORS:
        f = m["tensors"][name]
        shape, dtype = f["shape"], f["dtype"]
        need(dtype in WIDTH and shape and all(type(i) is int and i > 0 for i in shape)
             and len(f["stride"]) == len(shape) and pin(f["sha256"]), "tensor geometry")
        data = fetch(name+".bin", f["sha256"])
        need(len(data) == prod(shape)*WIDTH[dtype], "tensor bytes")
        if name in ("pre", "post"):
            n = len(slots) if name == "pre" else len(slots)+len(seq)-d
            need(dtype == "torch.float32" and shape == [n, 12, 128, 128]
                 and (name == "pre" or f["sha256"] == b), "cache capture")
            view = memoryview(data)
            need([sha(view[i*CELL:(i+1)*CELL]) for i in range(n)] == item[name], "state row SHA")
        elif name in ("ssm_state_indices", "num_accepted_tokens"):
            need(dtype in ("torch.int32", "torch.int64"), "index dtype")
            fmt = "<i" if WIDTH[dtype] == 4 else "<q"
            entries = [v for v, in struct.iter_unpack(fmt, data)]
            need(entries == (slots if name == "ssm_state_indices" else acc), "operator table")
    return dict(rank=rank, step=step, layer=layer, meta_sha256=header, changed=item["changed"])


def sampler(lines, source):
    head = parse(lines[0])
    need(head["rank"] == head["logical"] == 0 and head["physical"] == 2 and
         head["length"] == LENGTH and head["source"] == source, "sampler header")
    frames = []
    for step, raw in enumerate(lines[1:], 1):
        f = parse(raw)
        rows, results = f["rows"], f["results"]
        need(f["rank"] == 0 and f["step"] == step and
             0 < len(rows) == len(results) == len({row[0] for row in rows}) <= 32, "sampler step")
        for (key, p, q, draft), result in zip(rows, results):
            emitted, accepted, one, _, proposal = result
            need(pin(key) and all(type(x) is int for x in (p, q, draft, emitted)) and p >= 0
                 and q > 0 and ((p < LENGTH and p+q <= LENGTH and draft == 0)
                               or (p >= LENGTH and q == 1+draft))
                 and emitted == 1+int(accepted is True)
                 and ((draft == 0 and accepted is None and proposal is None)
                      or (draft == 1 and type(accepted) is bool and pin(proposal)
                          and accepted == (one == proposal))), "raw MTP1 sampler")
        layout = sha(json.dumps([r[:3] for r in rows], separators=(",", ":")).encode())
        frames.append((rows, [r[0] for r in results], layout))
    return head["pid"], frames


def check_seq(seq, rows):
    need(len(seq) == len(rows), "sequence coverage")
    used = set()
    for (ids, depth), (_, p, q, _) in zip(seq, rows):
        need(len(ids) == (1 if p < LENGTH else q) and all(type(s) is int and s > 0 for s in ids)
             and type(depth) is int and depth in (0, 1, 2)
             and (p >= LENGTH if depth else len(ids) == 1), "logical row")
        for s in ids:
            need(s not in used, "duplicate slot")
            used.add(s)
    return [depth for _, depth in seq]


def ssm(record, count):
    found = {}
    for layer, kind, nbytes, h in record["states"]:
        if kind == "ssm":
            need(nbytes == count*CELL and pin(h) and layer not in found, "SSM state")
            found[layer] = h
    need(tuple(found) == LAYERS, "GDN layers")
    return found


def mixed(rows, mode):
    return (mode == "NONE" and any(p < LENGTH for _, p, _, _ in rows)
            and {q for _, p, q, _ in rows if p >= LENGTH} == {2})


def event_map(event, step, rank, rows, record, a, b):
    d = sum(p >= LENGTH for _, p, _, _ in rows)
    need(event["rank"] == rank and event["step"] == step and event["count"] == d
         and event["layout"] == record["layout"] and event["aligned"] is bool(a)
         and [p >= LENGTH for _, p, _, _ in rows] == [True]*d+[False]*(len(rows)-d)
         and tuple(x["layer"] for x in event["layers"]) == LAYERS, "event coverage")
    group = record["metadata_groups"]
    need(len(group) == 64, "metadata groups")
    maps = {group[0]: record["sequence"]}
    result = {}
    for item in event["layers"]:
        i, seq = item["layer"], item["logical"]
        need(check_seq(seq, rows) == [depth for _, depth in record["sequence"]]
             and maps.setdefault(group[i], seq) == seq and all(depth for _, depth in seq[:d])
             and len(item["pre"]) == 2*d and len(item["post"]) == len(rows)+d
             and all(pin(v) for v in item["pre"]+item["post"])
             and item["changed"] is (bool(a) and a[i] != b[i]), "event logical or state")
        result[i] = item
    return d, result


def selection(prev, step, p, q, row, seq, before, current, other):
    """Use last raw sampler outcome, never the current choice or batch slot."""
    old, emitted, prev_q = prev["start"], prev["emitted"], prev["q"]
    slots, depth = seq
    need(p - (LENGTH-1 if old < LENGTH else old) == emitted, "request cursor")
    labels = ["all", "depth_"+str(depth)]
    if prev["row"] != row:
        labels.append("reordered")
    if prev["step"]+1 != step:
        labels.append("nonadjacent")
    if old < LENGTH:
        need(old+prev_q == LENGTH and emitted == 1, "final prefill")
        labels.append("final_prefill")
    else:
        labels.append("prior_accepted" if emitted == 2 else "prior_single")
    advance = (p+q-1)//BLOCK - (old+prev_q-1)//BLOCK
    if advance:
        labels.append("block_change")
    if before is None:
        return labels+["prior_unobserved"], "unobserved"
    out_slot, prev_first, prev_depth, previous_hash, prior_changed = before
    if prior_changed:
        labels.append("prior_changed")
    if out_slot is None:
        labels.append("unknown_previous_slot")
    elif out_slot != slots[depth-1]:
        labels.append("physical_move")
    moved = slots[0] != prev_first
    migration = (prev_depth and prev_q == q == 2 and prev["step"]+1 == step
                 and advance == 1 and moved and depth == 1)
    if migration:
        labels.append("migration")
    if depth != emitted:
        labels.append("reset_2_to_1" if emitted == 2 and migration else "depth_unexplained")
    if prev_depth and (moved != bool(advance) or (advance and not migration)):
        labels.append("mapping_unexplained")
    same, alt = current == previous_hash, other == previous_hash
    if alt:
        labels.append("both_equal" if same else "unused_only")
    return labels, "match" if same else "mismatch"


class Review:
    def __init__(self, rank):
        self.rank = rank
        self.last = {}
        self.tally = Counter()
        self.cases = defaultdict(Counter)
        self.changed = {}
        self.first = []
        self.captures = []
        self.control = False
        self.saved = 0

    def observe(self, step, rows, a, b, d, events, fetch):
        self.tally["mixed_steps"] += 1
        self.tally["mixed_layers"] += len(events)
        self.tally["aligned_steps"] += int(bool(a))
        self.tally["mixed_requests"] += d
        self.tally["prefill_requests"] += len(rows)-d
        prior_layer_changed = False
        for layer, item in events.items():
            seq, changed = item["logical"], item["changed"]
            if changed:
                self.tally["changed_layers"] += 1
                self.changed[step, layer] = Counter(spec=d, prefill=len(rows)-d,
                    final_prefill=sum(p+q == LENGTH for _, p, q, _ in rows[d:]))
            control = d >= 24 and not self.control and layer == 0
            saved = (changed and self.saved < 6) or control
            need(saved == (item["header"] is not None), "capture selection")
            if saved:
                def get(name, digest):
                    return fetch(f"s{step}-l{layer}/"+name, digest)
                self.captures.append(verify_capture(get, self.rank, step, layer, d, item, a.get(layer), b[layer]))
                self.saved += int(changed)
                self.control |= control
            for j, (key, p, q, _) in enumerate(rows[:d]):
                prev = self.last.get(key)
                need(prev is not None, "missing prior sampler")
                depth = seq[j][1]
                before = prev["post"].get(layer)
                labels, outcome = selection(prev, step, p, q, j, seq[j], before,
                    item["pre"][2*j+depth-1], item["pre"][2*j+2-depth])
                if changed:
                    labels.append("this_changed")
                if prior_layer_changed:
                    labels.append("preceding_gdn_changed")
                if (prev["step"], layer) in self.changed:
                    follow = self.changed[prev["step"], layer]
                    follow["next_"+outcome] += 1
                    follow["next_from_"+("prefill" if prev["start"] < LENGTH else "spec")] += 1
                for label in labels:
                    self.cases[label][outcome] += 1
                if (outcome == "mismatch" or "depth_unexplained" in labels
                        or "mapping_unexplained" in labels) and len(self.first) < 8:
                    self.first.append(dict(rank=self.rank, step=step, layer=layer,
                                           prior_step=prev["step"], outcome=outcome, labels=labels))
            prior_layer_changed = changed

    def remember(self, step, rows, results, rec, a, b, events):
        # Record all steps, including those without a mixed observer. Never bridge
        # an unseen intervening write by accidentally reusing an older hash.
        singleton = sum(len(ids) for ids, _ in rec["sequence"]) == 1
        offset = 0
        for row, ((key, p, q, _), emitted) in enumerate(zip(rows, results)):
            width = 1 if p < LENGTH else q
            if p+q >= LENGTH:
                need(emitted <= width, "sampling width")
                post = {}
                if events or singleton:
                    for layer in LAYERS:
                        if events:
                            item = events[layer]
                            slots, depth = item["logical"][row]
                            value = item["post"][offset+emitted-1]
                        else:
                            # One logical row means its raw SHA is the complete SSM SHA.
                            # Only the first GDN group has a recorded slot table here.
                            slots, depth = rec["sequence"][row]
                            if rec["metadata_groups"][layer] != rec["metadata_groups"][0]:
                                slots = [None]
                            value = b[layer]
                        post[layer] = (slots[emitted-1], slots[0], depth, value,
                                       bool(a) and a[layer] != b[layer])
                self.last[key] = dict(start=p, q=q, row=row, emitted=emitted, step=step, post=post)
            offset += width

    def report(self):
        need(sum(self.cases["all"].values()) == len(LAYERS)*self.tally["mixed_requests"],
             "transition inventory")
        change = []
        for (step, layer), counts in self.changed.items():
            total = counts["spec"]+counts["final_prefill"]
            observed = counts["next_match"]+counts["next_mismatch"]
            need(observed <= total, "changed follow-through")
            change.append(dict(rank=self.rank, step=step, layer=layer, **counts,
                               no_next_observation=total-observed))
        return dict(rank=self.rank, counts=self.tally, cases=self.cases, captures=self.captures,
                    first=self.first, changed=change)


def examine(rank, frames, cache, anchor, event_lines, fetch):
    review = Review(rank)
    expected_events = 0
    schedule = []
    need(len(cache) == len(frames) and len(anchor) > 0, "cache inventory")
    for step, (rows, results, layout) in enumerate(frames, 1):
        record = parse(cache[step-1])
        mode = record["mode"]
        need(record["step"] == step and record["layout"] == layout and
             (mode, record["replay"]) in (("NONE", 0), ("FULL", 1)), "cache dispatch")
        depths = check_seq(record["sequence"], rows)
        schedule.append((mode, depths))
        count = sum(len(ids) for ids, _ in record["sequence"])
        b = ssm(record, count)
        ref = parse(anchor[step-1]) if step <= len(anchor) else {}
        same = (ref.get("layout") == layout and ref["mode"] == mode and
                [v for _, v in ref["sequence"]] == depths)
        if same:
            need(ref["step"] == step, "native step")
        a = ssm(ref, count) if same else {}
        events = {}
        if mixed(rows, mode):
            need(expected_events < len(event_lines), "missing mixed step")
            e = parse(event_lines[expected_events])
            expected_events += 1
            d, events = event_map(e, step, rank, rows, record, a, b)
            review.observe(step, rows, a, b, d, events, fetch)
        review.remember(step, rows, results, record, a, b, events)
    need(expected_events == len(event_lines) > 0, "mixed inventory")
    return schedule, review.report()


def run(project):
    need(project.is_absolute() and project.resolve(strict=True) == project, "absolute project")
    audit = read(project/"audit.json")
    doc = parse(audit)
    name = doc["owner"]
    cache = doc["cache"]
    need(re.fullmatch(r"tw102-[a-z0-9-]+\.[a-zA-Z0-9]{8}", name) and cache["owner"] == name
         and cache["candidate"] is True and cache["ranks"] == 4 and len(doc["slots102"]) == 4
         and doc["formal"] is False, "S102 owner")
    owner = project.parent.parent/name
    need(read(owner/"exit_code").strip() == b"0", "incomplete owner")
    inventory = read(project/"evidence", doc["inventory"])
    files = {}
    for line in inventory.decode().splitlines():
        h, key = line.split("  ./", 1)
        need(pin(h) and key not in files, "evidence inventory")
        files[key] = h

    def fetch(relative, expected=None):
        key = "Bobs/"+relative
        need(key in files and (expected is None or files[key] == expected), "evidence binding")
        return read(owner/key, files[key])

    pid, frames = sampler(fetch("q38_observe/sample-0.jsonl").splitlines(), cache["source"])
    need(len(frames) == cache["steps"], "sampler length")
    native = project.parent.parent/"tw60-c1a.XBCWi3SF"/"Aobs"/"q38_cache41"
    reports = []
    combined = defaultdict(Counter)
    counts = Counter()
    for rank in range(4):
        key = f"rank-{rank}.jsonl"
        head, *traces = fetch("q38_cache41/"+key, cache["trace_sha256"][key]).splitlines()
        head = parse(head)
        need(head["rank"] == head["logical"] == rank and head["physical"] == rank+2
             and head["source"] == cache["source"] and head["candidate"] is True
             and head["length"] == LENGTH and (rank or head["pid"] == pid), "cache identity")
        _, *anchor = read(native/key, A_PINS[rank]).splitlines()
        base = f"slots102-r{rank}/"
        events = fetch(base+"events.jsonl", doc["slots102"][rank]).splitlines()
        schedule, result = examine(rank, frames, traces, anchor, events,
                                   lambda path, h: fetch(base+path, h))
        if not rank:
            common = schedule
        need(schedule == common, "TP schedule")
        expected = {"events.jsonl"} | {
            f"s{c['step']}-l{c['layer']}/"+file for c in result["captures"]
            for file in ("meta.json", *(s+".bin" for s in TENSORS))}
        folder = owner/"Bobs"/base
        need({path.relative_to(folder).as_posix() for path in folder.rglob("*")
              if path.is_file() or path.is_symlink()} == expected, "private file inventory")
        reports.append(result)
        counts.update(result["counts"])
        for label, totals in result["cases"].items():
            combined[label].update(totals)
    return dict(audit_sha256=sha(audit), steps=len(frames), counts=counts, cases=combined,
                ranks=reports, formal=False, numerical_gate_passed=False, kernel_reads_proven=False)


if __name__ == "__main__":
    need(len(sys.argv) == 2, "one absolute project path required")
    print(json.dumps(run(Path(sys.argv[1])), sort_keys=True, allow_nan=False, separators=(",", ":")))
