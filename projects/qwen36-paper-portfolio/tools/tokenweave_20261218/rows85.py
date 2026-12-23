"""Host-only Q32 screen. python3 -B rows85.py "$D" with comm67.py alongside.

No materialization of new model inputs. SUM2, BA and all logical positions
remain intact. Only exact repeats within one invocation count as removable.
"""
import argparse
from collections import Counter
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys


CAPTURE = "8331460ac2dc1a241ab1abb1256a259aae3a367e2faf6865588d8bc0db8ee04b"
READER = "830ed328e6abbb0c4999c6bcacf4ff9c3f46b1f67e4cbdd70260f79a785d4d87"
PINS = {
    "tw_capture": "ea86d3b93fb8a5bbde129e8adb4491367b7effbee9fc31a9ffee27c76634f000",
    "audit_tw": "6bca42626fd70bd0552550e22fc177de6f3fb8e4a273e73477eef469ce24b708",
    "tw_inputs": "0a54142db04da63b2f0893ebd1adb17246c3b4ab8b4aaf7195cdd9bb89cae9b4",
    "tw_frames": "e61ab5c2a837bc37bc5b36d28becd503f42d0741c6f76c39726f26eb94b51b29",
}


def need(condition, msg):
    if not condition:
        raise ValueError(msg)


def load(folder, name, pin):
    path = folder / (name + ".py")
    need(path.is_file() and not path.is_symlink(), "reader file")
    raw = path.read_bytes()
    need(sha256(raw.replace(b"\r\n", b"\n")).hexdigest() == pin, "reader drift " + name)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    exec(compile(raw, str(path), "exec"), vars(module))
    return module


def ids(buf, n, size):
    """Full byte keys. Python resolves even colliding hashes by byte equality."""
    need(type(buf) is bytes and n > 0 and size > 0 and len(buf) == n*size, "row bytes")
    seen = {}
    return [seen.setdefault(buf[i:i+size], len(seen)) for i in range(0, len(buf), size)]


def counts(labels, slots):
    need(len(labels) == len(slots) > 0, "row coverage")
    freq = Counter(labels)
    pairs = set(zip(labels, slots))
    return dict(rows=len(slots), unique=len(freq), redundant=len(slots)-len(freq),
                equal_pairs=sum(v*(v-1)//2 for v in freq.values()),
                within_slot_redundant=len(slots)-len(pairs),
                additional_across_slots=len(pairs)-len(freq))


def classify(buffers, q, pre, size=10240):
    need(all(type(v) is int and v > 0 for v in q) and 0 < len(pre) < len(q)
         and all(type(v) is int and 0 <= v < len(q) for v in pre)
         and len(set(pre)) == len(pre), "mixed layout")
    slots = [j for j, v in enumerate(q) for _ in range(v)]
    labels, ranks = [], []
    ref = None
    for rank, buf in enumerate(buffers):
        if rank == 0:
            ref = buf
        need(rank < 4 and buf == ref, "norm1 shared bytes differ")
        group = ids(buf, len(slots), size)
        ranks.append(dict(rank=rank, physical=rank+2, **counts(group, slots)))
        labels.append(group)
    need(len(labels) == 4, "rank coverage")
    common = list(zip(*labels))
    picked = [(key, slot) for key, slot in zip(common, slots) if slot in pre]
    return dict(per_rank=ranks, common=counts(common, slots),
                prefill_only=counts(*zip(*picked)))


def tensors(tw, root, frame):
    step, layer, n = (frame[k] for k in ("step", "layer", "rows"))
    need(len(frame["metadata"]) == 4 and frame["native_agrees"] is True, "frame binding")
    layout = []

    def buffers():
        for rank, pin in enumerate(frame["metadata"]):
            folder = root / tw.PLUGIN / f"rank-{rank}"
            tw.private(folder)
            path = folder / f"{step}.json"
            need(not path.is_symlink() and path.is_file(), "metadata file")
            raw = path.read_bytes()
            need(sha256(raw).hexdigest() == pin, "metadata drift")
            meta = json.loads(raw)
            info = meta["tensors"]["norm1"]
            need((meta["rank"], meta["step"], meta["layer"]) == (rank, step, layer)
                 and info["shape"] == [n, 5120] and sum(meta["q"]) == n, "norm1 geometry")
            current = (meta["q"], meta["pre"], meta["starts"])
            need(not layout or layout[0] == current, "layout drift")
            layout.append(current)
            buf = tw.raw(folder, step, "norm1", info).read_bytes()
            need(sha256(buf).hexdigest() == info["sha256"], "norm1 drift")
            yield buf

    stream = buffers()
    first = next(stream)
    from itertools import chain
    return classify(chain((first,), stream), *layout[0][:2])


def envelope(nodes, pieces, repeats):
    """Relax to any D removed rows at the most expensive measured piece rates.

    With fixed residuals, unchanged SUM/Norm durations and linear cost per
    piece, the critical path can shrink by at most all removed MLP time.
    """
    need(len(pieces) == 3 and min(pieces) > 0 and 0 <= repeats < sum(pieces), "piece count")
    durations = [sum(nodes[op, i][1]-nodes[op, i][0] for op in ("gate", "act", "down"))
                 for i in range(3)]
    budget = 0.
    for rate, rows in sorted(((v/n, n) for v, n in zip(durations, pieces)), reverse=True):
        taken = min(repeats, rows)
        budget += rate*taken
        repeats -= taken
    return budget


def project(c, lib, records, pieces, repeats):
    need(len(records) == 4 and all(r["layout"]["pieces"] == pieces for r in records),
         "timing layout")
    scores = {"device": [], "wall_proxy": []}
    orders = []
    for index in range(2, 14):
        parts = [r["samples"][index] for r in records]
        order = lib.ORDERS[(index-2) % 4]
        need(all("".join(p["order"]) == order for p in parts), "paired order")
        orders.append(order)
        arms = [p["values"]["E"] for p in parts]
        need(all(len(a["timeline"]) == 6 for a in arms), "missing timeline")
        saving = [sum(envelope(lib.nodes(e), pieces, repeats) for e in a["timeline"])
                  for a in arms]
        for name, field in (("device", "burst_ms"), ("wall_proxy", "wall_ms")):
            old = [a[field] for a in arms]
            new = [max(0., t-g) for t, g in zip(old, saving)]
            scores[name].append((max(old)-max(new))/6)
    out = {k: c.summarize(v, orders) for k, v in scores.items()}
    return dict(ms_per_chain=out, reaches_proxy=all(v["clears_proxy"] for v in out.values()))


def run(d):
    c = load(Path(__file__).resolve().parent, "comm67", READER)
    owner = d.parent / c.OWNER
    audit = d / "tw43-check.ZkyfGGwb" / "audit.json"
    proof = c.run(owner, audit)
    lib = c.helper(audit.parent)
    doc = lib.read(audit, c.AUDIT)
    need(doc["config"]["plan_sha"] == CAPTURE, "wrong S43 input")
    clocks = [lib.read(owner/"results"/f"rank-{r}.json", pin)["frames"][4:]
              for r, pin in enumerate(proof["rank_sha256"])]
    for name, pin in PINS.items():
        load(d/"tw35", name, pin)
    tw = sys.modules["tw_inputs"]
    root = d.parent / "q38tw-frame03.RBT4Om1Z" / "candidate"
    capture = tw.plan(root)
    need(capture["plan_sha"] == CAPTURE and len(capture["frames"]) == 4, "capture drift")
    frames = []
    for i, frame in enumerate(capture["frames"]):
        step, layer, n = (frame[k] for k in ("step", "layer", "rows"))
        need((step, layer, n) == c.FRAMES[i], "frame mismatch")
        row = tensors(tw, root, frame)
        repeats = row["common"]["redundant"]
        parts = proof["frames"][i]["pieces"]
        bound = project(c, lib, [r[i] for r in clocks], parts, repeats)
        frames.append(dict(step=step, layer=layer, fraction=repeats/n, **row, optimistic=bound))
    return dict(schema=85, source=sha256(Path(__file__).read_bytes()).hexdigest(),
                input_plan=CAPTURE, s43_audit=c.AUDIT, s43_plan=c.PLAN, frames=frames,
                all_frames_reach_proxy=all(f["optimistic"]["reaches_proxy"] for f in frames),
                minimum_ms=c.FLOOR, formal=False, numerical_credit=False, q64_measured=False,
                assumptions=["Q32 norm1 bytes only. All positions, BA, SUM2 and six SUM orders intact.",
                             "Every redundant row removable at the highest available piece rates.",
                             "Linear MLP cost, no indexing cost, fixed non-MLP and wall overhead.",
                             "E clocks, no feedback across ranks. Conditional projection only."])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("D", type=Path)
    print(json.dumps(run(cli.parse_args().D.resolve(strict=True)), sort_keys=True, allow_nan=False))
