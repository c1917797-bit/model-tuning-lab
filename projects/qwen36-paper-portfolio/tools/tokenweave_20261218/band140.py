"""S140. CODA-style paired GateUp with a single contiguous ND weight.

Keep full output width for short inputs. Compare the ordinary restored
SwiGLU to a view-only variant on small rows. Do not enable either in service.
"""
from pathlib import Path
from types import FunctionType
import band139 as b
from band139 import HERE, base, check, sha, identity, compare, HEIGHTS, guarded, paired, restore

FIELDS = b.FIELDS + ("small_view_act", "small_view_down", "split_negative")


def plan(root, rank=None):
    cfg = b.plan(root, rank)
    parent = cfg.pop("pin")
    cfg.update(stage="S140", parent=parent, fields=list(FIELDS),
               candidate="one paired ND, full linear below 1152, NZ Down with ND guard",
               sources140={f: sha(HERE/f) for f in ("band140.py", "band140_owner.sh", "band139.py")})
    cfg["pin"] = identity(cfg)
    return cfg


def project(t, x, weight, swiglu):
    linear = t.nn.functional.linear
    h = len(x)
    if h < 1152:
        out = linear(x, weight)
        left, right = out.chunk(2, 1)
        full = restore(t, left, right, 1)
        view = swiglu(out.view(2*h, -1)).view(h, -1)
        return full, swiglu(full), view
    left, right = (linear(x, w) for w in weight.chunk(2, 0))
    val = t.cat((swiglu(left), swiglu(right)), dim=1)
    return restore(t, left, right, 1), val, None


def screen(t, npu, d, f, formats):
    n = f["rows"]
    check(tuple(d["wup"].shape) == (8704, 5120) and tuple(d["wd"].shape) == (5120, 4352)
          and all(int(npu.get_npu_format(d[k])) == formats[k] == 2 and d[k].dtype == t.bfloat16
                  for k in ("wup", "wd")), "weights")
    weight = t.cat(paired(t, d["wup"]), 0)
    halves = weight.chunk(2, 0)
    check(int(npu.get_npu_format(weight)) == 2 and weight.is_contiguous()
          and halves[0].data_ptr() == weight.data_ptr()
          and halves[1].data_ptr() == weight.data_ptr()+weight.numel()
          and compare(t, restore(t, *halves, 0), d["wup"]) == base.ZERO, "single ND")
    down = npu.npu_format_cast(d["wd"], 29)
    nd = lambda w: npu.npu_format_cast(w, 2)
    check(int(npu.get_npu_format(down)) == 29 and compare(t, nd(down), d["wd"]) == base.ZERO, "down")
    linear = t.nn.functional.linear
    swiglu = t.ops.npu.npu_swiglu
    out = []
    for h in HEIGHTS + (n,):
        x = d["norm1"][:h]
        ref = linear(x, d["wup"])
        act = swiglu(ref)
        target = linear(act, d["wd"])
        if h == n:
            for a, k in zip((ref, act, target), ("up", "act", "down")):
                check(compare(t, a, d[k]) == base.ZERO, "capture drift")
        full, val, view = project(t, x, weight, swiglu)
        w = nd(down) if guarded(h) else down
        check(int(npu.get_npu_format(w)) == (2 if guarded(h) else 29), "guard")
        row = [h, compare(t, full, ref), compare(t, val, act),
               compare(t, linear(val, w), target), compare(t, linear(act, w), target),
               compare(t, linear(act, down), target)]
        if h < 1152:
            raw = restore(t, linear(x, halves[0]), linear(x, halves[1]), 1)
            row.extend((compare(t, view, act), compare(t, linear(view, w), target), compare(t, raw, ref)))
            del raw
        out.append(row)
        del full, val, view, w, target, act, ref
    return dict(step=f["step"], layer=f["layer"], rows=out)


def inspect(cfg, docs):
    trimmed = []
    extra = {k: {} for k in FIELDS[5:]}
    for doc in docs:
        frames = []
        for f in doc["frames"]:
            rows = []
            for row in f["rows"]:
                h = row[0]
                check(len(row) == (9 if h < 1152 else 6), "scope")
                rows.append(row[:6])
                for name, pair, width in zip(FIELDS[5:], row[6:], (4352, 5120, 8704)):
                    n, first = pair
                    check(type(n) is int and type(first) is int and
                          ((n == 0 and first == -1) or (n > 0 and 0 <= first <= h*width-n)),
                          "count")
                    if n:
                        extra[name][h] = extra[name].get(h, 0)+1
            frames.append(dict(f, rows=rows))
        trimmed.append(dict(doc, frames=frames))
    v = b.inspect(cfg, trimmed)
    v.update(short_checks=16*sum(h < 1152 for h in HEIGHTS), short_failures=extra,
             view_exact=not (extra["small_view_act"] or extra["small_view_down"]),
             split_negative=bool(extra["split_negative"]))
    return v


if __name__ == "__main__":
    env = dict(vars(b), plan=plan, inspect=inspect, screen=screen)
    FunctionType(b.main.__code__, env)()
