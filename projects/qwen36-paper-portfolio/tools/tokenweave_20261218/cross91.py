"""Read five closed Q32 arms on yyp. Never load a model or write into evidence.

env -u PYTHONPATH -u PYTHONNOUSERSITE ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 \
    python3 -s -B cross91.py "$D"
Exit 0 only attests the review. No arm is replaced or awarded numerical credit.
"""
from collections import Counter
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
from itertools import combinations
import json
import os
from pathlib import Path
import re
import sys
import tempfile


Z = "tw67-cross.NFP8Y4s0"
L = "tw67-strata.JZn2UNLa"
U = "tw79-tail.xAj6GJFo"
J = "tw80-graph.XaqGHYpd"
OWNER = "tw79-fla.fXEk5QGu"
PINS = {
    Z+"/cross67.py": "1767d4828833ce73285ec4bcd208cfefe89c07010cb40fbf7688fc027685363c",
    Z+"/report.json": "c3d176c28e93645e7adc6dcb537c81dc5cfe5d9606f2b1c2654a3c7380c7fa25",
    L+"/strata67.py": "cdb21131f33f70bc36495676539d0f4f37cc0601b164ad5bb7c3072d4f4da395",
    L+"/report.json": "335f86c6086d454a69b9ac9c5e2e61fd9233324f4e6505069dabdcb364915c46",
    "tw64-row.m7Tzym6M/Bobs.json": "0c7c8f6475fb45e2aea194948f566f0f709cb1182f8968a8f7a08ddada68745f",
    U+"/state79.py": "00ad70acb5c567014092df42daf9ebc167832cb9963ac8101ce499cdaf653555",
    U+"/state62.py": "ca03aa0b025e892aa7fa3093460a01460d5a5799ed657f75bded61f61815db38",
    U+"/depth62.py": "2f0323b4e992e3d9a64c8faf2d5dee7dc4066203c072a7e22a79acdb79d80d50",
    U+"/observe79.py": "5653e734a10bb69d6a7326a0d466ebfba71f31d9036afd0c479dd48027ba824d",
    J+"/recover79.py": "0d074ed75358c2f618b2e531d45189939898ada5deabc0335988a2f5d1853cde",
    J+"/parent.json": "3c892c63ec3dedade49e88360eff0ef90aa91f4a268091996df9c2b33f734b62",
}
ORDER = ("A60", "B62", "A64", "B64", "B79")
LAYERS = tuple((i, kind) for i in range(64)
               for kind in (("k", "v") if i % 4 == 3 else ("ssm", "conv")))
FLAGS = dict(formal=False, numerical_gate_passed=False, full_state_credit=False,
             timing_authorized=False, causal_attribution=False, kernel_reads_observed=False,
             same_arm_same_probe=False, original_timing_protocol=False)


def need(ok):
    if not ok:
        raise ValueError("S91 evidence mismatch")


def read(p):
    need(p.is_file() and p.resolve(strict=True) == p)
    return p.read_bytes()


def seals(d):
    for file, pin in PINS.items():
        need(sha256(read(d/file)).hexdigest() == pin)
    need(read(d/Z/"report.exit").strip() == read(d/L/"report.exit").strip() == b"0")
    need(read(d/U/"relay79/exit").strip() == b"1")
    need(read(d/U/"relay79/identity").split() == [b"2217030", b"704111149"])
    need(sha256(read(d.parent/OWNER/"SHA256SUMS")).hexdigest() ==
         "e7860609d267c24998523b7086c60ef8977638419ad3446a0c6b14d341195bee")


def encoded(data):
    return (json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n").encode()


def four(d):
    # Reopen actual owners via S67. Keep the four validated side objects
    # only if both historical readers produce byte-identical reports.
    sys.path[:0] = [str(d/Z), str(d/L)]
    import cross67 as x
    import strata67 as s
    need(Path(x.__file__).resolve() == d/Z/"cross67.py" and
         Path(s.__file__).resolve() == d/L/"strata67.py" and x.KEYS == ORDER[:4])
    captured = []
    original = x.joint

    def observe(t, arms, layers, pairs):
        need(tuple(layers) == LAYERS and not captured and len(arms) == 4)
        captured.append((t, list(arms)))
        return original(t, arms, layers, pairs)

    x.joint = observe
    try:
        prior = s.run(d)
    finally:
        x.joint = original
    need(encoded(prior) == read(d/L/"report.json") and len(captured) == 1)
    return captured[0]


def fifth(d, t):
    # The S60 native anchor and cache reader are shared. S79 bundled its own
    # state62 + depth62. Never use the earlier S62 copy for the S79 plan.
    sys.path[:0] = [str(d/J), str(d/U)]
    for name in ("state62", "depth62"):
        sys.modules.pop(name, None)
    import recover79 as r
    need(Path(r.__file__).resolve() == d/J/"recover79.py" and r.OWNER == OWNER and
         r.s.ROOT == d/t.S60 and r.p.HOME == r.e.HOME == d/U and r.p.NATIVE == t.A)
    captured = []
    original = r.p.first_by_layer

    def observe(a, b, left, right):
        need(not captured and left["summary"]["owner"] == t.A and
             right["summary"]["owner"] == b.arm["summary"]["owner"] == OWNER)
        captured.append((b, right))
        return original(a, b, left, right)

    r.p.first_by_layer = observe
    try:
        report = r.audit(d)
    finally:
        r.p.first_by_layer = original
    need(encoded(report) == read(d/J/"parent.json") and len(captured) == 1 and
         report["diagnostic_exit"] == 2 and report["original_verdict_reproduced"] is True)
    b, data = captured[0]
    maps = t.tables(d.parent/OWNER/"Bobs", r.p.cache41, data)
    return t.side(b, data, maps, r.f.t.batches)


def partition(values):
    need(len(values) == len(ORDER))
    groups = []
    code = ""
    for value in values:
        if value not in groups:
            groups.append(value)
        code += "ABCDE"[groups.index(value)]
    return code


def odd(code):
    """Single distinct arm against four equal arms only. No majority vote."""
    counts = Counter(code)
    if sorted(counts.values()) == [1, 4]:
        return next(key for key, label in zip(ORDER, code) if counts[label] == 1)
    return None


def bucket(step):
    return "pre822" if step < 822 else "822_831" if step <= 831 else "post831"


def focus(t, arms):
    groups = {}
    for pos in range(1, 513):
        seen = [t.spot(s, pos) for s in arms]
        need(all(p == seen[0] for p in seen))
        for field in ("hidden", "logits", "top", "choice"):
            code = partition([s.focus[pos-1][field] for s in arms])
            if code != "AAAAA":
                groups.setdefault(field, {}).setdefault(code, []).append(pos)
    return groups


def compare(t, arms, steps=849):
    """Count every step x layer x state kind x rank exactly once per pair."""
    need(len(arms) == len(ORDER) and len({id(a) for a in arms}) == len(arms))
    pairs = list(combinations(range(5), 2))
    names = {(i, j): ORDER[i]+"_"+ORDER[j] for i, j in pairs}
    stats = {}
    for a in arms:
        need(len(a.layout) == len(a.outputs) == len(a.drafts) == steps and
             len(a.ranks) == len(a.maps) == 4 and len(a.focus) == len(a.events) == 512 and
             all(len(q) == steps for q in [*a.ranks, *a.maps]))
    for i, j in pairs:
        need(t.common(arms[i], arms[j]) == (steps, None))
        stats[names[i, j]] = dict(first=None, by_kind=Counter(), by_window=Counter(),
                                  by_step=Counter(), first_822=None)
    windows = {key: dict(changed=0, single_against_four=Counter(), partitions=Counter())
               for key in ("pre822", "822_831", "post831")}
    early = []
    for h in range(steps):
        step = h+1
        w = bucket(step)
        layers = [[a.ranks[r][h].states for a in arms] for r in range(4)]
        need(all(type(v) is bytes and len(v) == 32*len(LAYERS) for row in layers for v in row))
        differing = {r: row for r, row in enumerate(layers) if len(set(row)) > 1}
        if not differing:
            continue
        for c, (layer, kind) in enumerate(LAYERS):
            for rank, row in differing.items():
                code = partition([v[c*32:(c+1)*32] for v in row])
                if code == "AAAAA":
                    continue
                hit = dict(step=step, layer=layer, field=kind, rank=rank, partition=code)
                window = windows[w]
                window["changed"] += 1
                window["partitions"][code] += 1
                sole = odd(code)
                if sole:
                    window["single_against_four"][sole] += 1
                if step < 822:
                    early.append(hit)
                for i, j in pairs:
                    if code[i] == code[j]:
                        continue
                    data = stats[names[i, j]]
                    data["by_window"][w] += 1
                    data["by_kind"][kind] += 1
                    data["by_step"][step] += 1
                    data["first"] = data["first"] or hit
                    if step == 822:
                        data["first_822"] = data["first_822"] or hit
    request = focus(t, arms)
    for (i, j), name in names.items():
        data = stats[name]
        data["focus"] = {}
        for field in ("hidden", "logits", "top", "choice"):
            ids = [p for code, positions in request.get(field, {}).items()
                   if code[i] != code[j] for p in positions]
            data["focus"][field] = dict(count=len(ids), first=min(ids) if ids else None)
        counts = t.differences(arms[i], arms[j], LAYERS, steps)[2]
        need(all(data["by_kind"][k] == v["changed_rank_layer_hashes"] for k, v in counts.items()))
    return dict(order=ORDER, steps=steps, compared_per_pair=steps*4*len(LAYERS), pairs=stats,
                windows=windows, early=early, request20_partitions=request,
                request20_positions=512, **FLAGS)


def review(d):
    seals(d)
    t, arms = four(d)
    arms.append(fifth(d, t))
    result = compare(t, arms)
    seals(d)
    return dict(result, complete=True, original_s79_exit=1, s79_diagnostic_exit=2,
                scope="Only active target writes and request-20 samples. Letters denote equality "
                      "within one item only. One-based steps and positions, zero-based layers "
                      "and ranks. A unique value does not identify a cause or correct answer.")


def read_only(event, args, scratch=None):
    # obs_entry.expected renders a transient site in TemporaryDirectory().
    # On Linux shutil.rmtree unlinks entries relative to an open directory.
    if event in ("os.rename", "os.link", "os.symlink"):
        raise PermissionError("mutation during read-only review")
    if event == "open":
        if not args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND):
            return
        fd = -1
    elif event in ("os.remove", "os.rmdir", "os.mkdir", "os.chmod", "os.chown"):
        fd = args[-1] if args else -1
    else:
        return
    if scratch is None or isinstance(args[0], int):
        raise PermissionError("missing private render path")
    path = Path(os.fsdecode(args[0]))
    if not path.is_absolute() and fd is not None and fd != -1:
        path = Path(os.readlink("/proc/self/fd/" + str(fd))) / path
    path = path.resolve()
    if scratch not in path.parents and not (event == "os.rmdir" and path == scratch):
        raise PermissionError("outside private render path")


def main():
    try:
        need(len(sys.argv) == 2)
        with redirect_stdout(StringIO()):
            data = review(Path(sys.argv[1]).resolve(strict=True))
        raw = encoded(data).decode()
        need(not re.search("[0-9a-f]{64}", raw, re.I))
        print(raw, end="")
        return 0
    except Exception as exc:
        frames = []
        tb = exc.__traceback__
        while tb:
            frames.append([Path(tb.tb_frame.f_code.co_filename).name, tb.tb_lineno])
            tb = tb.tb_next
        print(json.dumps(dict(**FLAGS, complete=False, error=type(exc).__name__, frames=frames)))
        return 1


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    with tempfile.TemporaryDirectory(prefix="tw91-") as tmp:
        root = Path(tmp).resolve(strict=True)
        tempfile.tempdir = str(root)
        sys.addaudithook(lambda event, args: read_only(event, args, root))
        sys.exit(main())
