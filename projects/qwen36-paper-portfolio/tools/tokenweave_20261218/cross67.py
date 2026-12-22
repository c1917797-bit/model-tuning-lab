"""Read the four closed Q32 arms on the original evidence host.

env -u PYTHONPATH ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 python3 -B cross67.py "$D"
Exit 0 means the review ran. Original numerical exits remain unchanged.
No device access, response replay, output files or release decisions.
"""
from contextlib import contextmanager, redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace as NS


S63 = "tw63-trace.Hwr3YIqK"
S64 = "tw64-row.m7Tzym6M"
TRACE = "e06e7469b53aca6d9de6aa42e53fed680272377f88689cd2b7566fa7f030b113"
HISTORY = "c9fe78a2bb6066249cbd691c15d293967005fd03f64f6adab52ccb93b23736f0"
LAUNCH = "7dd71cf2b7b6026e2ca71294dbca028a21a16cc919a7bc431f5e789eae6baab9"
PLAN = "dc881a848134f32801bd26029ed32dcb606a60e134db70318f74e50dc96fc239"
START = {"Aobs": "608ca3c8b8dd54ecd488078fb25c19cd17dfd3d710b6a4e248e76e0c577d32dd",
         "Bobs": "e482c524bcbbade414846f9d6c0e5f0b545bb8699cd795105281dbde87f01deb"}
MAIN = {"Aobs": "tw64-r1a.2fDZ5e7U", "Bobs": "tw64-r1b.uFtvaxbh"}
NATIVE = {"SHA256SUMS": "d9e1a0e671c76471c3dd2f4f379d9f8d039b34b01f7329b95eb3c2e74669f452",
          "Aobs.json": "b81022a849bc56f108eb5259ff143516b0d227f9fccfc489cf0dd44f293c64a3",
          "Aobs.evidence": "33f082d816904046699d0e99a4ecbbcfd2d77c899e201495037dd473488fb804"}
KEYS = ("A60", "B62", "A64", "B64")
EARLY = ((805, 46, "ssm"), (807, 5, "ssm"), (812, 48, "ssm"))
PIVOT = ((822, 12, "ssm"), (822, 12, "conv"), (822, 15, "k"), (822, 15, "v"))
FLAGS = dict(formal=False, numerical_gate_passed=False, full_state_credit=False,
             timing_authorized=False, causal_attribution=False, kernel_reads_observed=False,
             same_arm_same_probe=False, original_timing_protocol=False)


def need(ok):
    if not ok:
        raise ValueError("incomplete or inconsistent S67 evidence")


def raw(path):
    need(path.is_file() and not path.is_symlink() and path.resolve(strict=True) == path)
    return path.read_bytes()


def pin(path):
    return sha256(raw(path)).hexdigest()


def terminal(d):
    root = d / S64
    status = raw(root/"relay64/exit")
    need(status in (b"0\n", b"2\n") and raw(root/"Bobs.exit") == status
         and raw(root/"Aobs.exit") == b"0\n"
         and raw(root/"relay64/identity").split() == [b"2156636", b"703236227"]
         and pin(root/"launch.sha256") == LAUNCH and pin(root/"plan.json") == PLAN)
    log = raw(root/"relay64/log").splitlines()
    owners, seals = {}, {}
    for role, expected in MAIN.items():
        stamp = root/(role+".start")
        need(pin(stamp) == START[role])
        name = json.loads(raw(stamp))["owner"]
        need(name == expected)
        owner = d.parent/name
        need(list(d.parent.glob(name.split(".")[0]+".*")) == [owner]
             and raw(owner/"exit_code").strip() == b"0")
        for path in (stamp, root/(role+".evidence"), root/(role+".json"), owner/"SHA256SUMS"):
            digest = pin(path)
            line = (digest+"  "+path.name).encode()
            need(line in log and (path.name not in NATIVE or role != "Aobs" or
                                  digest == NATIVE[path.name]))
            seals[(role, path.name)] = digest
        owners[role] = owner
    return owners, int(status), seals


def side(t, cache, f, owner, role, view, data):
    need(data["summary"]["owner"] == owner.name and
         len(view.focus) == len(view.arm["events"][22]) == 512)
    maps = t.tables(owner/role, cache, data)
    return t.side(view, data, maps, f.t.batches)


def old_arms(d, t):
    need(t.terminal(d) == 2 and pin(d/S63/"report.json") == HISTORY)
    bundle = t.reopen(d, 2)
    r, a, b, x, y, report, names = bundle
    # Reuse the two independently opened views for the original S63 review.
    old = r.private(t.review, reopen=lambda stage, status: bundle)(d)
    t.existing(d/S63/"report.json", r.encoded(old))
    need(old["depth_accounting"] == [True, True] and report["diagnostic_exit"] == 2)
    # S62 checked the S60 inventory, original exit and native summary. Also
    # reproduce S60's historical S42 comparisons from their original owners.
    s = r.s
    materialize = r.private(s.materialize, once=t.existing)
    ctx = r.private(s.configure, materialize=materialize)(d/"pressure02", "Aobs")
    read = r.private(s.reopen, once=t.existing)
    historic = r.private(s.audit, reopen=read)(d/"pressure02", {"Aobs": ctx},
                                               "Aobs", d.parent/t.A)
    t.existing(d/t.S60/"Aobs.json", r.encoded(historic))
    need(historic["diagnostic_exit"] == 2 and historic["cache"] == x["summary"])
    arms = [side(t, r.cache41, r.f, d.parent/name, role, view, data)
            for name, role, view, data in ((t.A, "Aobs", a, x), (t.B, "Bobs", b, y))]
    return arms, names, r.cache41.LAYERS, ctx.env_sha


@contextmanager
def local_readers(root):
    # S64 contains its own S60/S62 helpers. Their __file__, cache41 imports
    # and any digest checks must resolve to that tree while auditing S64.
    modules = ("state60", "state62", "state64", "free59", "port58", "depth62",
               "cache41", "row64", "compare64")
    saved = {k: sys.modules[k] for k in modules if k in sys.modules}
    old_path = sys.path[:]
    try:
        for key in modules:
            sys.modules.pop(key, None)
        sys.path.insert(0, str(root))
        import state64
        import compare64
        need(all(Path(sys.modules[k].__file__).resolve() == root/(k+".py") for k in modules))
        yield state64, compare64
    finally:
        sys.path[:] = old_path
        for key in modules:
            sys.modules.pop(key, None)
        sys.modules.update(saved)


def new_arms(d, t, receipt, names, layers, env):
    owners, status, _ = receipt
    root, helpers = d/S64, d/"pressure02"
    # Check the stage manifest before loading any helper from this tree.
    import free42
    free42.check_list(root, root/"launch.sha256", full=False)
    with local_readers(root) as (m, c):
        need(m.b.cache41.LAYERS == layers == c.LAYERS)
        materialize = m.private(m.materialize, once=t.existing)
        ctx, plans = m.private(m.pair, materialize=materialize)(helpers)
        t.existing(root/"plan.json", m.encoded(plans))
        parent = NS(**dict(vars(m.s), reopen=m.private(m.s.reopen, once=t.existing)))
        reopen = m.private(m.reopen, s=parent)
        arms, captured = [], {}
        for role, owner in owners.items():
            need(ctx[role].env_sha == env)
            view, data, summary, rows = reopen(ctx[role], owner, role)
            need(rows["names"] == names)
            captured[role] = (view, data, summary, rows)
            arms.append(side(t, m.b.cache41, m.f, owner, role, view, data))

        def reuse(context, owner, role):
            need(context is ctx[role] and owner == owners[role])
            view, data, summary, rows = captured[role]
            return view, data, dict(summary), rows

        audit = m.private(m.audit, reopen=reuse)
        for role, owner in owners.items():
            doc = audit(helpers, ctx, role, owner)
            t.existing(root/(role+".json"), m.encoded(doc))
            need(doc["diagnostic_exit"] == (status if role == "Bobs" else 0)
                 and not any(doc[k] for k in ("formal", "timing_authorized", "numerical_gate_passed")))
        return arms, evidence_rows(doc), doc["depth"]["ok"]


def evidence_rows(doc):
    # Preserve the S64 auditor's scope. First hit at a step is not every hit.
    rows = doc["rows"]
    hits = []
    for h in rows["first_by_step"]:
        if h["step"] not in (805, 807, 812, 822):
            continue
        need(re.fullmatch(r"request-[0-3]\d", h["request"]) and
             h["role"] in ("current", "draft", "history") and h["field"] in ("ssm","conv","k","v"))
        item = {k: h[k] for k in ("step", "layer", "field", "request", "rank", "role", "slot")}
        for label in ("A", "B"):
            info = h[label]
            item[label] = {k: info.get(k) for k in ("accepted", "next_step", "next_paired",
                            "next_depth", "state_expected", "matches_next_depth_slot")}
        item["both_skip_by_depth"] = h["role"] == "draft" and all(
            h[k]["accepted"] is False and h[k]["state_expected"] is False
            and h[k].get("next_paired") is True and h[k]["next_step"] == h["step"]+1
            and h[k].get("matches_next_depth_slot") is False for k in ("A", "B"))
        hits.append(item)
    return dict(paired_steps=rows["paired_steps"], changed_rows=rows["changed_rows"],
                first_at_selected_steps=hits, coverage="first changed row only at each listed step")


def channel(x, code, layers):
    step, layer, kind = code
    i = layers.index((layer, kind))*32
    result = tuple(r[step-1].states[i:i+32] for r in x.ranks)
    need(len(result) == 4 and all(len(v) == 32 for v in result))
    return result


def code_name(code):
    return "%d_L%d_%s" % code


def pair(t, a, b, layers):
    n, stop = t.common(a, b)
    changes, firsts, _ = t.differences(a, b, layers, n)
    targets = {}
    for code in EARLY + PIVOT:
        ranks = None
        if code[0] <= n:
            ranks = [r for r, (u, v) in enumerate(zip(channel(a, code, layers),
                                                       channel(b, code, layers))) if u != v]
        targets[code_name(code)] = ranks
    fields = ("hidden", "logits", "top", "choice")
    drift = {k: [] for k in fields}
    count = 0
    for pos in range(1, 513):
        x, y = t.spot(a, pos), t.spot(b, pos)
        if x != y or x["step"] > n:
            break
        count += 1
        for field in fields:
            if a.focus[pos-1][field] != b.focus[pos-1][field]:
                drift[field].append(pos)
    first = lambda i: changes[i-1][0] if i-1 in changes else None
    return dict(prefix=n, stopped_at=stop, first=firsts[0] if firsts else None,
                changed_steps=len(changes), changed_813_821=sum(i in changes for i in range(812,min(n,821))),
                first_822=first(822), differing_ranks=targets, compared_positions=count,
                focus={k: dict(first=v[0] if v else None, count=len(v)) for k,v in drift.items()})


def partition(values):
    # Local labels only. The same letter in another comparison is unrelated.
    groups = []
    code = ""
    for value in values:
        if value not in groups:
            groups.append(value)
        code += "ABCD"[groups.index(value)]
    return code


def joint(t, arms, layers, pairs):
    n = min(p["prefix"] for p in pairs.values())
    equivalence = {}
    for code in EARLY + PIVOT:
        if code[0] <= n:
            by_rank = zip(*(channel(x, code, layers) for x in arms))
            equivalence[code_name(code)] = [partition(v) for v in by_rank]
    limit = min(p["compared_positions"] for p in pairs.values())
    samples = {}
    for pos in (494, 495, 506, 512):
        if pos <= limit:
            samples[str(pos)] = dict(step=t.spot(arms[0], pos)["step"],
                **{k: partition([a.focus[pos-1][k] for a in arms]) for k in ("hidden", "logits")})
    native = pairs["A60_A64"]
    result = "unknown"
    if native["prefix"] >= 822 and native["compared_positions"] >= 495:
        x = t.spot(arms[0], 495)
        f = native["first_822"]
        if x["step"] == 822 and x["absolute_input"] == 33261 and x["slot"] == 11:
            seen = (f and f["layer"] == 12 and
                    all(native["differing_ranks"][code_name(c)] == [0,1,2,3] for c in PIVOT)
                    and all(native["focus"][k]["first"] == 495 for k in ("hidden","logits")))
            result = "seen_without_candidate" if seen else "not_reproduced_in_native_pair"
    return dict(prefix=n, equivalent_by_rank=equivalence, focus_samples=samples,
                native_822_L12_L15_and_495=result,
                meaning="Equal letters within one group mean equal whole-batch writes or one focus sample. "
                        "A repeated pattern does not imply the same mechanism. Probe overhead differs.")


def review(d):
    receipt = terminal(d)
    need(pin(d/S63/"trace63.py") == TRACE)
    sys.path.insert(0, str(d/S63))
    import trace63 as t
    need(Path(t.__file__).resolve() == d/S63/"trace63.py")
    old, names, layers, env = old_arms(d, t)
    new, rows, depth = new_arms(d, t, receipt, names, layers, env)
    arms = old + new
    pairs = {KEYS[i]+"_"+KEYS[j]: pair(t, arms[i], arms[j], layers)
             for i, j in ((0,1), (2,3), (0,2), (1,3), (0,3), (1,2))}
    overlay = joint(t, arms, layers, pairs)
    need(terminal(d) == receipt and t.terminal(d) == 2 and pin(d/S63/"report.json") == HISTORY)
    return dict(**FLAGS, complete=True, order=KEYS,
                owners=[t.A, t.B, *MAIN.values()], diagnostic_exits=[2,2,0,receipt[1]],
                steps=[len(s.layout) for s in arms], B64_depth_accounted=depth,
                pairs=pairs, joint=overlay, rows64=rows,
                scope="Only the aligned prefix of post-forward target writes and request-20 rank-0 samples. "
                      "No cross-probe row inference. Steps and positions one-based, layers and ranks zero-based.")


def main():
    try:
        need(len(sys.argv) == 2)
        with redirect_stdout(StringIO()):
            result = review(Path(sys.argv[1]).resolve(strict=True))
        text = json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False)
        need(not re.search("[0-9a-f]{64}", text, re.I))
        print(text)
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
    sys.exit(main())
