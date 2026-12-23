"""S89 CPU-only issue-order screen. Run python3 -B order89.py "$D".

G is one GateUp plus SwiGLU. O0..2 launch first. Preserve G, D, Q order
within each family and all six original SUM -> AddNorm chains. The replay
is a time proxy on four Q32 frames, with no numerical or service credit.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import median, mean
from types import ModuleType


SOURCE59 = "a779489e6c1d492f10fa05fc5c2ed4ba1ed86991ff40a27287c47fa3f54fb584"
REPORT59 = "5cb4e84fe04bed6a61024cdbcbb26e8dd546c5b3667e07b463a56edfa6b650ae"
REPORT61 = "f67c43352161fd422992fa6b91e78729b7d56af48cac91aa677af2536d15016b"
C, S61 = "GDGDGDQQQ", "GGDDGDQQQ"
CLOCKS = {"device":"burst_ms", "wall_proxy":"wall_ms"}
MODES = ("fixed", "optimistic")
TOL = 1e-8


def need(ok, msg):
    if not ok:
        raise ValueError("S89 " + msg)


def reader():
    path = Path(__file__).with_name("issue59.py")
    need(path.is_file() and not path.is_symlink(), "missing issue59")
    body = path.read_bytes()
    need(sha256(body).hexdigest() == SOURCE59, "issue59 source drift")
    mod = ModuleType("pinned59")
    mod.__file__ = str(path)
    exec(compile(body, mod.__file__, "exec"), vars(mod))
    return mod


q = reader()


def orders(prefix=""):
    if len(prefix) == 9:
        yield prefix
        return
    g, d, z = (prefix.count(k) for k in "GDQ")
    for allowed, op in ((g < 3, "G"), (d < g, "D"), (z < d, "Q")):
        if allowed:
            yield from orders(prefix+op)


ALL = tuple(orders())
need(len(set(ALL)) == len(ALL) == 42, "order inventory")


def graph(order):
    need(order in ALL, "illegal interleave")
    nodes = {}
    main = side = None
    for pos, letter in enumerate("OOO"+order):
        i = ("OOO"+order)[:pos].count(letter)
        for role in {"O":["o"], "G":["gate","act"], "D":["down"], "Q":["q"]}[letter]:
            key = role, i
            deps = [] if main is None else [main]
            if role in ("gate", "q"):
                deps.append(("ar", i if role == "gate" else i+3))
            if role in ("down", "act"):
                deps.append(("act" if role == "down" else "gate", i))
            need(all(p in nodes for p in deps), "missing producer")
            nodes[key] = list(dict.fromkeys(deps))
            main = key
            if role in ("o", "down"):
                ar = ("ar", i if role == "o" else i+3)
                nodes[ar] = [main] if side is None else [main, side]
                side = ar
    need([k[1] for k in nodes if k[0] == "ar"] == list(range(6)) and
         main == ("q", 2) and len(nodes) == 21, "incomplete graph")
    return nodes


GRAPHS = {o:graph(o) for o in ALL}
for tag, original in ((C, q.OLD), (S61, q.NEW)):
    need(list(GRAPHS[tag].items()) == list(original.items()), "S59 dependency drift")


def union(a, b, intervals):
    """Clip the union of HCCL intervals, excluding the AddNorm tails."""
    cursor, total = a, 0.
    for left, right in sorted(intervals):
        total += max(0., min(b, right)-max(left, cursor))
        cursor = max(cursor, right)
    return total


def prepare(lib, e, f):
    original, serial = lib.nodes(e), lib.nodes(f)
    need(list(original) == list(q.OLD) and all(original[k][2] == deps
         for k, deps in q.OLD.items()), "E dependency drift")
    durations = {}
    for key, (a, b, parents) in original.items():
        gap = a-max((original[p][1] for p in parents), default=0.)
        need(gap >= -q.EPS-TOL and b > a, "bad E gap")
        durations[key] = gap, b-a
    sums = [(a,b) for a,b,done in e["comm"]]
    need(len(sums) == 6 and all(a < b < done for a,b,done in e["comm"]), "HCCL clocks")
    gates = []
    for i in range(3):
        a,b,_ = original["gate", i]
        u,v,_ = serial["gate", i]
        gates.append((union(a,b,sums), max(0., b-a-(v-u))))
    return durations, [b-a for a,b in sums], gates, original["q", 2][1]


def replay(call, deps, optimistic):
    """No credit for newly exposed work or for a gate shortening its own window."""
    durations, widths, gates, before = call
    ends, sums, credits = {}, [], []
    for key, parents in deps.items():
        op, i = key
        gap, duration = durations[key]
        ready = max((ends[p] for p in parents), default=0.)
        start = ready+gap
        if op == "ar":
            sums.append((start, start+widths[i]))
        if op == "gate":
            # Any future SUM must wait for a later Down on this same main stream.
            # Use the full E duration here, including when a prior gate shortened.
            old, cap = gates[i]
            overlap = union(start, start+duration, sums)
            removed = max(0., old-overlap)
            saving = min(cap, removed) if optimistic and removed > TOL else 0.
            duration -= saving
            credits.append(saving)
        need(start >= -q.EPS and duration > 0 and isfinite(start+duration), "invalid projected time")
        ends[key] = start+duration
    delta = before-ends["q", 2]
    return (0. if abs(delta) < TOL else delta), credits


def slowest(before, gains):
    need(len(before) == len(gains) == 4, "rank count")
    after = [x-y for x,y in zip(before, gains)]
    need(all(isfinite(t) and t > 0 for t in before+after), "invalid burst")
    return (max(before)-max(after))/6


def batches(lib, records):
    need(len(records) == 4 and all(len(r["samples"]) == 14 for r in records), "frame coverage")
    result = []
    for i in range(2, 14):
        items = [r["samples"][i] for r in records]
        order = lib.ORDERS[(i-2)%4]
        need(all("".join(item["order"]) == order for item in items), "order drift")
        values = [item["values"] for item in items]
        lib.one_sample(values)
        clocks = {k:[v["E"][field] for v in values] for k,field in CLOCKS.items()}
        calls = [[prepare(lib,e,f) for e,f in zip(v["E"]["timeline"],v["F"]["timeline"])]
                 for v in values]
        need(len(calls) == 4 and all(len(r) == 6 for r in calls), "incomplete rank calls")
        result.append((order, clocks, calls))
    return result


def frame(batch, order):
    deps = GRAPHS[order]
    gains_by_gate = [[],[],[]]
    samples = {m:{k:[] for k in CLOCKS} for m in MODES}
    for _, clocks, ranks in batch:
        changes = {m:[] for m in MODES}
        for rank in ranks:
            gains = {m:0. for m in MODES}
            for call in rank:
                fixed, _ = replay(call, deps, False)
                best, credits = replay(call, deps, True)
                need(-TOL <= best-fixed <= sum(credits)+TOL, "double-counted gate gain")
                if order == C:
                    need(fixed == best == 0. and not any(credits), "C replay drift")
                for group,v in zip(gains_by_gate,credits):
                    group.append(v)
                gains["fixed"] += fixed
                gains["optimistic"] += best
            for m in MODES:
                changes[m].append(gains[m])
        for m in MODES:
            for k, times in clocks.items():
                samples[m][k].append(slowest(times,changes[m]))
    need(all(len(g) == 288 for g in gains_by_gate), "rank call coverage")
    result = dict(mean_gate_credit_ms=[mean(g) for g in gains_by_gate])
    for m in MODES:
        summary = {k:q.summarize(samples[m][k], [t[0] for t in batch]) for k in CLOCKS}
        for info in summary.values():
            info.pop("paired_ms")
        result[m] = dict(summary, clears_time_proxy=all(v["clears_proxy"] for v in summary.values()))
    return result


def observed(d, lib):
    folder, owner = d/"tw61-issue.Qm1FXqza", d.parent/"tw61-s1.rbb35DLy"
    for path, code in ((folder/"tw61-s1-exit","2"), (folder/"relay61"/"exit","2"),
                       (owner/"exit_code","0")):
        need(not path.is_symlink() and path.read_text().strip() == code, "S61 exit")
    doc = lib.read(folder/"tw61-s1-audit.json", REPORT61)
    need(doc["config"]["stage"] == "issue61" and doc["comparison"] == "goz_issue61_vs_goz"
         and doc["passed_frames"] == 0 and doc["exact_chain_checks"] == 2272 and
         len(doc["frames"]) == len(set(doc["ranks_sha256"])) == len(doc["ranks_sha256"]) == 4,
         "S61 identity")
    ranks = []
    for i,pin in enumerate(doc["ranks_sha256"]):
        r = lib.read(owner/"results"/f"rank-{i}.json",pin)
        need(r["rank"] == i and r["physical"] == i+2 and len(r["frames"]) == 8, "S61 rank")
        ranks.append(r["frames"][4:])
    result = []
    for j,f in enumerate(doc["frames"]):
        a = f["pairs"]["Z_vs_C"]
        need(f["rows"] == q.FRAMES[j][2], "S61 geometry")
        item = {}
        for clock, key in CLOCKS.items():
            saved = []
            for i in range(2,14):
                rows = [r[j]["samples"][i] for r in ranks]
                need(all("".join(x["order"]) == ("CZ" if i%2 == 0 else "ZC") for x in rows),
                     "S61 order")
                c,z = [max(x["values"][arm][key] for x in rows)/6 for arm in "CZ"]
                need(min(c,z) > 0 and isfinite(c+z), "S61 clock")
                saved.append(c-z)
            check = a["device" if clock == "device" else "wall"]
            need(abs(check["paired_ms_saved"]-median(saved)) < TOL and
                 check["wins"] == sum(x > 0 for x in saved), "S61 clock drift")
            item[clock.replace("_proxy","")] = median(saved)
        result.append(item)
    return result


def score(frames, mode):
    values = [f[mode][clock]["median_ms"] for f in frames for clock in CLOCKS]
    return (sum(f[mode]["clears_time_proxy"] for f in frames), min(values), mean(values))


def encode(data):
    return (json.dumps(data, sort_keys=True, allow_nan=False)+"\n").encode()


def screen(bundles, prior, real):
    need(len(bundles) == len(prior["frames"]) == len(real) == 4, "missing frames")
    results = {o:[frame(b,o) for b in bundles] for o in ALL}
    for entry,old,actual in zip(results[S61],prior["frames"],real):
        need(all(abs(entry["fixed"][k]["median_ms"]-old["conservative"][k]["median_ms"])
                 < TOL for k in CLOCKS), "S59 fixed replay drift")
        entry["S59_optimistic_ms"] = {k:old["optimistic"][k]["median_ms"] for k in CLOCKS}
        entry["S61_measured_ms"] = actual
        entry["optimistic_minus_observed_ms"] = {
            k:entry["optimistic"][k]["median_ms"]-actual[k.replace("_proxy","")] for k in CLOCKS}
    alternatives = sorted(set(ALL)-{C,S61})
    best = max(alternatives, key=lambda o:(score(results[o],"optimistic"),score(results[o],"fixed")))
    counts = {m:sum(score(results[o],m)[0] == 4 for o in alternatives) for m in MODES}
    def compact(o):
        return dict(order=o, frames=results[o],
                    frames_clearing_proxy={m:score(results[o],m)[0] for m in MODES})
    return dict(order_count=len(ALL), other_orders_clearing_all_proxies=counts,
                selection="among 40 alternatives maximize optimistic passed frames, then minimum "
                          "and mean across eight medians, then fixed equivalents, then lexical first",
                C=compact(C), S61=compact(S61), best_other=compact(best),
                all_scores_sha256=sha256(encode(results)).hexdigest())


def run(d):
    audit = d/"tw43-check.ZkyfGGwb"/"audit.json"
    owner = d.parent/q.OWNER
    lib = q.helper(audit.parent)
    prior = q.run(owner,audit)
    sealed = lib.read(d/"tw59-issue.n0hOiBrk"/"issue.json",REPORT59)
    need(sha256(encode(prior)).hexdigest() == REPORT59 and sealed == prior, "S59 recheck")
    real = observed(d,lib)
    ranks = [lib.read(owner/"results"/f"rank-{i}.json",pin)["frames"][4:]
             for i,pin in enumerate(prior["rank_sha256"])]
    result = screen([batches(lib,r) for r in zip(*ranks)], prior, real)
    return dict(result, source=sha256(Path(__file__).read_bytes()).hexdigest(),
                source59=SOURCE59, report59=REPORT59, report61=REPORT61,
                report43=q.AUDIT, rank_sha256=prior["rank_sha256"], frames=q.FRAMES,
                paired_samples_per_frame=12, timed_rank_calls_per_order=1152, threshold_ms=q.FLOOR,
                fixed="retain all E node durations and original gaps after readiness",
                optimistic="each GateUp saves min(positive E-F, reduction of SUM union within "
                           "unshortened E gate at projected start), no added overlap credit",
                limitations=["E host overhead fixed", "new contention and rank synchronization unknown",
                             "EF source order only", "no allocator measurement or Q64 coverage"],
                projected_only=True, formal=False, peak_gate_proven=False, model_claim=False,
                numerical_gate_passed=False, eligible_for_holdout=False, q64_measured=False)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("D",type=Path)
    print(encode(run(cli.parse_args().D)).decode(),end="")
