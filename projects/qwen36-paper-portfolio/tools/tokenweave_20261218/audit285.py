"""Read S252 and S284 without importing any worker extension or starting a server."""
from collections import Counter
import ast
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import subprocess as sp
import sys
import zipfile


LAUNCH = "2c8564d71bc40577df736601a106ce83c0a5be5cc7fcf468454a653d16a26a7d"
VTC = "d2ce2a3909234910a2c70d37caed13e121877308b1c5d0a9df6c74ab0ded1185"
QA = {
    "tw264-q64-017-i8cvvndz.tCfOPQVj": "5ddad33dab5d9b3b0c3f2e1eaa2d714ff56636cbe8adc51c71c5ed84b0475ad9",
    "tw264-q64-116-i8cvvndz.zsfUiExF": "03b812dec5fd390e015c49a42e1d13222d1c9d4e08cb4a3cda167adad39f3b9e",
}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def totals(src):
    require(sha256(src).hexdigest() == VTC, "VTC source")
    call, = [s.value for s in ast.parse(src).body if isinstance(s, ast.Assign)
             and isinstance(s.targets[0], ast.Name) and s.targets[0].id == "_VTC22_FULL48"]
    entries = ast.literal_eval(call.args[0])
    require(len(entries) == len(set(entries)) and all((a, b) == (0, s) for s, p, a, b in entries),
            "shape guard")
    return {s+p for s, p, _, _ in entries}


def align(frames, events):
    active = [(i, f) for i, f in enumerate(frames, 1) if f[0] and f[2]]
    require(len(active) == len(events), "number of mixed steps")
    aligned = {}
    for j, ((step, (p, c, d, g)), event) in enumerate(zip(active, events, strict=True), 1):
        require((event["step"], event["scheduled"], event["requests"], event["spec"]) ==
                (j, c+g, p+d, g-d) and d <= g <= 2*d, "mixed identity")
        aligned[step] = event
    return aligned


def counts(events, valid):
    misses = [r for r in events if r["scheduled"] not in valid]
    require(not any(r["hits"] for r in misses), "a discarded step had live writes")
    return dict(mixed=len(events), readbacks=sum(r["readbacks"] for r in events),
                outside_guard=sum(r["readbacks"] for r in misses),
                writes=sum(len(r["hits"]) for r in events))


def mixed(root, valid):
    ref = None
    for rank in range(4):
        path = root/"candidate/q38_weave/vtc22"/f"vtc22-{rank}.jsonl"
        events = [json.loads(row) for row in path.read_bytes().splitlines()]
        require(events[0]["sha"] == VTC and events[0]["mode"] == "measure" and
                all(x["rank"] == rank and x["event"] != "failure" for x in events), "worker")
        items = [{k: v for k, v in x.items() if k != "rank"} for x in events if x["event"] == "mixed"]
        require(items and all(not x["failed"] and x["step"] == j and len(x["calls"]) == 48
                              for j, x in enumerate(items, 1)), "mixed record")
        require(ref is None or ref == items, "cross-rank difference")
        ref = items
    return ref, counts(ref, valid)


def stability(trials, keys):
    require(len(trials) == 3 and len(keys) == len(set(keys)) > 0, "rounds")
    variants = [Counter(), Counter()]
    certain = []
    floor = outside = 0
    aa = Counter()
    for k in keys:
        aa0, bb0 = [[tuple(t[arm]["rows"][k]["ids"]) for t in trials] for arm in (0, 1)]
        for j, arms in enumerate((aa0, bb0)):
            variants[j][len(set(arms))] += 1
        floor += 3 - max(Counter(aa0).values())
        outside += sum(x not in aa0 for x in bb0)
        for i, j in combinations(range(3), 2):
            aa[f"{i+1}-{j+1}"] += int(aa0[i] == aa0[j])
        if len(set(aa0)) == 1:
            for i, (a, b) in enumerate(zip(aa0, bb0, strict=True), 1):
                if a != b:
                    require(len(a) == len(b), "length")
                    pos = next(p for p, (x, y) in enumerate(zip(a, b, strict=True), 1) if x != y)
                    certain.append(dict(key=k, round=i, first=pos))
    return dict(native=variants[0], release=variants[1], minimum_fixed_misses=floor,
                outside_native=outside, stable_misses=certain, native_pair_equal=aa)


def main(wheel, action):
    import control284 as driver
    c = driver.c
    q = driver.q
    here = Path.cwd()
    driver.fixed(LAUNCH)
    require(action in ("before", "after") and c.digest(wheel) == c.WHEEL, "arguments")
    with zipfile.ZipFile(wheel) as z:
        valid = totals(z.read("q38_weave/vtc22.py"))
    report = c.read(driver.B/"report64.json")
    trials = []
    rows = []
    seen = set()
    claim = c.read(driver.CLAIM)
    require(claim == c.read(here/"identity.json") and claim["launch"] == LAUNCH and
            claim["job"] == here.name and set(claim["plans"]) == set(driver.ROUNDS), "job")
    if action == "after":
        end = c.read(here/"terminal.json")
        require(not (here/"failure.json").exists() and set(end["results"]) == set(driver.ROUNDS),
                "incomplete controls")
    for i, (a, b) in enumerate(report["pairs"], 1):
        key = f"ctrl284-r{i}"
        arms = []
        for arm, rec in [("native", a), ("candidate", b)]:
            root = q.E/rec["owner"]/arm
            require(rec["round"] == i and q.runner.tree(root) == rec["tree"] and
                    c.CAPACITY(root, 64) == 924, "original arms")
            arms.append(c.n.order174.packets(root, 64, rec["receipt"]))
        native, free = arms
        delta = c.changes(native, free)
        require(delta["matched"] == report["free_schedule"][i-1]["measured_exact"] and
                claim["plans"][key]["source"] == c.digest(driver.B/f"q64-r{i}-b.json"), "original streams")
        trials.append((native, free))
        events, summary = mixed(q.E/b["owner"], valid)
        mapping = align(free["frames"], events)
        require(b["direct_calls"] == summary["writes"]*4, "write coverage")
        at = Counter()
        focus = []
        for v in delta["changes"]:
            step = v["candidate"]["step"]
            hit = mapping.get(step)
            require((hit is not None) == v["candidate"]["mixed"], "step kind")
            at["pure" if hit is None else "direct" if hit["hits"] else "fallback"] += 1
            if v["key"] == "request-17":
                focus.append(dict(change=v, vtc_step=hit and hit["step"],
                                  shape=hit and hit["shape"], writes=len(hit["hits"]) if hit else 0))
        out = dict(round=i, native=a["owner"], release=b["owner"], per_rank=summary,
                   changed=len(delta["changes"]), same_http_rank=c.n.order174.compare(native, free)["same_http_rank"],
                   first_change_step_kind=at, request17=focus)
        seen.update((a["owner"], b["owner"]))
        if action == "after":
            path = here/(key+".json")
            require(c.digest(path) == end["results"][key], "control result")
            raw = sp.check_output([sys.executable, "-B", "control284.py", "audit", LAUNCH, "64", key],
                                  cwd=here, timeout=500)
            require(raw == path.read_bytes(), "independent control readback")
            res = json.loads(raw)
            replay = c.n.order174.packets(q.E/res["owner"]/"native", 64, res["client"])
            # Check all prompt bindings, widths and IDs again from the sealed client receipts.
            exact = widths = changed = hits = 0
            for k in c.n.order174.fc.KEYS[2:]:
                x, y, z = [arm["rows"][k] for arm in (native, free, replay)]
                require(x["request"] == y["request"] == z["request"] and
                        len(x["ids"]) == len(y["ids"]) == len(z["ids"]) == 512, "stream")
                exact += y["ids"] == z["ids"]
                widths += y["widths"] == z["widths"]
                changed += x["ids"] != y["ids"] == z["ids"]
                hits += sum(u == v for u, v in zip(y["ids"], z["ids"], strict=True))
            cmp = res["three"]
            require((exact, widths, changed, hits) == (cmp["release_vs_control"], cmp["same_packet_widths"],
                    cmp["full_changed_streams_reproduced"], cmp["matched_tokens"]) and
                    cmp["response_control_exact"] and res["plan"] == claim["plans"][key], "witness")
            out.update(control=res["owner"], manifest=res["manifest"], three=cmp, receipt=c.digest(path))
            seen.add(res["owner"])
        rows.append(out)
    require(len(seen) == (9 if action == "after" else 6), "unique services")
    quality = {}
    for owner, pin in QA.items():
        root = q.L/owner
        require(c.digest(root/"SHA256SUMS") == pin, "QA pin")
        sp.run(["sha256sum", "--quiet", "-c", "SHA256SUMS"], cwd=root, check=True)
        quality[owner] = mixed(root, valid)[1]
    result = dict(report=driver.REPORT, rounds=rows, quality_per_rank=quality, launch=LAUNCH,
                  stability=stability(trials, c.n.order174.fc.KEYS[2:]), allowed_totals=sorted(valid),
                  control_complete=action == "after", formal=False, lossless=False, accepted=False)
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
