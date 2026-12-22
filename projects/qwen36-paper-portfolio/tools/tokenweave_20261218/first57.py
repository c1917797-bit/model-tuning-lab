"""S57. Run on the evidence host only: python3 -B first57.py D [--pair free41 native50].

Read sealed Q64 traces. Never import the deployed observer or run a service.
An exit of 0 means the readback completed, even when the comparisons failed.
No IDs, score values, prompts, content digests or raw traces in the output.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace as NS

LENGTH = 65536
KEYS = ["warmup-00", "warmup-01"] + ["request-%02d" % i for i in range(32)]
MEASURED = KEYS[2:]
FOCUS = ("request-01", "request-23")
ANCHORS = (0, *range(7167, LENGTH, 7168), 65408, 65535)
W = "tw38-oracle.PYEzbwtI"
# Owner, role, directory of evidence, full listing pin, audit filename and pin.
BIND = {
    "A": ("q64cap-A-natural02.yGux2Bo8", "native", "pressure02",
          "b781155b784eeb699f7558ce258375b29c63e65bcc787842f5b091c44d51bc6f",
          "capacity_checked.json", "2c22ea7ca96052ceac82d92adbadb77d8f1c59fd0f06651127aa5fda7bdb6a7b"),
    "m53": ("tw53-m1.wDAnx3gO", "candidate", "tw53-timing.IG1UuPCn",
            "d153f50eccf0d10dfb1f9e3e35d8622b16a04060819c70897027e96d7b9b7608",
            "http.json", "2da75282ff6683b0e1eb5d1d29ad7ca14e46cd24a9b44ae13d2786a341070ea0"),
    "native27": ("tw27-a64.dBUWCdn5", "Aobs", "tw19wd",
                 "9d8bd13046c9799790c58f31ae9f430bfed461711e602f8658d48087a5552dcd",
                 "tw27-a64-audit.json", "393cbac910b042bfdc175ac1fed005472082c9e580b90f0fee2b2dc9bfe654a3"),
    "native38": ("tw38-statea.UOtTjDRv", "Aobs", W,
                 "d98eb913126cb50b91f565ba0480981e83b36154d6379d073db4692e63f4ca69",
                 "tw38-statea-audit.json", "05de29a0d04c645d84af0ca1d65f26dee068939fc865b02107423647b12e4e71"),
    "free38": ("tw38-stateb.4WBgRcpg", "Bobs", W,
               "4b592f924438b1a5de37487c898e2745e234c06342df77b88dd538467257fd06",
               "tw38-stateb-audit.json", "09d4bf77333ad0739376d2bbd35675156fe69c7753cbf60f8cfdad164c809e93"),
    "free41": ("tw41-c3b.DLbb60jg", "Bobs", "tw41-cache.7FXX4Eoi",
               "b50e118edf5000b25e7ff8321c51b2fe67d7fb8f6b0cd06ffa4f8ce81e01f77c",
               "tw41-c3b-audit.json", "3eecc9ac30064c0df8c11aa01dfb02ad7e4e350a0f512192c37fdbe1137cf721"),
    "native50": ("tw50-r2.0W2qwUEZ", "Aobs", "tw50-pool.BbVXhHoA",
                 "63302e207776d90653235e6e201b8c8bed29af18023f59c048d44ab25be01a9b",
                 "audit.json", "a9d7335fd2e48fa165c932fb93372a85715dd167152e61c149c2ad14341592b9"),
}
OBSERVED = tuple(BIND)[2:]
PAIRS = (("native27", "native38"), ("native38", "free38"), ("native38", "free41"),
         ("free38", "free41"), ("free41", "native50"), ("native38", "native50"))
PINS = {
    "free_compare.py": "aac0d79a2a4dcba595741bbcb295e3806f78865d07a4df8001cfb584c9896325",
    "first22_probe.py": "93e7f6715fffa2f9b12f6fb1298ecfd0944f1bf39c045294e08ea111c5717696",
    "probe23.py": "0e56fd106358106348c2d27ba6daaf2d671ed38dc06d5a339001484b7a32edfd",
    "probe23_fx.py": "9b877ddf5bf7c95c86229f90dfcf95f17b8721a73e5dcf166ea80a58166a6152",
    "audit_observe.py": "eb460aaa8eafe66306d4f8a4c7397c411ddc9e3412140309ff44f5b91a04e004",
    "q64_audit.py": "4d91224c28c40eee0e5d59e54bf9ad5aa157847ddef361b8bb9f7625a2f547e4",
    "tw_observe.py": "98c23b009a3acf48a10e667ee0edf218053981ca4433fdb11a9268f2a6b7310e",
}


class Invalid(Exception):
    """Only fixed, non-private diagnostic labels."""


def need(ok, label):
    if not ok:
        raise Invalid(label)


def pinned(path, pin):
    need(path.is_file() and not path.is_symlink(), "missing seal or reader " + path.name)
    raw = path.read_bytes()
    need(hashlib.sha256(raw).hexdigest() == pin, "seal or reader changed " + path.name)
    return raw


def readers(wd, paper):
    for name, pin in PINS.items():
        pinned(wd/name, pin)
    sys.path[:0] = [str(wd), str(paper)]
    import probe23 as p
    import audit_observe as obs
    for name in PINS:
        need(Path(sys.modules[name[:-3]].__file__).resolve() == wd/name, "reader origin " + name)
    need(obs.fc.KEYS == KEYS and p.fx.ANCHORS23 == ANCHORS, "request or anchor mapping")
    return p, obs


def transport(root, obs):
    client = root/"client"
    read = obs.fc.read
    s = read(client/"CLIENT_RESULT.json")
    need(s["arm"] == root.name and s["diagnostic_only"] is True and not s["error"]
         and s["concurrency"] == 32 and len(s["warmups"]) == 2 and len(s["measured"]) == 32,
         "client identity or completeness")
    cases = {}
    for i, (key, summary) in enumerate(zip(KEYS, s["warmups"]+s["measured"])):
        path = client/key
        row = obs.fc.case(path, summary, LENGTH, i >= 2)
        prompt = read(path/"request.json")["prompt"]
        need(len(prompt) == LENGTH, "prompt length")
        cases[obs.token_hash(prompt)] = row
    rows = list(cases.values())
    release = s["release_ns"]
    need(len(rows) == len({x["response"] for x in rows}) == 34 and
         obs.fc.sha("".join(x["request"] for x in rows).encode()) == obs.fc.INPUTS[LENGTH][1],
         "frozen inputs or response identity")
    need(rows[0]["end"] <= rows[1]["submit"] <= rows[1]["end"] <= release
         <= min(x["submit"] for x in rows[2:]) and
         max(x["submit"] for x in rows[2:]) < min(x["first"] for x in rows[2:]), "release barrier")
    return cases


def cohorts(frames, cases):
    # Reconstruct logical inputs only. Equal past outputs and sampled draft do
    # not prove equal hidden states, actual KV bytes or equal reduction order.
    result = {k: [] for k in cases}
    for frame in frames:
        if not any(row[1] < LENGTH for row in frame["rows"]):
            continue
        peers = []
        for (k, start, q, drafts), choice in zip(frame["rows"], frame["results"]):
            emitted = 0 if start < LENGTH else start-LENGTH+1
            need(0 <= emitted < 512 and (choice[-1] is not None) == bool(drafts), "peer input")
            peers.append((k, start, q, drafts, tuple(cases[k]["ids"][:emitted]), choice[-1]))
        frozen = tuple(peers)
        for k, start, *_ in peers:
            if start < LENGTH:
                result[k].append(frozen)
    return result


def observe(root, cases, plan, summary, p, obs):
    env = plan["plugin_env"]
    ordered = root.parent.name == BIND["native50"][0]
    need(bool(env.get("Q38_WAVE")) == ordered and
         (env.get("Q38_WEAVE_MODE") == "measure") == (root.name == "Bobs"), "diagnostic role")
    source = plan["plugin_hashes"]["tw_observe.py"]
    observer = pinned(root/"site/tw_observe.py", source)
    log = "\n".join((root/("server."+k)).read_text(errors="replace") for k in ("stdout", "stderr"))
    series = [tuple(map(int, m)) for m in obs.fc.FRAME.findall(log)]
    need(series and all(y[0] == x[0]+1 for x, y in zip(series, series[1:]))
         and "FULL_DECODE_ONLY" in log and re.search("graph captur|capturing.*graph", log, re.I),
         "engine coverage")
    frames, pids, pins = obs.trace(root/"q38_observe", LENGTH, source)
    events, _, _, meta = obs.bind(frames, cases, LENGTH, [x[1:] for x in series])
    rows = list(cases.values())
    layout = [f["rows"] for f in frames]
    need(pins == summary["trace_sha256"] and summary["owner"] == root.parent.name
         and summary["layout_sha256"] == obs.fc.sha(json.dumps(layout, separators=(",", ":")).encode())
         and summary["sse_set_sha256"] == obs.fc.sha("".join(x["sse"] for x in rows).encode())
         and summary["matched_http_tokens"] == meta["matched_http_tokens"] == 34*512,
         "archived sampler or SSE")
    if root.name == "Bobs":
        for rank, pid in enumerate(pids):
            path = root/"q38_weave"/("rank-%d.jsonl" % rank)
            head = json.loads(path.read_bytes().splitlines()[0])
            need(head["pid"] == pid and head["rank"] == rank and head["physical"] == rank+2
                 and head["source"] == plan["plugin_hashes"]["tw_live.py"], "candidate PID")
    arm = dict(summary=summary, rows=rows, events=list(events.values()), layout=layout)
    # The complete externally pinned inventory includes the actual deployed
    # bytes. Bind those to ENTRY_PLAN, the TP4 sampler + both probe headers.
    # Do not execute that source or invoke a launcher with historical defaults.
    first = p.private(p.free.first.audit, render=lambda _: observer)(root, arm)
    info, proj = p.private(p.projection, OBSERVER=source)(root, arm, first)
    need(first["trace_sha256"] == summary["first_trace_sha256"] and info == summary["projection"],
         "first22 or probe23 seal")
    need(set(proj) == {(k, i) for k in KEYS for i in ANCHORS}, "incomplete anchor grid")
    peer = cohorts(frames, cases)
    order = list(dict.fromkeys(row[0] for frame in layout for row in frame))
    records = first["records"]
    for k, prompt in zip(KEYS, cases):
        r = records[k]
        need(r["prompt"] == prompt and len(peer[prompt]) == len(r["history"]), "prompt map")
        r["peers"] = peer[prompt]
        r["worker"] = order.index(prompt)-2
    need(sorted(records[k]["worker"] for k in MEASURED) == list(range(32)), "worker order")
    return records, proj


def reopen(d, name, p, obs):
    owner, role, location, seal, report, pin = BIND[name]
    stage, parent = d/location, d.parent/owner
    root = parent/role
    need(not any(x.is_symlink() for x in (stage, parent, root)), "linked owner or stage")
    listing = stage/(owner+".evidence")
    pinned(listing, seal)
    doc = json.loads(pinned(stage/report, pin))
    obs.svc.closed(parent)
    obs.svc.check_list(parent, listing, full=True)
    read = obs.fc.read
    plan = read(root/"ENTRY_PLAN.json")
    need(read(root/"cleanup.json") == dict(pid=read(root/"pid.json")["pid"], server_exit=0),
         "server cleanup")
    cases = transport(root, obs)
    output = NS(rows=dict(zip(KEYS, cases.values())))
    if name in OBSERVED:
        summary = doc["Aobs" if name == "native27" else "observed"]
        output.first, output.proj = observe(root, cases, plan, summary, p, obs)
    else:
        need(not any((root/k).exists() for k in ("q38_observe", "q38_first22", "q38_projection23"))
             and not plan.get("profiling") and doc["prompts_sha"] == obs.svc.FROZEN, "timing arm")
        if name == "m53":
            pin = "ddaafb225d31611e73d19bccca6d5feb34279bd87a9b8135042f0775f6133b33"
            v = json.loads(pinned(stage/"verdict.json", pin))
            need(doc["mode"] == "measure" and doc["manifest_sha256"] == seal
                 and v["owner"] == doc["owner"] == owner and v["audit_exit"] == 2
                 and not v["observer"] and not v["profiling"] and not v["formal"], "S53 verdict")
            output.http = doc
    return output


def first_difference(x, y):
    need(x["request"] == y["request"] and len(x["ids"]) == len(y["ids"]) == 512, "stream identity")
    return next((i for i, (a, b) in enumerate(zip(x["ids"], y["ids"]), 1) if a != b), None)


def emissions(arms):
    ref = arms["m53"]
    table = {k: {name: first_difference(ref.rows[k], arm.rows[k])
                 for name, arm in arms.items() if name != "m53"} for k in KEYS}
    diff = [dict(key=k, first_difference=table[k]["A"]) for k in KEYS if table[k]["A"] is not None]
    need(ref.http["first_differences"] == diff and ref.http["exact_streams"] == 34-len(diff)
         and ref.http["measured_exact"] == sum(table[k]["A"] is None for k in MEASURED),
         "S53 archived differences")
    return table


def ranks(a, b):
    need(len(a) == len(b) == 4, "incomplete TP4")
    return [i for i, (x, y) in enumerate(zip(a, b)) if x != y]


def anchor(a, b):
    x = ranks(a["inputs"], b["inputs"])
    o = ranks(a["local_sums"], b["local_sums"])
    # projection() has already required the post-reduction digest to be
    # identical across all ranks separately in each arm.
    y = [] if a["reduced"] == b["reduced"] else [0, 1, 2, 3]
    stage = "input" if x else "local" if o else "reduction" if y else "equal"
    left, right = a["loc"], b["loc"]
    return dict(first=stage, input_ranks=x, before_ranks=o, after_ranks=y,
                same_row=left["row"] == right["row"], same_height=left["total"] == right["total"],
                same_local_row=left["local"] == right["local"],
                same_effective_height=left["length"] == right["length"])


def placement(x, y):
    def chunks(r):
        return [(a, b) for a, b, *_ in r["history"]]

    def rows(r):
        return [[item[:4] for item in frame] for frame in r["peers"]]

    def shape(r):
        return [[item[2:4] for item in frame] for frame in r["peers"]]

    return dict(worker_order=x["worker"] == y["worker"], cuts=chunks(x) == chunks(y),
                placement=x["history"] == y["history"], shape=shape(x) == shape(y),
                ordered_membership=rows(x) == rows(y), logical_context=x["peers"] == y["peers"],
                final_row_count=x["query_rows"] == y["query_rows"], final_slot=x["slot"] == y["slot"],
                final_context=x["peers"][-1] == y["peers"][-1],
                score_row=x["flat"] == y["flat"], score_height=x["score_rows"] == y["score_rows"])


def pair(left, right, key):
    x, y = left.first[key], right.first[key]
    p = first_difference(left.rows[key], right.rows[key])
    need(x["prompt"] == y["prompt"] and (x["choice"] != y["choice"]) == (p == 1), "sample vs SSE")
    diff = {i: anchor(left.proj[key, i], right.proj[key, i]) for i in ANCHORS}
    first = next((i for i in ANCHORS if diff[i]["first"] != "equal"), None)
    clean = [i for i, a in diff.items() if a["first"] == "reduction"]
    return dict(same=placement(x, y), first_output_diff=p,
                same_hidden=x["hidden"] == y["hidden"], same_logits=x["logits"] == y["logits"],
                same_first=x["choice"] == y["choice"], same_top1=x["top1"] == y["top1"],
                first_changed_anchor=first, first_stage=diff[first]["first"] if first is not None else "equal",
                reduction_only=clean, changed_anchors={i: a for i, a in diff.items() if a["first"] != "equal"},
                counts=Counter(a["first"] for a in diff.values()), at_zero=diff[0])


def one_side(arm, key):
    r = arm.first[key]
    loc = arm.proj[key, 0]["loc"]
    return dict(worker_order=r["worker"], chunks=len(r["history"]), zero=loc,
                last=arm.proj[key, LENGTH-1]["loc"], sampler_step=r["step"], slot=r["slot"],
                score_row=r["flat"], score_height=r["score_rows"], tied=r["margin"] == 0,
                selected="top1" if r["choice"] == r["top1"] else
                         "top2" if r["choice"] == r["top2"] else "other")


def aggregate(rows):
    counts = Counter()
    for r in rows.values():
        counts.update(r["counts"])
    need(len(rows) == 32 and sum(counts.values()) == 384, "comparison coverage")
    return dict(anchors=counts, at_zero=Counter(r["at_zero"]["first"] for r in rows.values()),
                same={k: sum(r["same"][k] for r in rows.values()) for k in rows[MEASURED[0]]["same"]},
                comparable_local=counts["equal"]+counts["reduction"],
                requests_reduction_only_anchor=sum(bool(r["reduction_only"]) for r in rows.values()),
                changed_first_with_reduction_anchor=[k for k, r in rows.items()
                                                     if not r["same_first"] and r["reduction_only"]],
                same_hidden=sum(r["same_hidden"] for r in rows.values()),
                same_logits=sum(r["same_logits"] for r in rows.values()),
                changed_first=[k for k, r in rows.items() if not r["same_first"]],
                exact_512=sum(r["first_output_diff"] is None for r in rows.values()))


def report(arms, pairs, view="all"):
    table = emissions(arms)
    observers = [name for name in arms if name in OBSERVED]
    results = {a+"/"+b: {k: pair(arms[a], arms[b], k) for k in MEASURED} for a, b in pairs}
    out = dict(diagnostic_only=True, formal=False, performance_credit=False, causal_attribution=False,
               numerical_gate_passed=False, s53_original_audit_exit=2,
               owners={name: BIND[name][0] for name in arms},
               notes=["A and m53 have SSE only. Same choices across owners do not identify their internal states.",
                      "native50 is ordered replay with 892 blocks, not a free native run.",
                      "Layer 0 O projection, 12 sparse anchors. No KV, GDN or reduction-tree reconstruction.",
                      "Slots, worker order, query rows and prompt anchors are zero-based. Steps and outputs are one-based.",
                      "Logical context compares ordered prompt identity, span, drafts and preceding committed IDs.",
                      "reduction_only requires equal input and local output on all four ranks at that anchor."],
               m53_vs={n: dict(warm_exact=sum(table[k][n] is None for k in KEYS[:2]),
                               exact_512=sum(table[k][n] is None for k in MEASURED),
                               changed_first=[k for k in MEASURED if table[k][n] == 1])
                       for n in table[KEYS[0]]},
               comparisons={k: aggregate(v) for k, v in results.items()})
    if view in ("rows", "all"):
        out["row_columns"] = ["first_changed_anchor", "first_stage", "reduction_only_count",
                              "same_placement", "same_logical_context", "same_hidden", "same_logits", "same_first"]
        out["rows"] = {}
        for k in MEASURED:
            cells = {}
            for tag, rows in results.items():
                r = rows[k]
                cells[tag] = [r["first_changed_anchor"], r["first_stage"], len(r["reduction_only"]),
                              r["same"]["placement"], r["same"]["logical_context"],
                              r["same_hidden"], r["same_logits"], r["same_first"]]
            out["rows"][k] = dict(first_output_diff_vs_m53=table[k], pairs=cells)
    if view in ("all", "focus", *FOCUS):
        out["focus"] = {}
        for k in (FOCUS if view in ("all", "focus") else [view]):
            out["focus"][k] = dict(first_output_diff_vs_m53=table[k],
                                   observation={n: one_side(arms[n], k) for n in observers},
                                   pairs={tag: rows[k] for tag, rows in results.items()})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("D", type=Path)
    parser.add_argument("--pair", nargs=2, choices=OBSERVED)
    parser.add_argument("--view", choices=("all", "summary", "rows", "focus", *FOCUS), default="all")
    args = parser.parse_args()
    stage = "readers"
    try:
        d = args.D.resolve(strict=True)
        p, obs = readers(d/"tw19wd", d/"tw22paper")
        pairs = [tuple(args.pair)] if args.pair else PAIRS
        need(all(a != b for a, b in pairs), "same owner")
        arms = {}
        for stage in ("A", "m53", *(args.pair or OBSERVED)):
            arms[stage] = reopen(d, stage, p, obs)
        stage = "comparisons"
        output = report(arms, pairs, args.view)
        print(json.dumps(output, allow_nan=False, separators=(",", ":")))
    except Exception as exc:
        # Never pass through JSON fragments, receipt values or host paths.
        frame = exc.__traceback__
        while frame.tb_next:
            frame = frame.tb_next
        code = Path(frame.tb_frame.f_code.co_filename).name
        print(json.dumps(dict(stage=stage, status="incomplete_evidence", formal=False,
                              error=str(exc) if isinstance(exc, Invalid) else type(exc).__name__,
                              source=code, line=frame.tb_lineno)))
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
