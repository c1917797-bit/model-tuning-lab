"""Offline phase budget for the two best historical diagnostic pairs on yyp.

Run with the original evidence directory D. Use iteration elapsed times, not
device utilization, to ask how much of a class would have to disappear with
all other costs held fixed. Neither timings nor schedules are re-created.
"""
import json
from math import isclose, isfinite
from pathlib import Path
import re
import sys

import goal36
import q64_audit as q

SOURCES = {
    32: (("ppas-q32-A-probe02.zpMY6PPS/native",
          "1b76f6f39a77cc16da0228a1ee65e63ffbfcb21674745e67300ce4779f5aeb40"),
         ("tw26-cm.0sA8Nq8d/candidate",
          "fbdd41b5ab713b5cae0e6e5c0ce0f59d2e97493c475d6b281868841f997b61db")),
    64: ((q.BASELINE+"/native",
          "8e0d08c55cba3b3d6236acceaa554013bf138b4b25f806d615bb4f6ee704a674"),
         ("tw53-m1.wDAnx3gO/candidate",
          "2a5d3ba520b651f1b2b0411b4de90e6b96289b306b42c6c1840a4fc24cd03074")),
}
HTTPS = {
    32: "f633df0fafdc2393b9c0009509c77ee642fdaef9b7b2543e83fd918aa3cb18fd",
    64: "2da75282ff6683b0e1eb5d1d29ad7ca14e46cd24a9b44ae13d2786a341070ea0",
}
PHASES = ("prompt_only", "mixed_large_even", "mixed_other", "decode_2x", "decode_other")


def close(x, y):
    q.check(isclose(x, y, rel_tol=0, abs_tol=1e-6), "time mismatch")


def partition(rows, count, warm, context, wall):
    q.check(0 < count < len(rows) and all(t[0] == i for i,t in enumerate(rows)),
            "step gap")
    tail = rows[-count:]
    q.check(tail[0][1] > 0 and not tail[0][3] and sum(r[2] for r in tail) == context
            and sum(r[2] for r in rows[:-count]) == warm, "suffix boundary")
    by = {k: [] for k in PHASES}
    for _,p,c,d,g,ms in tail:
        q.check(0 < p+d <= 32 and 0 < c+g <= 8064 and p <= c and bool(p)==bool(c)
                and d <= g <= 2*d and isfinite(ms) and ms>0, "unexpected geometry or replay")
        if not p:
            name = "decode_2x" if g == 2*d else "decode_other"
        elif not d:
            name = "prompt_only"
        elif 7168 <= c+g <= 8064 and (c+g)%2 == 0:
            q.check(c > 256*p, "ambiguous mixed step")
            name = "mixed_large_even"
        else:
            name = "mixed_other"
        by[name].append(ms)
    seconds = {k: sum(v)/1000 for k,v in by.items()}
    seconds["outside"] = wall-sum(seconds.values())
    q.check(isfinite(wall) and seconds["outside"] >= 0, "negative residual")
    return dict(counts={k: len(v) for k,v in by.items()}, seconds=seconds,
                first_step=tail[0][0], last_step=tail[-1][0], wall_s=wall,
                mixed_s=seconds["mixed_large_even"]+seconds["mixed_other"],
                decode_s=seconds["decode_2x"]+seconds["decode_other"])


def measure(d, n, pair):
    arms = {}
    q.check(pair["formal_comparison"] is False and pair["measured_exact"] ==
            {32: 22, 64: 5}[n], "wrong diagnostic")
    for role, (folder, pin) in zip(("A", "B"), SOURCES[n]):
        f = d.parent/folder/"server.stdout"
        q.check(f.resolve(strict=True)==f and q.digest(f)==pin, "engine log")
        a = pair[role]
        apc = {32: 16128, 64: 0}[n]
        q.check(a["measured_apc"]==apc, "APC mismatch")
        context = (n*1024-apc)*32
        warm = 2*n*1024-apc
        steps = a["measured_steps"] if n==32 else a["geometry"]["steps"]
        close(a["wall_s"]*a["output_tok_s"], 32*512)
        rows = [tuple(map(int,t[:5]))+(float(t[5]),)
                for t in re.findall(q.PATTERN, f.read_text(errors="replace"))]
        x = partition(rows, steps, warm, context, a["wall_s"])
        k = x["counts"]
        q.check(k["mixed_large_even"] == (68 if n==32 else a["eligible_steps"]), "selected")
        if n==32:
            close(x["mixed_s"]+x["seconds"]["prompt_only"], a["context_s"])
            close(x["decode_s"], a["pure_decode_s"])
            close(x["seconds"]["outside"], a["outside_steps_s"])
        else:
            _, z = q.timeline(f.read_text(errors="replace"), a["geometry"])
            q.check(not z["generation_replays"] and z["geometry_sha256"]==a["geometry_sha256"],
                    "Q64 geometry")
            close(x["mixed_s"], a["mixed_s"])
            close(x["wall_s"]-x["seconds"]["outside"], a["step_s"])
        x.update(log_sha256=pin, apc=apc, steps=steps)
        arms[role] = x
    a,b = arms["A"], arms["B"]
    delta = {k:a["seconds"][k]-v for k,v in b["seconds"].items()}
    close(sum(delta.values()), a["wall_s"]-b["wall_s"])
    gap = b["wall_s"]-a["wall_s"]/1.30
    q.check(gap>0 and b["decode_s"]>0 and b["mixed_s"]>0, "empty phase or goal reached")
    return dict(**arms, saved_by_phase_s=delta, saved_s=sum(delta.values()),
                remaining_s=gap, required_pct_if_only_mixed=100*gap/b["mixed_s"],
                required_pct_if_only_decode=100*gap/b["decode_s"],
                required_pct_if_only_selected=100*gap/b["seconds"]["mixed_large_even"],
                required_ms_per_selected=1000*gap/b["counts"]["mixed_large_even"],
                required_ms_per_selected_per_15_cycles=1000*gap/b["counts"]["mixed_large_even"]/15,
                http_sha256=HTTPS[n], measured_exact=pair["measured_exact"])


def read(d):
    stage = goal36.read_docs()[1]["stages"]["cm"]
    q.check(stage["reports"]["tw26-cm.json"] == HTTPS[32], "Q32 pin")
    a = goal36.rehash(d, stage)["tw26-cm.json"]
    b = d/"tw53-timing.IG1UuPCn"/"http.json"
    q.check(b.resolve(strict=True)==b and q.digest(b)==HTTPS[64], "Q64 pin")
    return dict(Q32=measure(d,32,a), Q64=measure(d,64,q.read(b)), formal=False,
                model_claim=False, fixed_other_costs=True, new_inference=False)


if __name__ == "__main__":
    print(json.dumps(read(Path(sys.argv[1]).resolve(strict=True)), sort_keys=True, allow_nan=False))
