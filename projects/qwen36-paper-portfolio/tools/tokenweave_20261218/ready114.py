"""S114. Client-only Q64 ingress diagnostic. Never use as a timing client.

On the original evidence host run python3 -B ready114.py preflight D.
After the original Q64 observer setup and cap.adapt, in a NEW diagnostic:

    with ready114.diagnostic(ctx) as trial:
        original_observer_run(trial, role)

The original launcher calls ctx.cap.collect(..., ctx.wire, ...) unchanged.
After MAIN has closed, use python3 -B ready114.py read OWNER/Aobs [OWNER2/Aobs].
Raw submit_ns is an encoder timestamp here. It is never changed. The new
sidecar records the barrier-adjacent TCP dispatch and actual writes separately.
"""
from contextlib import contextmanager
from copy import copy
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace as NS

import wire111 as ready
from wire111 import w, pump, check
from wire41 import digest, read, fc


LENGTH = 65536
TRACE = "READY114.json"
S111 = "ac9bdaa2be0706c38ed2a6b3f20e32da10b9ffd3ab58ccb06e0aca2e5e072e16"
S41 = "6f366094ee4d3ac3784c32791d82f559a46baaaeaa16284f0ff89a5ae074926f"
S38 = "900d9817de335d63bba32b859fe06d3dc7cff8a8870db1f6e698214b6d11a1bb"


def sources():
    info = pump.identity()
    check(digest(ready.__file__) == S111 and digest(w.__file__) == S41 and
          info["client"] == "9b7f741ffd8f73bf983288d7682c0812ca44429b0c9a414d0071fd017e966dde"
          and info["helper"] == "673852f6f99c60e0b20efefbe71e1cecb0d6b33e26ecde77a31be71dbaa7f317",
          "sender source drift")
    return dict(adapter=digest(__file__), ready=S111, loopback=S41, ingress=info)


def protocol(wire):
    check(wire.INPUT == LENGTH and digest(wire.__file__) == sources()["ingress"]["wire"]
          and wire.request_case.__globals__.get("opener") is wire.opener, "adapted wire required")


def plan_for(root):
    plan = read(root/"ENTRY_PLAN.json")
    env = plan["plugin_env"]
    check(root.name in ("Aobs", "Bobs") and root.name == plan["arm"]
          and plan["diagnostic_only"] is True and plan["formal_comparison"] is False
          and plan["simultaneous"] is plan["free_admission"] is True
          and env["Q38_OBSERVE_LENGTH"] == str(LENGTH) and "Q38_WAVE" not in env
          and not (root/"q38_wave").exists() and not plan.get("natural_replay")
          and (env.get("Q38_WEAVE_MODE") == "measure") == (root.name == "Bobs"),
          "requires independent free Q64 observation")
    return plan


class ServiceWire(ready.ReadyWire):
    """Reuse the S111 packet handoff and bypass only its synthetic 422 path."""
    root = None

    def request_case(self, base, key, alias, body, out, deadline, barrier=None):
        root = Path(out).parent
        if self.root is None:
            check(Path(out).name == "client" and key == fc.KEYS[0] and barrier is None
                  and not (root/TRACE).exists(), "fresh observer only")
            self.port = plan_for(root)["port"]
            self.root = root
        check(Path(out) == self.root/"client" and base == f"http://127.0.0.1:{self.port}"
              and (barrier is None) == (key in fc.KEYS[:2]), "wrong client scope")
        # No shadow request, alternate receipt, clock substitution or HTTP parsing.
        return pump.Wire.request_case(self, base, key, alias, body, out, deadline, barrier)

    def seal(self):
        check(self.root is not None, "collector did not use this wire")
        report = dict(sources=sources(), plan=digest(self.root/"ENTRY_PLAN.json"),
                      client=digest(self.root/"client/CLIENT_RESULT.json"), rows=self.trace(),
                      formal=False, clock="original submit_ns precedes HTTP encoding")
        with (self.root/TRACE).open("xb") as file:
            file.write((json.dumps(report, sort_keys=True, allow_nan=False)+"\n").encode())


@contextmanager
def diagnostic(ctx):
    """Pass the yielded context, not the original one, to obs_entry.run."""
    check(ctx.length == ctx.cap.LENGTH == LENGTH and ctx.cap.WIDTH == 32 and ctx.cap.OUTPUT == 512
          and callable(ctx.cap.collect) and tuple(ctx.h.KEYS) == tuple(fc.KEYS)
          and len(ctx.prompts) == 34 and all(len(row) == LENGTH for row in ctx.prompts),
          "not a prepared Q64 observer")
    protocol(ctx.wire)
    trial = copy(ctx)
    check(trial is not ctx, "context isolation")
    with ServiceWire(ctx.wire) as trial.wire:
        yield trial
    trial.wire.seal()


def clocks(trace, release, rows, port):
    check(len(trace) == 32 and len(rows) == 34 and type(release) is int and
          len({x["client_port"] for x in trace}) == 32 and len({x["dispatch_ns"] for x in trace}) == 1
          and rows[0]["end"] <= rows[1]["submit"] <= rows[1]["end"] <= release, "cohort")
    for k, x, r in zip(pump.KEYS, trace, rows[2:]):
        check(x["key"] == k and x["request_sha256"] == r["request"] and
              x["server_port"] == port and 0 < x["client_port"] < 65536 and
              x["body_bytes"] > 0 and x["writes"] > 0, "wire binding")
        times = [rows[1]["end"], x["body_ready_ns"], r["submit"], x["encoder_claimed_ns"],
                 x["encoded_ns"], release, x["wake_ns"], x["dispatch_ns"], x["claimed_ns"],
                 x["posted_ns"], x["connect_ns"], x["first_write_ns"], x["last_write_ns"],
                 r["first"], r["end"]]
        check(all(type(t) is int and t > 0 for t in times) and times == sorted(times),
              "encoder, barrier, writes or response chronology")
    check(max(x["posted_ns"] for x in trace) <= min(x["connect_ns"] for x in trace)
          and max(x["connect_ns"] for x in trace) <= min(x["first_write_ns"] for x in trace)
          and max(x["last_write_ns"] for x in trace) < min(r["first"] for r in rows[2:]),
          "partial dispatch or early reply")
    return dict(ready=32, concurrent_connections=32, writes=sum(x["writes"] for x in trace),
                first_write_ties=len({x["first_write_ns"] for x in trace}) != 32,
                last_write_ties=len({x["last_write_ns"] for x in trace}) != 32)


def transport(root):
    """Read the actual HTTP and SSE receipts. No old barrier verdict is reused."""
    root = Path(root)
    plan = plan_for(root)
    client = root/"client"
    result = read(client/"CLIENT_RESULT.json")
    receipt = read(root/TRACE)
    check(receipt["formal"] is False and receipt["sources"] == sources()
          and receipt["plan"] == digest(root/"ENTRY_PLAN.json")
          and receipt["client"] == digest(client/"CLIENT_RESULT.json")
          and result["arm"] == root.name and result["diagnostic_only"] is True
          and not result["error"] and result["concurrency"] == 32
          and len(result["warmups"]) == 2 and len(result["measured"]) == 32, "trace or client")
    rows = [fc.case(client/k, summary, LENGTH, i >= 2)
            for i, (k, summary) in enumerate(zip(fc.KEYS, result["warmups"]+result["measured"]))]
    trace = receipt["rows"]
    check(len({r["response"] for r in rows}) == 34 and
          fc.sha("".join(r["request"] for r in rows).encode()) == fc.INPUTS[LENGTH][1]
          and all((client/k/"request.json").stat().st_size == x["body_bytes"]
                  for k, x in zip(pump.KEYS, trace)), "input, body or response drift")
    return rows, trace, clocks(trace, result["release_ns"], rows, plan["port"])


def reopen(root):
    """Independent S38 reader. Private NS includes original rows, never print it."""
    import audit_observe as obs
    import first57 as f
    import probe23 as p
    root = Path(root).resolve(strict=True)
    obs.svc.closed(root.parent)
    plan = plan_for(root)
    source = plan["plugin_hashes"]["tw_observe.py"]
    check(source == S38 and digest(root/"site/tw_observe.py") == S38
          and read(root/"cleanup.json") == dict(pid=read(root/"pid.json")["pid"], server_exit=0),
          "S38 observer or cleanup")
    rows, trace, transport_summary = transport(root)
    prompts = [read(root/"client"/k/"request.json")["prompt"] for k in fc.KEYS]
    cases = {obs.token_hash(x): r for x, r in zip(prompts, rows)}
    check(len(cases) == 34 and all(len(x) == LENGTH for x in prompts), "prompt set")
    log = "\n".join((root/("server."+k)).read_text(errors="replace") for k in ("stdout", "stderr"))
    series = [tuple(map(int, m)) for m in fc.FRAME.findall(log)]
    check(series and all(y[0] == x[0]+1 for x, y in zip(series, series[1:]))
          and "FULL_DECODE_ONLY" in log and re.search("graph captur|capturing.*graph", log, re.I),
          "graph or engine continuity")
    frames, pids, pins = obs.trace(root/"q38_observe", LENGTH, source)
    events, _, _, meta = obs.bind(frames, cases, LENGTH, [x[1:] for x in series])
    layout = [frame["rows"] for frame in frames]
    check(list(events) == list(cases) and meta["matched_http_tokens"] == 34*512,
          "sampler or SSE mismatch")
    summary = dict(owner=root.parent.name, plan_sha256=digest(root/"ENTRY_PLAN.json"), trace_sha256=pins,
                   sse_set_sha256=fc.sha("".join(r["sse"] for r in rows).encode()))
    arm = dict(layout=layout, rows=rows, events=list(events.values()), summary=summary)
    observer = (root/"site/tw_observe.py").read_bytes()
    init = p.private(p.free.first.audit, render=lambda _: observer)(root, arm)
    _, proj = p.private(p.projection, OBSERVER=source)(root, arm, init)
    records = init["records"]
    peers = f.cohorts(frames, cases)
    order = list(dict.fromkeys(row[0] for frame in layout for row in frame))
    check(order[:2] == list(cases)[:2] and set(order) == set(cases) and
          set(proj) == {(k, pos) for k in f.KEYS for pos in f.ANCHORS}, "anchor coverage")
    for k, prompt in zip(fc.KEYS, cases):
        check(records[k]["prompt"] == prompt, "request map")
        records[k].update(worker=order.index(prompt)-2, peers=peers[prompt])
    return NS(root=root, first=records, proj=proj, rows=dict(zip(fc.KEYS, rows)), layout=layout,
              events=arm["events"], pids=pids, trace=trace, transport=transport_summary)


def describe(side):
    names = {v["prompt"]: k for k, v in side.first.items()}
    first = next(i for i, batch in enumerate(side.layout, 1)
                 if any(names[row[0]] in pump.KEYS for row in batch))
    return dict(transport=side.transport, first_measured_step=first,
                first_measured_batch=[[names[key], start, q, n] for key, start, q, n in side.layout[first-1]],
                measured_tokens=32*512, steps=len(side.layout), rank_count=len(side.pids))


def report(sides):
    import first57 as f
    out = dict(diagnostic_only=True, formal=False, numerical_gate_passed=False,
               performance_credit=False, causal_attribution=False, arms=[describe(x) for x in sides])
    if len(sides) == 2:
        x, y = sides
        check(x.root.parent != y.root.parent and x.rows[f.KEYS[0]]["response"] != y.rows[f.KEYS[0]]["response"]
              and all(x.rows[k]["cached"] == y.rows[k]["cached"] for k in f.KEYS), "independence or APC")
        pairs = {k: f.pair(x, y, k) for k in f.MEASURED}
        out["anchors"] = f.aggregate(pairs)
        out["worker_rank_matches"] = sum(x.first[k]["worker"] == y.first[k]["worker"] for k in f.MEASURED)
        out["first_layout_difference"] = fc.first_diff(x.layout, y.layout)
        out["warmup_exact"] = sum(f.first_difference(x.rows[k], y.rows[k]) is None for k in f.KEYS[:2])
    return out


def main():
    try:
        if len(sys.argv) == 3 and sys.argv[1] == "preflight":
            c = w.prepare(Path(sys.argv[2]).resolve(strict=True), LENGTH)
            protocol(c.wire)
            out = dict(adapted_wire=True, frozen_inputs=len(c.rows), model_run=False, formal=False)
        else:
            check(len(sys.argv) in (3, 4) and sys.argv[1] == "read", "preflight D | read ROOT [ROOT2]")
            out = report([reopen(x) for x in sys.argv[2:]])
        print(json.dumps(out, sort_keys=True, allow_nan=False))
        return 0
    except Exception as exc:
        trace = exc.__traceback__
        while trace.tb_next:
            trace = trace.tb_next
        print(json.dumps(dict(status="incomplete_evidence", formal=False, error=type(exc).__name__,
                              line=trace.tb_lineno, source=Path(trace.tb_frame.f_code.co_filename).name)))
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
