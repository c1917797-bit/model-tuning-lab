"""Reopen the original S154/S153 native observer and compare one new Bobs.

Run with stdin in the archived helper directory and the original PYTHONPATH:
  cd "$D/tw154-state.TZ3lGMOJ"
  PYTHONPATH="$D/tw19wd:$D/tw38-oracle.PYEzbwtI:$D/tw22paper:$F" \
      python3 -B - 32 "$OWNER/Bobs" < "$F/legacy350.py"
  cd "$D/tw153-native.ppfLYx8Q"
  PYTHONPATH="$D/tw41-cache.7FXX4Eoi:$D/tw38-oracle.PYEzbwtI:$D/tw19wd:$D/tw22paper" \
      python3 -B - 64 "$OWNER/Bobs" < "$F/legacy350.py"

Omit the Bobs argument for an offline native preflight. The controller checks
MAIN admission, the exact wheel and entry, physical enqueues and its own
sealed tree separately. No serving command, prompt, answer or tensor export.
"""
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess as sp
import sys
from types import SimpleNamespace as NS


def need(ok, what):
    if not ok:
        raise ValueError(what)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def inventory(root, listing):
    sp.run(["sha256sum", "--quiet", "-c", str(listing)], cwd=root, check=True)


def native32():
    import depth156 as d
    home = d.binding()
    owner = d.s.D.parent/"tw154-statea.irlhNCkh"
    original, depth = d.reopen("Aobs")
    need(home == Path.cwd() and original["owner"] == owner.name and
         original["same"] == 32 and original["direct"] == 0 and depth["ok"], "S156 native")
    root = owner/"Aobs"
    return NS(length=32768, root=root, old=original, depth=depth,
              obs=d.s.obs, state=d.s.state, cache=d.s.cache,
              sample=d.s.sample, transition=d.depth62.audit)


def native64():
    import native153 as n
    home = n.HERE
    owner = n.R/"tw153-q64.iT6iv7O4"
    need(home == Path.cwd() and home.name == "tw153-native.ppfLYx8Q" and
         digest(home/"launch.sha256") == "e6255b98baef02958b2037f3797ccbfafddb7cbaf34006fe6e5829fce39ea31e"
         and digest(home/"owner.evidence") == "4cca00e13c02c5e3aec5c3902a9cdde18bdd42dff5c9d6f2d130808678fea7f7"
         and digest(home/"audit.json") == "4a7bf205900504194a7782763780af6c1e421b5fb06ed909c360bd0e269abb29",
         "S155 originals")
    for folder, listing in [(home,home/"launch.sha256"), (owner,owner/"SHA256SUMS"),
                            (owner,home/"owner.evidence")]:
        inventory(folder,listing)
    t = n.prepare()
    need(t.report == read(home/"plan.json"), "S155 plan")
    previous = n.audit(t,owner)
    need(previous == read(home/"audit.json") and previous["identical_outputs"] and
         previous["geometry_exact"] and previous["B_vs_control"]["widths"] == 32 and
         previous["pool"] == 892, "S155 audit")
    root = owner/"Aobs"
    arm = t.reader(t.ctx,owner)[0][0]
    old = dict(sample=t.api.audit(root,arm), cache=t.cache.audit(root,arm))
    return NS(length=65536, root=root, old=old, depth=None, obs=n.watch.state38.obs,
              state=n.watch.state38, cache=t.cache, sample=t.api.audit, transition=None)


def bind(ctx, root):
    """Match the new long174 client, rank samplers, engine and observer bytes."""
    need(root.name == "Bobs" and root.resolve(strict=True) == root and
         root.parent != ctx.root.parent and read(root.parent/"exit_code") == 0, "Bobs owner")
    inventory(root.parent,root.parent/"SHA256SUMS")
    plan = read(root/"ENTRY_PLAN.json")
    orig = read(ctx.root/"ENTRY_PLAN.json")
    for name in ("tw_wave.py","tw_observe.py","tw_capture.py"):
        file = root/"site"/name
        need(file.resolve(strict=True) == file and digest(file) == plan["plugin_hashes"][name] ==
             orig["plugin_hashes"][name] == digest(ctx.root/"site"/name), "changed source "+name)
    need(plan["sources41"] == orig["sources41"] and not plan.get("formal") and
         not plan.get("profiling"), "observer input")
    pid = read(root/"pid.json")
    need(read(root/"cleanup.json") == dict(pid=pid["pid"], server_exit=0), "cleanup")
    client = root/"client"
    result = read(client/"CLIENT_RESULT.json")
    tag = sha256(json.dumps(plan, sort_keys=True, allow_nan=False, separators=(",",":")).encode())
    need(result["arm"] == "Bobs" and result["binding"] == tag.hexdigest() and
         result["diagnostic_only"] is True and not result["error"] and
         len(result["warmups"]) == 2 and len(result["measured"]) == result["concurrency"] == 32,
         "HTTP service")
    obs = ctx.obs
    fc = obs.fc
    cases = {}
    for i, (name, summary) in enumerate(zip(fc.KEYS, result["warmups"]+result["measured"])):
        path = client/name
        row = fc.case(path,summary,ctx.length,i >= 2)
        prompt = read(path/"request.json")["prompt"]
        need(len(prompt) == ctx.length, "input length")
        cases[obs.token_hash(prompt)] = row
    rows = list(cases.values())
    release = result["release_ns"]
    need(len(cases) == len({x["response"] for x in rows}) == 34 and
         fc.sha("".join(x["request"] for x in rows).encode()) == fc.INPUTS[ctx.length][1] and
         rows[0]["end"] <= rows[1]["submit"] <= rows[1]["end"] <= release <=
         min(x["submit"] for x in rows[2:]) and
         max(x["submit"] for x in rows[2:]) < min(x["first"] for x in rows[2:]), "request barrier")
    log = "\n".join((root/("server."+x)).read_text(errors="replace") for x in ("stdout","stderr"))
    series = [tuple(map(int,m)) for m in fc.FRAME.findall(log)]
    need(len(series) == log.count("Iteration(") > 0 and
         all(m[0] == i for i,m in enumerate(series)) and "FULL_DECODE_ONLY" in log and
         re.search(r"graph captur|capturing.*graph",log,re.I), "graph and engine steps")
    pin = plan["plugin_hashes"]["tw_observe.py"]
    frames,pids,pins = obs.trace(root/"q38_observe",ctx.length,pin)
    events,hits,steps,summary = obs.bind(frames,cases,ctx.length,[m[1:] for m in series])
    for rank, worker in enumerate(pids):
        with (root/"q38_weave"/("rank-%d.jsonl"%rank)).open("rb") as stream:
            head,hit = json.loads(stream.readline()), json.loads(stream.readline())
        need(head["rank"] == rank and head["pid"] == worker and head["physical"] == rank+2
             and head["verify"] is False and head["buffers"] == 6 and
             hit["step"] == 1 and hit["calls"] == 63 and hit["n"] == hits[0], "worker activation")
        if rank:
            need(b'"state38"' not in (root/"q38_observe"/("sample-%d.jsonl"%rank)).read_bytes(),
                 "non-sampler payload")
    layout = [f["rows"] for f in frames]
    summary.update(owner=root.parent.name, plan_sha256=digest(root/"ENTRY_PLAN.json"),
                   trace_sha256=pins, sse_set_sha256=fc.sha("".join(x["sse"] for x in rows).encode()),
                   layout_sha256=fc.sha(json.dumps(layout,separators=(",",":")).encode()),
                   first_trace_sha256=digest(root/"q38_first22/rank-0.jsonl"))
    return dict(rows=rows,events=list(events.values()),steps=steps,layout=layout,
                release=release,pid=pid,summary=summary)


def summary(obj, depth):
    s = obj["sample"]["summary"]
    w = obj["cache"]["summary"]
    h = obj["sample"]["arm"]["summary"]
    need(s["source"] == w["source"] and s["owner"] == w["owner"] == h["owner"] and
         s["steps"] == w["steps"] > 0 and w["hashes"] == s["steps"]*512 and
         w["ranks"] == 4 and w["layers"] == 64 and
         s["committed"] == h["matched_http_tokens"] == 17408 and h["measured_tokens"] == 16384,
         "full long coverage")
    result = dict(owner=s["owner"], observer=s["source"], entry=h["plan_sha256"],
                  steps=s["steps"],committed=s["committed"],unused_bonus=s["unused_bonus"],
                  cache_hashes=w["hashes"],prior_depth_exact=w["prior_depth_exact"],
                  measured_steps=h["measured_steps"],mixed=h["mixed_steps"],
                  proposals=h["measured_drafts"],accepted=h["accepted"])
    if depth is not None:
        result.update(block_size=depth["block_size"],depth_checked=depth["ok"],
                      same_reset_locations=depth["same_reset_locations"],
                      resets=depth["totals"]["explained_resets"],unexplained=depth["totals"]["unexplained"])
    return result


def compare(ctx, root):
    report = dict(profile=ctx.length//1024, native=summary(ctx.old,ctx.depth),
                  formal=False, free_schedule=False, full_model_state=False,
                  draft_model_state=False, graph_internals=False, untouched_cache=False,
                  attention_layers=16, gdn_layers=48, ranks=4)
    if root is None:
        return report
    arm = bind(ctx,root)
    new = dict(sample=ctx.sample(root,arm),cache=ctx.cache.audit(root,arm))
    depth = ctx.transition(root,arm,new["cache"]) if ctx.transition else None
    candidate = summary(new,depth)
    a = ctx.old["sample"]["arm"]
    s = ctx.state.compare(ctx.old["sample"],new["sample"])
    c = ctx.cache.compare(ctx.old["cache"],new["cache"])
    ids = sum(x["ids"] == y["ids"] for x,y in zip(a["rows"][2:],arm["rows"][2:]))
    widths = sum(x["widths"] == y["widths"] for x,y in zip(a["rows"][2:],arm["rows"][2:]))
    same_http = ids == widths == 32 and a["steps"] == arm["steps"]
    sampled = (s["ordered_exact"] and s["committed_exact"] and s["bonus_exact"]
               and s["comparable_committed"] == s["committed"] == 17408)
    depth_ok = c["prior_depth_exact"] if depth is None else ctx.depth["ok"] and depth["ok"]
    # S62 explains Q32 block resets separately. Never silently change cache41's original decision.
    writes = not c["differences"] and c["first_difference"] is None
    return dict(report,candidate=candidate,cache=c,sample={k:v for k,v in s.items() if k!="per_request_first"},
                active_writes_equal=writes,depth_accounted=depth_ok,
                same_http_requests=ids,same_widths=widths,same_frames=a["steps"] == arm["steps"],
                original_exact=bool(same_http and sampled and c["exact"]),
                observed_exact_with_depth_accounting=bool(same_http and sampled and writes and depth_ok))


if __name__ == "__main__":
    k,*args = sys.argv[1:]
    need(k in ("32","64") and len(args) <= 1, "profile [Bobs]")
    ctx = native32() if k == "32" else native64()
    result = compare(ctx,Path(args[0]) if args else None)
    print(json.dumps(result,sort_keys=True,allow_nan=False))
