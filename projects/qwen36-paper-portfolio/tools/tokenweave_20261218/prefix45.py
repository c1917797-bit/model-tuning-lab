"""Audit only the common prefix of the two frozen S41 owners.

Run on the source host. Rebuild the HTTP and sampled positions using the
S22 APC-aware *diagnostic*, then use unmodified S41 cache validation. An
APC miss vs hit makes the original admission fail. Always return 2 after
reporting. Never credit post-divergence digests, graph internals or speed.
"""
import json
from hashlib import sha256
from pathlib import Path
import sys

B = "tw41-c3b.DLbb60jg"
R = "tw41-c3r.Td8TZNNa"
LISTS = {B: "b50e118edf5000b25e7ff8321c51b2fe67d7fb8f6b0cd06ffa4f8ce81e01f77c",
         R: "0cdb574c4f13e41e060f51049dbef8cbc40e3848f78662c71f18856000ae7873"}
OBS = "d3c2f4b59b89f1d63475cd82e31bdf657a196485e359a7e2162b73fbae9c77ed"


def need(ok, what):
    if not ok:
        raise ValueError(what)


def compare(b, r):
    # The first layout divergence itself is never credited as equal.
    xb, fb = b
    xr, fr = r
    for cache, frames in b, r:
        need(len(cache["ranks"]) == 4 and len(frames) > 0 and
             all(len(seq) == len(frames) for seq in cache["ranks"]), "rank steps")
    first = next((i for i,(l,h) in enumerate(zip(fb,fr)) if l["rows"] != h["rows"]), None)
    need(first is not None and first > 0, "missing common prefix or layout change")
    result = next((i+1 for i,(l,h) in enumerate(zip(fb,fr))
                   if l["results"] != h["results"]), None)
    changed = None
    for i,(l,h) in enumerate(zip(fb,fr),1):
        lookup = {tuple(x): y for x,y in zip(l["rows"],l["results"])}
        if any(tuple(x) in lookup and lookup[tuple(x)] != y
               for x,y in zip(h["rows"],h["results"])):
            changed = i
            break
    rank_steps = []
    for left,right in zip(xb["ranks"],xr["ranks"]):
        rank_steps.append(next((i+1 for i,(l,h) in enumerate(zip(left,right))
                                if l != h), None))
    need(all(x == first+1 for x in rank_steps) and result == first+1
         and (changed is None or changed >= first+1), "earlier value disagreement")
    return dict(common_steps=first, first_layout=first+1, first_results_by_slot=result,
                first_result_change_for_same_logical_row=changed,
                first_cache_point_by_rank=rank_steps, active_digests_per_arm=first*4*128,
                layer_count=64, steps=[len(fb),len(fr)], admissible=False,
                post_divergence_credit=False, performance_credit=False)


def read(h, owner, obs, apc, c):
    manifest = h/(owner.name+".evidence")
    need(sha256(manifest.read_bytes()).hexdigest() == LISTS[owner.name], "list binding")
    obs.svc.check_list(owner,manifest,full=True)
    root = owner/("Bobs" if owner.name == B else "Aobs")
    plan = root/"ENTRY_PLAN.json"
    need(json.loads(plan.read_bytes())["plugin_hashes"]["tw_observe.py"] == OBS,
         "observer selection")
    frames, _, pins = obs.trace(root/"q38_observe",65536,OBS)
    client = root/"client"
    doc = obs.read(client/"CLIENT_RESULT.json")
    cases = {}
    for i,(key,s) in enumerate(zip(obs.fc.KEYS,doc["warmups"]+doc["measured"])):
        prompt = obs.read(client/key/"request.json")["prompt"]
        cases[obs.token_hash(prompt)] = apc.case(client/key,s,65536,i>=2)
    need(len(cases)==34 and obs.fc.sha("".join(row["request"] for row in cases.values()).encode())
         == obs.fc.INPUTS[65536][1], "request binding")
    logs = "\n".join((root/("server."+k)).read_text(errors="replace") for k in ("stdout","stderr"))
    series = [tuple(map(int,m)) for m in obs.fc.FRAME.findall(logs)]
    need(series and all(y[0]==x[0]+1 for x,y in zip(series,series[1:])), "engine steps")
    events, _, _, summary = obs.bind(frames,cases,65536,[x[1:] for x in series])
    summary.update(owner=owner.name,plan_sha256=obs.digest(plan),trace_sha256=pins)
    arm = dict(layout=[f["rows"] for f in frames],events=list(events.values()),
               rows=list(cases.values()),summary=summary)
    return c.audit(root,arm),frames


def main(h):
    h = h.resolve(strict=True)
    d = h.parent
    need(h.name == "tw41-cache.7FXX4Eoi" and (h/"tw41-c3r-exit").read_text().strip()=="1",
         "original failed comparison")
    sys.path[:0] = list(map(str,[h,d/"tw38-oracle.PYEzbwtI",d/"tw19wd",d/"tw22paper"]))
    import cache41 as c
    import apc22 as apc
    import audit_observe as obs
    need(obs.digest(apc.__file__) == "a438803075e9e4c3589fc16ed5baba588735a741ba4ee4c260e0ce7ff5ac4919"
         and obs.digest(c.__file__) == "e572e0e870abdc602e6533488f53a2949250a0dfb2beaacd98b5d4e2d6b54b0b",
         "diagnostic sources")
    b,r = [read(h,d.parent/n,obs,apc,c) for n in (B,R)]
    out = compare(b,r)
    out.update(manifests=LISTS, observer=OBS,prior_depth_exact=[
        item[0]["summary"]["prior_depth_exact"] for item in (b,r)])
    print(json.dumps(out,sort_keys=True,allow_nan=False))
    return 2


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1])))
