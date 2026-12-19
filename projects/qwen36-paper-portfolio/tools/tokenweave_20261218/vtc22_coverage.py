"""Independent Q32 coverage: OWNER AUDIT_LIVE_JSON VTC22_AUDIT_JSON.

Read only the completed owner and the two immutable reports. No imports from
the worker or deployment. Timing coverage never grants numerical admission.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys


SITE = {
    "tw_live.py": "9d1e8e79667de2985cc2f0c29872623157d1286eccc5231ee744db3b8663ace0",
    "tw_stream.py": "883b933b7f85e8cef6cc87a3ca3eace4938a0da3954631e5571cb72e93aac60a",
    "tw_capture.py": "ea86d3b93fb8a5bbde129e8adb4491367b7effbee9fc31a9ffee27c76634f000",
    "tw_lean.py": "390dc1d4b65905eab281e0fc56f2d5cfe7d8a586a386ec677566576137cb44b7",
    "vtc22.py": "fdef49e6db2bea0074245c2355da6bb392fea6fb25478edcde417d419a615326",
}
NATIVE = "aa3d73c16dbcc70a1618607e48e70631beab17cb9fdc2c37c6d550c1794d9a8c"
LAYERS = [i for i in range(64) if i % 4 != 3]
REASONS = {"unproven", "identity", "branch", "alias", "geometry", "index"}
PAT = re.compile(r"Iteration\((\d+)\): (\d+) context requests, (\d+) context tokens, "
                 r"(\d+) generation requests, (\d+) generation tokens, iteration elapsed time:")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def blob(path):
    require(not path.is_symlink() and path.is_file(), "not a regular file " + str(path))
    return path.read_bytes()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(blob(path))


def rows(data):
    return [json.loads(line) for line in data.splitlines()]


def integer(x):
    return type(x) is int


def frames(log):
    """The worker gates on nonempty drafts and at least one request >2.

    With ordinary MTP1, g-d is the number of draft rows. c>2*p proves at
    least one context request has >2 rows. Ambiguous aggregates cannot be
    silently promoted to required frames or discarded as decode-only.
    """
    parsed = [tuple(map(int,m)) for m in PAT.findall(log)]
    require(parsed and len(re.findall(r"Iteration\(\d+\):",log)) == len(parsed),
            "missing or malformed engine iterations")
    require(all(b[0]==a[0]+1 for a,b in zip(parsed,parsed[1:])), "engine gap")
    candidates, selected, replay = [], [], []
    kinds = Counter()
    for i,p,c,d,g in parsed:
        n = c+g
        require(0<p+d<=32 and 0<n<=8064 and p<=c and d<=g
                and bool(p)==bool(c) and bool(d)==bool(g), f"bad iteration {i}")
        if 7168<=n<=8064 and n%2==0:
            if p and d:
                selected.append(n)
            elif not p and 1<d<=32 and g>2*d and g-2*(d-1)>=7168:
                replay.append([i,d,g])
                selected.append(n)
        if not d:
            kinds["context_only"] += 1
        elif g>2*d:
            # One generation request must have >2 rows. A second request
            # can carry a draft. Aggregate counts do not prove which did.
            kinds["reissued_or_long_generation"] += 1
            if d>1:
                candidates.append((i,p+d,n,None,False))
        elif not p:
            kinds["decode_only"] += 1
        elif g==d:
            kinds["no_draft"] += 1
        elif c<=p+1:
            kinds["short_no_request_over_two"] += 1
        else:
            required = c>2*p
            kinds["required" if required else "ambiguous_context"] += 1
            candidates.append((i,p+d,n,g-d,required))
    mixed = sum(bool(p and d) for i,p,c,d,g in parsed)
    return candidates, selected, replay, mixed, dict(kinds)


def align(candidates, events):
    """Ordered subsequence with mandatory transitions and explicit ambiguity."""
    # State j after processing a prefix has consumed j worker receipts.
    # Require unique placement to avoid assigning hits to arbitrary steps.
    seen = {0:(1,())}
    for i, count, n, drafts, mandatory in candidates:
        after = {}
        def add(j, ways, path):
            old = after.get(j,(0,None))[0]
            after[j] = (min(2,old+ways),path)
        for j,(ways,path) in seen.items():
            if not mandatory:
                add(j,ways,path)
            if j < len(events):
                r = events[j]
                if (r["requests"]==count and r["scheduled"]==n and
                        (drafts is None or drafts==r["spec"])):
                    add(j+1,ways,path+(i,))
        require(after, f"missing or incompatible worker shape at iteration {i}")
        seen = after
    ways, path = seen.get(len(events),(0,()))
    require(ways==1,"unmatched or ambiguous worker sequence")
    return list(path)


def check_worker(data, rank, mode, pid):
    head, bound, *events = rows(data)
    require(events and head.get("event")=="init" and head["mode"]==mode and head["pid"]==pid
            and head["rank"]==head["logical"]==rank and head["physical"]==rank+2
            and head["sha"]==SITE["vtc22.py"]
            and sha(json.dumps(head["native"],sort_keys=True,separators=(",",":")).encode())==NATIVE,
            "VTC worker identity")
    require(bound == dict(event="bound",rank=rank,layers=LAYERS), "missing receiver inventory")
    for j,r in enumerate(events,1):
        require((r["event"],r["rank"],r["step"])==("mixed",rank,j)
                and all(integer(r[k]) for k in ("requests","scheduled","spec","readbacks","checked"))
                and 0<r["spec"]<r["requests"]<=32 and r["readbacks"] in (0,1)
                and 2*r["spec"]+2<r["scheduled"]<=8064, "invalid mixed-step metadata")
        hits, fallback = r["hits"], r["fallback"]
        require(r["calls"]==LAYERS and [i for i in LAYERS if i in hits]==hits
                and all(integer(x) for x in hits) and set(fallback)<=REASONS
                and all(integer(x) and x>0 for x in fallback.values())
                and len(hits)+sum(fallback.values())==48, "unaccounted layers")
        require(r["failed"]==[] and r["checked"]==(len(hits) if mode=="verify" else 0),
                "numerical receipt")
        if r["shape"] is not None:
            s,p,i,k = r["shape"]
            require(all(integer(x) for x in (s,p,i,k)) and s==2*r["spec"] and p>2
                    and s+p==r["scheduled"] and (i,k) in ((0,s),(p,0))
                    and r["readbacks"]==1, "invalid direct layout")
        else:
            require(not hits and set(fallback)=={"unproven"}, "no index proof")
    return [{k:x for k,x in row.items() if k!="rank"} for row in events]


def inspect(root, projection_path, direct_path):
    root, projection_path, direct_path = map(Path,(root,projection_path,direct_path))
    b = root/"candidate"
    trace = b/"q38_weave"
    vdir = trace/"vtc22"
    require(all(p.is_dir() and not p.is_symlink() for p in (root,b,b/"site",trace,vdir)), "owner paths")
    require(read(root/"exit_code")==0 and read(b/"cleanup.json")["server_exit"]==0,"unclean service")
    plan = read(b/"ENTRY_PLAN.json")
    projection_bytes, direct_bytes = blob(projection_path), blob(direct_path)
    projection, direct = json.loads(projection_bytes), json.loads(direct_bytes)
    mode = projection["mode"]
    verify = mode=="verify"
    item, = plan["spec"]["plugins"]
    require(item==dict(key="q38_weave",module="tw_live",files=list(SITE),
                       env={"Q38_WEAVE_MODE":mode,"Q38_WEAVE_DIR":"$TRACE"})
            and plan["simultaneous"] is True and plan["baseline"]=="ppas-q32-A-probe02.zpMY6PPS"
            and mode in ("measure","verify") and projection["owner"]==direct["owner"]==root.name
            and direct["mode"]==mode and projection["pins"]==plan["plugin_hashes"]==SITE
            and all(sha(blob(b/"site"/k))==pin for k,pin in SITE.items()), "owner or plugin drift")
    logs = [blob(b/("server."+k)) for k in ("stdout","stderr")]
    candidates, selected, replay, mixed, kinds = frames("\n".join(x.decode(errors="replace") for x in logs))
    expected = selected if verify else selected[:1]
    require(mixed==70==projection["total_mixed"] and selected and
            projection["generation_replays"]==replay and projection["eligible_steps"]==len(selected)
            and projection["selected_rows"]==sorted(set(selected))
            and projection["structural_hits_per_rank"]==len(expected)*63
            and projection["boundary_checks"]==(len(selected)*4*189 if verify else 0)
            and projection["true_same_input_check"] is verify and projection["formal"] is False,
            "projection service coverage")
    files = [vdir/f"vtc22-{i}.jsonl" for i in range(4)]
    require(set(vdir.iterdir())==set(files),"VTC receipt set")
    pids, hashes, tw_hashes, base = [], {}, {}, None
    for rank,path in enumerate(files):
        tw = blob(trace/f"rank-{rank}.jsonl")
        head, *calls = rows(tw)
        pid = head["pid"]
        require(integer(pid) and pid>0 and pid not in pids and head["rank"]==rank
                and head["physical"]==rank+2 and head["verify"] is verify and head["buffers"]==6
                and head["restore"]=="select" and head["source"]==SITE["tw_live.py"]
                and head["core"]==SITE["tw_lean.py"] and head["capture"]==SITE["tw_capture.py"]
                and head["reference"]==SITE["tw_stream.py"], "duplicate PID or projection source")
        pids.append(pid)
        require(len(calls)==len(expected),"projection count")
        for j,(call,n) in enumerate(zip(calls,expected),1):
            require(call["step"]==j and call["n"]==n and call["calls"]==63
                    and call["k"]==((n+576)//1152)*384
                    and (not verify or (call["checks"]==189 and call["failed"]==[])),"projection event")
        data = blob(path)
        events = check_worker(data,rank,mode,pid)
        require(base is None or base==events,"VTC rank disagreement")
        base = events
        hashes[path.name] = sha(data)
        tw_hashes[f"rank-{rank}.jsonl"] = sha(tw)
    matched = align(candidates,base)
    fallback, shapes = Counter(), Counter()
    for r in base:
        fallback.update(r["fallback"])
        if r["hits"]:
            shapes[",".join(map(str,r["shape"]))] += len(r["hits"])
    hits = sum(shapes.values())
    require(hits>0,"zero direct writes")
    complete = sum(len(r["hits"])==48 for r in base)
    required = {i for i,_,_,_,must in candidates if must}
    expect = dict(owner=root.name,mode=mode,steps=len(base),completed_steps=complete,
                  direct_calls=4*hits,verified_calls=4*sum(r["checked"] for r in base),
                  shape_layer_counts_per_rank=dict(shapes),
                  readbacks_per_rank=sum(r["readbacks"] for r in base),
                  fallback_per_rank=dict(fallback),sha256=hashes,formal=False)
    require(direct==expect, "direct audit report drift")
    return dict(**expect, pids=pids, engine_classes=kinds, mandatory_steps=len(required),
                mandatory_direct_calls_per_rank=sum(len(r["hits"]) for i,r in zip(matched,base)
                                                     if i in required),
                engine_steps=matched, optional_not_observed=[i for i,*_ in candidates if i not in matched],
                coverage_pct=100*hits/(len(base)*48), all_observed_edges_direct=complete==len(base),
                projection_sha256=sha(projection_bytes), direct_sha256=sha(direct_bytes),
                engine_sha256=[sha(x) for x in logs], projection_worker_sha256=tw_hashes,
                proof_scope="GDN merge only" if verify else "execution coverage only")


if __name__=="__main__":
    if len(sys.argv)!=4:
        raise SystemExit("usage: vtc22_coverage.py OWNER PROJECTION_JSON VTC22_AUDIT_JSON")
    print(json.dumps(inspect(*sys.argv[1:]),sort_keys=True,allow_nan=False))
