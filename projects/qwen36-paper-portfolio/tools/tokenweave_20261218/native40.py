"""Read-only native comparison for S38 first-token differences on yyp.

Use the frozen natural reference for the verdict. The other native arms
are cross-checks, never a request-wise selection of a better reference.
Only the ordinal of receipt of the first token is observable without
worker evidence. It must not be interpreted as a scheduler slot.
"""
from pathlib import Path
import json
import sys
import case27
import free_compare as fc
import q64_audit as a
from free26_sse import first

ARMS = (
    ("native", "q64cap-A-natural02.yGux2Bo8/native", "3a5d0fc9324f1ca80b28f4f30c8d7332a00202f9c89168f5d533e850bb995c55"),
    ("native", "tw19-a64-r2.nlf841SX/native", "ef08efc9eeed996d5cd960ff86071213ad9d8f54e69740adb128433270e568b9"),
    ("ordered", "tw23-ra.retry1.5eUvYvum/Aobs", "0d2850639db43d5b2818e6c4fb9b487b62744b5690a7517279881e90701a10ec"),
    ("ordered", "tw24-r2.edWxki23/Aobs", "0a6f18f82ff0608f1cd44213d65bc9d47eb5635234d14f26439e2d9a2e943ed9"),
    ("verify", "tw38-lv.auRzbUnF/candidate", "265c727ed57adfbadca83fd0f7dc7961edee9aabcb836eb8043b976cfdfc41b4"),

    ("observe", "tw22-na.SlzDKwOY/Aobs", "21714ba7319ae5378b736095cb7137c81e2f4d29a4a3f1285f6b6e9cabffc8e9"),
    ("observe", "tw23-pa.Mv47P7yi/Aobs", "e6289d290a54a2d21831ab23f2a5e064b64549b89ebf7044854b6a2c7cf19657"),

    ("ordered", "tw24-a2.U9Uabg6O/Aobs", "ec288f471cd803926b2bbc637c6dfaa3748c617ad6c6bc76ef2bf832ff6e1a33"),
    ("observe", "tw27-a64.dBUWCdn5/Aobs", "049e29eeacf0b61a457196a563b724137683acf1dca3e63975d4a80ead34a210"),
    ("ordered", "tw27-r64.2KhiVcmZ/Aobs", "204a8bf64ca9e66f3bec31e854638efb4fc78db0f5ae9d927dedf44564851884"),
    ("observe", "tw38-statea.UOtTjDRv/Aobs", "069421e6cd7baef237e99706f6eb7d954bf915dc1854af32c5b9cc3eed0abe2b"),
)
# The earlier A2 archives did not use a separate full listing here.
# Recheck its native plan, each original HTTP receipt and the ordered files.
A2 = "tw19-a64-r2.nlf841SX"
A2_HTTP = "b6451b797d5f7d75a757374ca81a99994e822ff8ccf6247791c6718a8f1485ab"
LISTS = {
    "tw38-statea.UOtTjDRv": ["tw38-oracle.PYEzbwtI", "d98eb913126cb50b91f565ba0480981e83b36154d6379d073db4692e63f4ca69"],
    "tw38-lv.auRzbUnF": [
        "tw38-oracle.PYEzbwtI/site",
        "22445501f0a687047132de8fbec1d45918d095feb0089c2331d585d89af51d71"
    ],
    "q64cap-A-natural02.yGux2Bo8": [
        "pressure02",
        "b781155b784eeb699f7558ce258375b29c63e65bcc787842f5b091c44d51bc6f"
    ],
    "tw27-a64.dBUWCdn5": [
        "tw19wd",
        "9d8bd13046c9799790c58f31ae9f430bfed461711e602f8658d48087a5552dcd"
    ],
    "tw23-ra.retry1.5eUvYvum": [
        "tw19wd",
        "0160b7470192209f745a19f825f84a79651a06d59e32671025fcc44c67278087"
    ],
    "tw24-a2.U9Uabg6O": [
        "tw19wd",
        "f23d7e30393995f83663e8402928eee4c959917b0fdd2fd170829406fe3af638"
    ],
    "tw22-na.SlzDKwOY": [
        "tw19wd",
        "ad72231ffc56dac52574b5230324440757b676b8cfde918f34fb093b903c7b32"
    ],
    "tw23-pa.Mv47P7yi": [
        "tw19wd",
        "f5026ddf3f36ff703a15fde2d03b2ce3eec0c7ee86b44cb29e1ccc83b6268367"
    ],
    "tw27-r64.2KhiVcmZ": [
        "tw19wd",
        "36cb7f29c38bb0e2f2d69fe1388d0a72861e7eb74f0bd776b12a8dca2a6473c9"
    ],
    "tw24-r2.edWxki23": [
        "tw19wd",
        "1a5950b6e31d8394478cf18f4de32f76822bcd1db357c72886b651c869959f6c"
    ]
}

def seal(scope, owner, root):
    d = scope/"hypic-c16-v030.ij5eJbRr"
    if owner.name != A2:
        base, pin = LISTS[owner.name]
        listing = d/base/(owner.name+".evidence")
        fc.check(a.digest(listing) == pin, "historical listing")
        a.check_list(owner,listing,full=True)
    else:
        import hashlib
        h=hashlib.sha256()
        client=root/"client"
        files=[root/"ENTRY_PLAN.json",client/"CLIENT_RESULT.json"]
        for k in sorted(fc.KEYS):
            files.extend(client/k/x for x in ("request.json","receipt.json","response.sse"))
        for path in files:
            fc.check(not path.is_symlink() and root in path.resolve().parents, "client path")
            h.update(hashlib.sha256(path.read_bytes()).digest())
        fc.check(h.hexdigest()==A2_HTTP, "native control HTTP seal")


def first_emissions(root, plan, rows):
    """Match all four historical samplers, engine, SSE, then raw first logits."""
    import audit_observe as obs
    import first22_probe as original
    source = plan["plugin_hashes"]["tw_observe.py"]
    fc.check(source == a.digest(root/"site"/"tw_observe.py") and
             not (root/"q38_weave").exists(), "unexpected sampler source")
    cases = {obs.token_hash(fc.read(root/"client"/key/"request.json")["prompt"]):r
             for key,r in zip(fc.KEYS,rows)}
    frames,_,_ = obs.trace(root/"q38_observe",65536,source)
    log = "\n".join((root/f"server.{k}").read_text(errors="replace") for k in ("stdout","stderr"))
    series = [tuple(map(int,m)) for m in fc.FRAME.findall(log)]
    fc.check(series and all(y[0]==x[0]+1 for x,y in zip(series,series[1:])), "engine continuity")
    events,_,_,_ = obs.bind(frames,cases,65536,[x[1:] for x in series])
    layout = [f["rows"] for f in frames]
    old = json.loads((root/"q38_observe"/"sample-0.jsonl").read_bytes().splitlines()[0])
    header,*items = [json.loads(v) for v in (root/"q38_first22"/"rank-0.jsonl").read_bytes().splitlines()]
    fc.check(header==dict(old,schema=original.SCHEMA,runner=original.RUNNER), "observer PID")
    recs = original._bind(dict(layout=layout,rows=rows,events=list(events.values())),items)
    order = list(dict.fromkeys(r[0] for frame in layout for r in frame))[2:]
    fc.check(len(order)==32, "worker order")
    for key in ("request-01","request-23"):
        r = recs[key]
        r["worker_rank"] = order.index(r["prompt"])+1
    return recs


def position(record, target_id, reference_id):
    import audit_observe as obs
    target = obs.token_hash([target_id])
    reference = obs.token_hash([reference_id])
    return dict(worker_rank=record["worker_rank"],first_step=record["step"],
                first_slot=record["slot"],query_rows=record["query_rows"],
                chunks=len(record["history"]),offset=record["offset"],
                tied_top_two=record["margin"]==0, gap=record["margin"],
                reference_rank_in_native=1 if reference==record["top1"] else
                                         2 if reference==record["top2"] else None,
                chosen_top2=record["choice"]==record["top2"],
                chosen_top1=record["top1"]==record["choice"],
                target_rank_in_native=1 if target == record["top1"] else
                                      2 if target == record["top2"] else None)


def arm(scope, role, name, pin):
    root = scope/name
    owner = root.parent
    fc.check(not root.is_symlink() and not owner.is_symlink() and owner.parent == scope
             and a.digest(owner/"SHA256SUMS") == pin, "owner digest")
    a.closed(owner)
    seal(scope, owner, root)
    plan = fc.read(root/"ENTRY_PLAN.json")
    fc.check(plan["simultaneous"] is True and not plan.get("profiling")
             and plan["pins"]["prompts"] == a.FROZEN, "runtime")
    plug = [x["key"] for x in plan.get("spec", {}).get("plugins", [])]
    if role == "native":
        fc.check(not plug and plan["arm"] == "A" and not (root/"site").exists(), "native")
    elif role == "verify":
        fc.check(plan["arm"] == "B" and plug == ["q38_weave"]
                 and plan["plugin_env"]["Q38_WEAVE_MODE"] == "verify", "verification")
    elif role == "observe":
        fc.check(plan["arm"] == "Aobs" and plug == ["q38_observe"]
                 and plan["free_admission"] is True, "observed native")
    else:
        fc.check(role == "ordered" and plan["arm"] == "Aobs" and
                 plug == ["q38_observe","q38_wave"] and plan["free_admission"] is False
                 and plan["ordered_api_only"] is True, "ordered native")
    folder = root/"client"
    doc = fc.read(folder/"CLIENT_RESULT.json")
    summaries = doc["warmups"] + doc["measured"]
    fc.check(not doc["error"] and doc["concurrency"] == 32 and
             [v["key"] for v in summaries] == fc.KEYS, "BS32 inventory")
    rows = [fc.case(folder/k, s, 65536, i >= 2)
            for i,(k,s) in enumerate(zip(fc.KEYS, summaries))]
    timed = rows[2:]
    fc.check(fc.sha("".join(r["request"] for r in rows).encode()) == fc.INPUTS[65536][1]
             and doc["release_ns"] <= min(r["submit"] for r in timed)
             and max(r["submit"] for r in timed) < min(r["end"] for r in timed)
             and len({r["response"] for r in rows}) == 34, "request identity or barrier")
    return dict(name=owner.name, role=role, core=case27.core(plan),
                initial=first_emissions(root,plan,rows) if role=='observe' else {},
                ids=[r["ids"] for r in timed], submit=fc.ranks(timed, "submit"),
                first=fc.ranks(timed, "first"), warm=[r["ids"] for r in rows[:2]])


def contrast(l, r, key):
    x,y = l["initial"][key],r["initial"][key]
    fc.check(x["prompt"] == y["prompt"] and x["request"] == y["request"], "inputs")
    u,v=x["history"],y["history"]
    first = next((i+1 for i,(m,n) in enumerate(zip(u,v)) if m!=n),None)
    if first is None and len(u)!=len(v):
        first=min(len(u),len(v))+1
    return dict(owners=[l["name"],r["name"]],request=key,
                history_equal=u==v, first_different_chunk=first,
                differing_chunks=[dict(index=i+1,left=list(lx),right=list(rx)) for i,(lx,rx)
                                   in enumerate(zip(u,v)) if lx!=rx],
                emission_slot_equal=u[-1]==v[-1], sampling_shape_equal=x["shape"]==y["shape"],
                hidden_equal=x["hidden"]==y["hidden"], logits_equal=x["logits"]==y["logits"],
                top_two_same_set={x["top1"],x["top2"]}=={y["top1"],y["top2"]},
                same_choice=x["choice"]==y["choice"])


def comparison(rows):
    ref = rows[0]
    target, = [r for r in rows if r["role"] == "verify"]
    fc.check(ref["name"] == a.BASELINE and all(r["core"] == ref["core"]
             and r["warm"] == ref["warm"] for r in rows), "stack or warmups")
    fc.check(len({v["name"] for v in rows}) == len(rows), "repeated owner")
    delta = [first(x,y) for x,y in zip(ref["ids"],target["ids"])]
    fc.check([i for i,x in enumerate(delta) if x == 1] == [1,23] and
             delta.count(None) == 5, "unexpected S38 comparison")
    out = []
    for r in rows:
        def detail(i):
            return dict(submit_rank=r["submit"][i], receipt_rank=r["first"][i],
                        score=position(r["initial"][f"request-{i:02}"],target["ids"][i][0],ref["ids"][i][0])
                        if r["initial"] else None,
                        first_vs_ref=first(ref["ids"][i],r["ids"][i]),
                        first_vs_s38=first(target["ids"][i],r["ids"][i]))
        out.append(dict(owner=r["name"], role=r["role"], req01=detail(1), req23=detail(23),
                        exact_vs_ref=sum(a==b for a,b in zip(r["ids"],ref["ids"])),
                        exact_vs_s38=sum(a==b for a,b in zip(r["ids"],target["ids"]))))
    groups = {}
    for kind in ("native","observe","ordered"):
        chosen = [r for r in rows if r["role"] == kind]
        fc.check(chosen, "missing native group")
        match, whole = [], []
        for i,k in enumerate(delta):
            if k is None:
                continue
            if any(r["ids"][i][:k] == target["ids"][i][:k] for r in chosen):
                match.append(i)
            if any(r["ids"][i] == target["ids"][i] for r in chosen):
                whole.append(i)
        groups[kind] = dict(owners=len(chosen), also_seen_through_first_change=match,
                            also_seen_full_stream=whole)
    observers = [r for r in rows if r["role"]=="observe"]
    contrasts = [contrast(l,r,key) for j,l in enumerate(observers)
                 for r in observers[j+1:] for key in ("request-01","request-23")]
    return dict(arms=out, native_pairs=contrasts, descriptive_only=groups, causal_attribution=False,
                same_schedule=False, new_acceptance=False, formal=False)


if __name__ == "__main__":
    scope = Path(sys.argv[1]).resolve(strict=True)
    print(json.dumps(comparison([arm(scope,*spec) for spec in ARMS]),
                     sort_keys=True, allow_nan=False))
