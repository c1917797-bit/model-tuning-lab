"""On-host diagnostic for two native runs and one TokenWeave run.

Use already independently audited MAIN owner directories (not their arm subdirs).
No plugin loading, server changes or external input. Never export tokens, request
bodies, credentials or response IDs. SSE packet sizes and first HTTP token ranks
are observations only. They are not draft acceptances or worker slot indices.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re


NAMES = ("A1", "A2", "B")
KEYS = [f"warmup-{i:02}" for i in range(2)] + [f"request-{i:02}" for i in range(32)]
BASE = "ascend,ascend_kv_connector,ascend_model_loader,ascend_service_profiling,ascend_model"
# Ordered raw request hashes from mixedReview01/segments01.json, including warmups.
INPUTS = {
    32768: ("d822f49d6d28fd33dc73e0217e925518044a928a898277006b63a4ea68b3ab99",
            "6e26721302b63399efe441e7495bda82a514fc5df57b65fa87f529e4e0b7a7ef", 16128),
    65536: ("ac61bd44c17e9420c642ed16891edf8714b2184bc4db9a623c48cbf79b0e9ea6",
            "52c3603b4a9572dd91ce1d636cbe95ae65b995550e603d31259f82b551285b2d", 0)
}
FRAME = re.compile(r"Iteration\((\d+)\): (\d+) context requests, (\d+) context tokens, "
                   r"(\d+) generation requests, (\d+) generation tokens, iteration elapsed time:")


def check(ok, label):
    if not ok:
        raise ValueError(label)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def identity(root, plan, candidate):
    argv = list(plan["argv"])
    def value(key):
        check(argv.count(key) == 1, "argument " + key)
        return argv[argv.index(key)+1]
    length = int(value("--max-model-len"))-512
    check(length in INPUTS and plan["pins"]["prompts"] == INPUTS[length][0] and
          plan["simultaneous"] is True and not plan.get("profiling", False) and
          plan["formal_comparison"] is False and "--enforce-eager" not in argv and
          "--enable-prefix-caching" in argv and "--no-async-scheduling" in argv and
          value("--max-num-seqs")=="32" and value("--max-num-batched-tokens")=="8064"
          and value("--tensor-parallel-size")=="4" and value("--dtype")=="bfloat16"
          and value("--gpu-memory-utilization")=="0.94" and
          json.loads(value("--speculative-config"))==dict(method="qwen3_5_mtp",num_speculative_tokens=1)
          and int(value("--port"))==plan["port"],"wrong Q32/Q64 protocol")
    graph = json.loads(value("--compilation-config"))
    check(graph["mode"]==3 and graph["cudagraph_mode"]=="FULL_DECODE_ONLY"
          and graph["pass_config"]["enable_sp"] is False, "decode graph")
    argv[argv.index("--port")+1]="PORT"
    if candidate:
        plugin, = plan["spec"]["plugins"]
        env = plan["plugin_env"]
        check(plan["arm"]=="B" and not plan["spec"].get("ordered_ms") and
              plugin["key"]=="q38_weave" and plugin["module"]=="tw_live"
              and env["VLLM_PLUGINS"]==BASE+",q38_weave" and
              env["Q38_WEAVE_MODE"]==plugin["env"]["Q38_WEAVE_MODE"]=="measure",
              "need a free, single-plugin timing B")
        pins = plan["plugin_hashes"]
        check(set(pins)==set(plugin["files"]) and {"tw_live.py","tw_stream.py"}<=set(pins)
              and all(Path(name).name==name and sha((root/"site"/name).read_bytes())==pin
                      for name,pin in pins.items()), "deployed plugin")
        for rank in range(4):
            path = root/"q38_weave"/f"rank-{rank}.jsonl"
            lines = path.read_bytes().splitlines()
            head, first = map(json.loads,lines[:2])
            check(head["rank"]==rank and head["physical"]==rank+2 and head["verify"] is False
                  and head["source"]==pins["tw_live.py"] and head["core"]==pins["tw_stream.py"]
                  and first["step"]==1 and first["calls"]==63, "no timing hit")
    else:
        check(plan["arm"]=="A" and plan["plugins"]==BASE and plan["plugin_sha"] is None
              and not plan.get("plugin_env") and not (root/"site").exists()
              and not (root/"pressure.jsonl").exists(),"not an unmodified native A")
    return length, argv, plan["pins"], plan["base_env_sha"]


def case(folder, summary, length, measured):
    r = read(folder/"receipt.json")
    wire = (folder/"response.sse").read_bytes()
    check(sha((folder/"request.json").read_bytes())==r["request_sha256"] and
          sha(wire)==r["sse_sha256"] and r["key"]==folder.name and r["http_status"]==200 and
          not r["error"] and summary["ok"] and r["response_id"],"request or SSE binding")
    data = [l[5:].strip() for l in wire.splitlines() if l.startswith(b"data:")]
    check(data and data.pop()==b"[DONE]", "SSE termination")
    events = [json.loads(e) for e in data]
    choices = [c for e in events for c in e.get("choices",[])]
    chunks = [c["token_ids"] for c in choices if c.get("token_ids")]
    received = [e for e in r["events"] if e["token_ids"]]
    usage, = [e["usage"] for e in events if e.get("usage") is not None]
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    ids = [t for chunk in chunks for t in chunk]
    check(all(e.get("id") in (r["response_id"],None) and "error" not in e for e in events)
          and all(c["index"]==0 for c in choices) and
          [c["finish_reason"] for c in choices if c.get("finish_reason")]==["length"]
          and chunks==[e["token_ids"] for e in received] and len(ids)==512 and
          all(type(t) is int and t>=0 for t in ids) and ids==r["output_token_ids"]
          and usage["prompt_tokens"]==length and usage["completion_tokens"]==512 and
          (not measured or (type(cached) is int and cached==INPUTS[length][2])),
          "raw response or APC")
    widths = [len(c) for c in chunks]
    check(widths[0]==1 and set(widths)<={1,2},"unexpected MTP1 SSE packetization")
    check(r["submit_ns"]<=received[0]["received_ns"]<=r["done_ns"],"timing")
    return dict(submit=r["submit_ns"], first=received[0]["received_ns"], end=r["done_ns"],
                request=r["request_sha256"], response=r["response_id"], ids=ids, widths=widths,
                cached=cached, sse=r["sse_sha256"])


def load(owner, name):
    candidate = name=="B"
    root = owner/("candidate" if candidate else "native")
    plan = read(root/"ENTRY_PLAN.json")
    ident = identity(root,plan,candidate)
    length = ident[0]
    pid = read(root/"pid.json")
    check(read(owner/"exit_code")==0 and read(root/"cleanup.json")==dict(pid=pid["pid"], server_exit=0),
          "owner or cleanup")
    client = root/"client"
    result = read(client/"CLIENT_RESULT.json")
    check(result["arm"]==root.name and len(result["warmups"])==2 and len(result["measured"])==32
          and result["concurrency"]==32 and not result["error"],"client")
    rows = [case(client/key,summary,length,i>=2)
            for i,(key,summary) in enumerate(zip(KEYS,result["warmups"]+result["measured"]))]
    release = result["release_ns"]
    timed = rows[2:]
    check(sha("".join(r["request"] for r in rows).encode())==INPUTS[length][1],
          "ordered frozen request digest")
    check(rows[0]["end"]<=rows[1]["submit"]<=rows[1]["end"]<=release<=min(r["submit"] for r in timed)
          and max(r["submit"] for r in timed)<min(r["first"] for r in timed), "overlap or warmup")
    log = "\n".join((root/f"server.{k}").read_text(errors="replace") for k in ("stdout","stderr"))
    frames = [tuple(map(int,m)) for m in FRAME.findall(log)]
    bursts = [i for i,f in enumerate(frames) if f[2] and
              (not i or (not frames[i-1][2] and frames[i-1][3]>0))]
    check(len(bursts)>=3 and all(a[0]+1==b[0] for a,b in zip(frames,frames[1:]))
          and "FULL_DECODE_ONLY" in log and re.search("graph captur|capturing.*graph",log,re.I),
          "engine continuity")
    steps = [f[1:] for f in frames[bursts[2]:]]
    check(sum(s[1] for s in steps)==32*(length-INPUTS[length][2]),"context drift")
    info = dict(owner=owner.name, plan_sha256=sha((root/"ENTRY_PLAN.json").read_bytes()),
                sse_set_sha256=sha("".join(r["sse"] for r in rows).encode()),
                steps=len(steps),mixed_steps=sum(p>0 and d>0 for p,c,d,g in steps),
                excess_generation_steps=sum(g>2*d for p,c,d,g in steps),
                submit_spread_ms=(max(r["submit"] for r in timed)-release)/1e6,
                packet_widths=Counter(w for r in timed for w in r["widths"]))
    return dict(rows=rows,ident=ident,steps=steps,release=release,pid=(pid["pid"],str(pid["start_ticks"])),
                baseline=plan.get("baseline"),info=info)

def first_diff(left, right):
    """1-based, with an explicit tail check for unequal step counts."""
    return next((i for i,(l,r) in enumerate(zip(left,right),1) if l!=r),
                min(len(left),len(right))+1 if len(left)!=len(right) else None)


def packet(row, token):
    if token == 1:
        return "first"
    end = 0
    for width in row["widths"]:
        end += width
        if end>=token:
            return "single" if width==1 else ("pair_end" if end==token else "pair_start")
    raise ValueError("packet range")


def ranks(rows, key):
    vals = [r[key] for r in rows]
    check(len(set(vals))==len(vals), "ambiguous "+key+" order")
    order = sorted(range(len(vals)),key=vals.__getitem__)
    return [order.index(i)+1 for i in range(len(order))]


def movement(left, right, changed):
    bins = {}
    for a,b,d in zip(left,right,changed):
        n = abs(a-b)
        bucket = "0" if n==0 else "1-3" if n<=3 else "4-7" if n<=7 else "8-15" if n<=15 else "16-31"
        c = bins.setdefault(bucket,dict(total=0,diverged=0))
        c["total"] += 1
        c["diverged"] += int(d is not None)
    pairs = sum((x-a)*(y-b)<0 for j,(a,b) in enumerate(zip(left,right))
                for x,y in zip(left[:j],right[:j]))
    return dict(inversions=pairs, by_abs_rank_shift=bins)


def pair(l, r, details):
    left,right = l["rows"][2:],r["rows"][2:]
    diffs = []
    cuts = Counter()
    kinds = Counter()
    per_request = {}
    for key,a,b in zip(KEYS[2:],left,right):
        d = first_diff(a["ids"],b["ids"])
        diffs.append(d)
        w = first_diff(a["widths"],b["widths"])
        cut = 1+sum(a["widths"][:w-1]) if w else None
        kind = None
        if d is None:
            relation = "exact_width_change" if cut else "exact_equal_widths"
        else:
            relation = ("equal_widths" if cut is None else "width_change_before" if cut<d
                        else "width_change_at" if cut==d else "width_change_after")
            kind = packet(a,d)+"->"+packet(b,d)
            kinds[kind] += 1
        cuts[relation] += 1
        if details:
            per_request[key] = dict(first_difference=d,first_packet_cut_change=cut,packets=kind)
    stats = dict(measured_exact=diffs.count(None),first_token_differences=diffs.count(1),
                 warm_exact=sum(a["ids"]==b["ids"] for a,b in zip(l["rows"][:2],r["rows"][:2])),
                 first_geometry_difference=first_diff(l["steps"],r["steps"]),
                 packet_relation=cuts,packets_at_first_difference=kinds,
                 **{k:movement(ranks(left,k),ranks(right,k),diffs) for k in ("submit","first")})
    if details:
        stats["requests"] = per_request
    return stats


def category(a,b,c):
    if a==b:
        return "all_equal" if b==c else "B_differs"
    return "A2_differs" if a==c else "A1_differs" if b==c else "all_distinct"


def compare(a1,a2,b,details=False):
    runs = [a1,a2,b]
    check(a1["ident"]==a2["ident"]==b["ident"],"stack or launch drift")
    check(b["baseline"]==a1["info"]["owner"],"B points at a different A1")
    for section,key in (("info","owner"),("info","sse_set_sha256"),(None,"pid"),(None,"release")):
        check(len({(r[section] if section else r)[key] for r in runs})==3,"repeated run "+key)
    for run in runs:
        check(len(run["rows"])==34 and len({r["response"] for r in run["rows"]})==34,
              "missing or repeated stream")
    for rows in zip(*(r["rows"] for r in runs)):
        check(len({(row["request"],row["cached"]) for row in rows})==1,"request or APC drift")
    pairs = {NAMES[i]+"_"+NAMES[j]:pair(runs[i],runs[j],details)
             for i,j in [(0,1),(0,2),(1,2)]}
    positions = [ranks(r["rows"][2:],"first") for r in runs]
    seq,initial,closeness = Counter(),Counter(),Counter()
    observations = {}
    for i,rows in enumerate(zip(*(r["rows"][2:] for r in runs))):
        outputs = [row["ids"] for row in rows]
        seq[category(*outputs)] += 1
        diff = next((j for j,t in enumerate(zip(*outputs),1) if len(set(t))>1),None)
        state = category(*(ids[diff-1] for ids in outputs)) if diff else "all_equal"
        initial[state] += 1
        first = [pos[i] for pos in positions]
        if state in ("A1_differs","A2_differs","all_distinct"):
            x,y,z = first
            near = abs(x-z)-abs(y-z)
            if state=="all_distinct":
                result = "neither"
            elif near==0:
                result = "tie"
            else:
                result = "nearer" if (near<0)==(state=="A2_differs") else "farther"
            closeness[result] += 1
        if details:
            observations[KEYS[i+2]]=dict(first_http_ranks=first,first_difference=diff,initial=state)
    result = dict(protocol=dict(input=a1["ident"][0],output=512,bs=32,
                                request_set_sha256=INPUTS[a1["ident"][0]][1]),
                  runs={n:r["info"] for n,r in zip(NAMES,runs)},pairs=pairs,
                  measured_sequence=seq,earliest_token_on_common_prefix=initial,
                  where_natives_disagree_first_B_matches_by_HTTP_rank=closeness,
                  native_AA_varies=pairs["A1_A2"]["measured_exact"]<32,
                  formal_performance=False,causal_attribution=False,same_schedule_certified=False,
                  worker_slots_observed=False,draft_acceptance_observed=False,
                  order=["A1","A2","B"],index_base=1)
    if details:
        result["requests"]=observations
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in NAMES:
        parser.add_argument(name,type=Path)
    parser.add_argument("--detail",action="store_true",help="Include per-request ranks and cuts")
    args = parser.parse_args()
    roots = [getattr(args,n).resolve(strict=True) for n in NAMES]
    check(len(set(roots))==3,"repeat owner")
    print(json.dumps(compare(*(load(p,n) for p,n in zip(roots,NAMES)),details=args.detail),
                     sort_keys=True,separators=(",",":")))


if __name__ == "__main__":
    main()
