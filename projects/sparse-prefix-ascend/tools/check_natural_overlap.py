"""Streaming opportunity analysis, no inference, text or IDs exported.

Supply the staged validation folder's tokenizer and local LongBench inputs.
A retained entry owns its checkpoints at insertion. Never give a replan
retrospective credit or peek at a future request's overlap.
"""
import json
from collections import Counter, deque
from hashlib import sha256
from pathlib import Path
from planner import overlap_histogram, solve_distribution_aware

B = 128
M = 2
L = 16384
COLD = (8192,12288)


def solve(depths):
    if not any(depths):
        return COLD
    histogram = overlap_histogram(depths,max_length=L,block_size=B,decay=0.99)
    plan = solve_distribution_aware(histogram,checkpoint_budget=M,block_size=B)
    return tuple(i for i in plan.positions if i>=1024)


def roll(trace,capacity):
    history,seen = deque(maxlen=capacity),[]
    covered = Counter({k:0 for k in ("fixed","balanced","mid_end","dp","clairvoyant")})
    hits = Counter()
    plan = COLD
    for i,ids in enumerate(trace):
        if i and i%10==0:
            plan=solve(seen)
        end = min(len(ids)-2,L)//B*B
        slots = dict(fixed=COLD,balanced=tuple(j*(end+1)//3//B*B for j in (1,2)),
                     mid_end=(end//2//B*B,end), dp=plan)
        opts = Counter()
        for old,positions in history:
            size = min(end,len(old))
            depth = next((i for i in range(size) if ids[i]!=old[i]),size)//B*B
            depth = depth if depth>=1024 else 0
            opts["clairvoyant"]=max(opts["clairvoyant"],depth)
            for name,points in positions.items():
                opts[name]=max(opts[name],max((x for x in points if 1024<=x<=depth),default=0))
        seen.append(opts["clairvoyant"])
        covered.update(opts)
        hits.update(k for k,n in opts.items() if n)
        history.append((ids[:end],slots))
    return dict(last_K=capacity,n=len(trace),prompt_tokens=sum(map(len,trace)),
                reused=dict(covered),requests={k:hits[k] for k in covered},
                final_plan=plan,ratio_of_max_pct=100*covered["dp"]/covered["clairvoyant"]
                if covered["clairvoyant"] else None)


def run():
    from tokenizers import Tokenizer
    from prefix_longbench import CHAT
    from prefix_quality import ais, prepare
    root = Path(__file__).resolve().parent
    tok = Tokenizer.from_file(str(root/"model/tokenizer.json"))
    tok.no_truncation()
    tok.no_padding()

    def encode(s):
        return tok.encode(CHAT.format(s),add_special_tokens=False).ids

    cfg,_,bodies=prepare(root/"data.json",root/"127.json","qwen38-27b",16,3)
    source=(root/"data.json").read_bytes()
    if sha256(source).hexdigest()!="15d61c22d92c96900b3c4948b6aeea218d3214b676a65df48e7b8555604c7fe2":
        raise RuntimeError("changed dataset")
    proxy=[encode(json.loads(raw)["messages"][0]["content"]) for raw in bodies]
    if len(proxy)!=127 or sum(map(len,proxy))!=2967281:
        raise RuntimeError("tokenization mismatch")
    rows=json.loads(source)
    groups=Counter(x["context"] for x in rows)
    repeated=[encode(ais.build_case("longbenchv2",x)[0]) for x in rows if groups[x["context"]]>1]
    fits=[ids for ids in repeated if len(ids)<=40960-1024]
    return dict(source=cfg["data_sha256"], repeated_n=len(repeated), eligible_n=len(fits),
                policy="Insertion plans only. Last K entries, no runtime or memory claim.",
                proxy=[roll(proxy,k) for k in (1,2,35,127)],
                repeated=[roll(fits,k) for k in (1,2,35)])


if __name__=="__main__":
    print(json.dumps(run(),allow_nan=False))
