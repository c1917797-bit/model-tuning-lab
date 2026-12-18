"""Online checkpoint opportunity on public QuALITY v1.0.1 dev. No model call."""
from collections import Counter, deque
from hashlib import sha256
import argparse
import json
from pathlib import Path
import random
import sys
import zipfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"sparse_prefix_ascend"))
from planner import overlap_histogram, solve_distribution_aware
from tokenizers import Tokenizer


def require(ok, note):
    if not ok:
        raise ValueError(note)


def load(archive, tokenizer, split="dev"):
    require(sha256(archive.read_bytes()).hexdigest()=="58552970c3dc4fe199654579e9f74139becd90fca61ddc2eb0b0d82cbb437341",
            "expected original QuALITY v1.0.1 archive")
    digests={"dev":"99852d874994078e4b4112b71ceca4dd35aa3a24ff6d3a35c051be25295b4fef",
             "train":"4011e9952d5395beb8ff7637b963481a400630c1bbe2f40dc0d83f5d59f926ed"}
    require(split in digests,"unknown split")
    with zipfile.ZipFile(archive) as z:
        data=z.read("QuALITY.v1.0.1.htmlstripped."+split)
    require(sha256(data).hexdigest()==digests[split],"split digest")
    require(sha256(tokenizer.read_bytes()).hexdigest()=="0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3",
            "target tokenizer")
    tk=Tokenizer.from_file(str(tokenizer))
    tk.no_padding()
    tk.no_truncation()
    unique=set()
    for line in data.splitlines():
        obj=json.loads(line)
        # A plain instruction followed by unmodified article, question and options.
        prefix="<|im_start|>user\nRead this article.\n"+obj["article"]
        article_end=len(tk.encode(prefix,add_special_tokens=False).ids)
        texts=[]
        for q in obj["questions"]:
            require(len(q["options"])==4,"choice count")
            choices="\n".join(f"{letter}. {text}" for letter,text in zip("ABCD",q["options"]))
            texts.append(prefix+"\n\nQuestion: "+q["question"]+"\n"+choices+
                "\nReply with one letter.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
            require(q["question_unique_id"] not in unique,"duplicate question")
            unique.add(q["question_unique_id"])
        for enc in tk.encode_batch(texts,add_special_tokens=False):
            ids=enc.ids
            require(1026<=len(ids)<=40960-32,"outside the explicit workload")
            yield tuple(ids),article_end


def policies(end,article,absolute,relative):
    n=end//128
    def clean(plan):
        return tuple(sorted({p for p in plan if 1024<=p<=end}))
    balanced=clean([((end+1)*j//3)//128*128 for j in (1,2)])
    return dict(balanced=balanced,tail=clean((end-128,end)),
                tail_guard=clean((end-256,end-128)),
                absolute=clean(absolute) or balanced,
                relative=clean((p*n//128)*128 for p in relative) or balanced,
                document=clean((article//128*128,(article//128-1)*128)))


def solution(depths,unit):
    if not any(depths):
        return ()
    histogram=overlap_histogram(depths,max_length=128*unit,block_size=unit,decay=0.99)
    return solve_distribution_aware(histogram,checkpoint_budget=2,block_size=unit).positions


def evaluate(trace,cap):
    history=deque(maxlen=cap)
    abs_hist,relative_hist=[],[]
    absolute,relative=(),()
    totals=Counter()
    slots=Counter()
    coverage=Counter()
    for i,(ids,article) in enumerate(trace):
        if i and i%10==0:
            absolute=solution(abs_hist,128)
            relative=solution(relative_hist,1)
        end=min(16384,len(ids)-2)//128*128
        positions=policies(end,article,absolute,relative)
        opts=Counter()
        owner=0
        for prev,plan in reversed(history):
            if prev[:1024]!=ids[:1024]:
                continue
            hi=min(end,len(prev))//128
            lo=8
            while lo<hi:
                m=(lo+hi+1)//2
                if prev[:128*m]==ids[:128*m]:
                    lo=m
                else:
                    hi=m-1
            d=lo*128
            if d>opts["block"]:
                opts["block"]=d
                owner=len(prev)
            for name,points in plan.items():
                opts[name]=max(opts[name],max((x for x in points if x<=d),default=0))
        depth=opts["block"]
        abs_hist.append(depth)
        relative_hist.append(depth*128//owner if owner else 0)
        totals.update(opts)
        coverage.update(k for k,n in opts.items() if n)
        slots.update({k:len(v) for k,v in positions.items()})
        slots["block"]+=end//128
        history.append((ids[:end],positions))
    return dict(last_K=cap,n=len(trace),input_tokens=sum(len(t[0]) for t in trace),reused=totals,
                requests=coverage,allocated_positions=slots)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("archive",type=Path)
    p.add_argument("tokenizer",type=Path)
    args=p.parse_args()
    cases=list(load(args.archive,args.tokenizer))
    require(len(cases)==2086,"unexpected dev count")
    shuffled=cases.copy()
    random.Random(20261218).shuffle(shuffled)
    print(json.dumps({tag:[evaluate(stream,k) for k in (1,35)] for tag,stream in
                      [("source",cases),("shuffled",shuffled)]},sort_keys=True,allow_nan=False))
