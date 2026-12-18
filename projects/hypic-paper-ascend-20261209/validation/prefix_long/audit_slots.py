"""Correlate physical slot placement with the first differing decoder step."""
import argparse
from collections import Counter
import json
from pathlib import Path
from audit_free import load_run
from compare_long import test


def position(case, at):
    return next((len(batch), slot) for step, batch, slot in case["steps"] if step == at)


def compare_rows(left, right, x, y):
    result = []
    for key, a in left.items():
        if not key.startswith(x + "-"):
            continue
        b = right[y + "-" + str(a["q"])]
        first = None
        def actual(c):
            return ((step, (len(batch),slot)) for step, batch,slot in c["steps"]
                    if 2 <= step <= len(c["ids"]))
        for (step,la),(other,lb) in zip(actual(a),actual(b)):
            test(step==other, "decode step mismatch")
            if la != lb:
                first = [step, la, lb]
                break
        la, lb = position(a, 2), position(b, 2)
        test(la[0] == lb[0] == 8, "expected eight-way first decode")
        result.append(dict(q=a["q"], slots=[la[1],lb[1]], same=la==lb,
                           same_logits=a["top"][2][0]==b["top"][2][0],
                           exact=a["ids"]==b["ids"] and a["finish"]==b["finish"],
                           first_shape_or_slot_change=first))
    test(len(result)==8, "missing paired request")
    return result


def summarize(a, b):
    groups = dict(AA=compare_rows(a,a,"first","second"),
                  BB=compare_rows(b,b,"first","second"),
                  AB1=compare_rows(a,b,"first","first"),
                  AB2=compare_rows(a,b,"second","second"))
    counts = Counter((r["same"],r["same_logits"],r["exact"])
                     for g in groups.values() for r in g)
    return dict(paired_observations=32, distinct_prompts=8,
                counts=[dict(same=s,same_logits=l,exact=e,count=n)
                        for (s,l,e),n in sorted(counts.items())], groups=groups)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", choices=["online","layout"])
    parser.add_argument("A", type=Path)
    parser.add_argument("B", type=Path)
    args = parser.parse_args()
    a, la = load_run(args.A,args.protocol)
    b, lb = load_run(args.B,args.protocol)
    test((la["arm"],lb["arm"])==("A","B"),"arm identity")
    print(json.dumps(summarize(a,b), allow_nan=False))
