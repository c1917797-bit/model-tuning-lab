"""Additional partitions for the new S64 early steps, without selecting a reference.

Keep S67's pre-registered comparison intact and require its exact reproduction.
Then report all earlier steps and separate native-native first differences
from the occurrence of later differences in both native observations.
"""
from pathlib import Path
import json
import sys
import re

import cross67 as x

BASE = "c3d176c28e93645e7adc6dcb537c81dc5cfe5d9606f2b1c2654a3c7380c7fa25"
CODE = "1767d4828833ce73285ec4bcd208cfefe89c07010cb40fbf7688fc027685363c"


def layers_at_step(t, arms, layers, n):
    x.need(len(arms)==4 and n>=822)
    # A channel that differs in any pair must differ against the first arm
    # at least once. Retain the full equality partition including that arm.
    all_changes = set()
    for arm in arms[1:]:
        delta = t.differences(arms[0],arm,layers,822)[0]
        all_changes.update((i+1,hit["layer"],hit["field"])
                           for i,changes in delta.items() for hit in changes)
    prior = {}
    groups = {}
    for code in sorted(all_changes):
        step, layer, kind = code
        by_rank = zip(*(x.channel(a,code,layers) for a in arms))
        labels = [x.partition(z) for z in by_rank]
        if step<822:
            prior[x.code_name(code)] = labels
        else:
            groups.setdefault(" ".join(labels),{}).setdefault(kind,[]).append(layer)
    detail = {}
    for tags,a,b in (("native",arms[0],arms[2]),("S64",arms[2],arms[3])):
        changes = t.differences(a,b,layers,822)[0].get(821,[])
        detail[tags] = {k:next((h for h in changes if h["field"]==k),None)
                        for k in ("ssm","conv","k","v")}
    return dict(pre_822=prior, by_rank_partition_822=groups, first_changed_822=detail,
                scope="No graph internal or read coverage. Layers are zero-based.")


def run(d):
    root = Path(x.__file__).resolve().parent
    x.need(x.pin(root/"cross67.py")==CODE and x.pin(root/"report.json")==BASE)
    old = x.joint
    extra = {}
    def capture(t, arms, layers, pairs):
        joint = old(t,arms,layers,pairs)
        extra.update(layers_at_step(t,arms,layers,joint["prefix"]))
        return joint
    x.joint = capture
    try:
        witness = x.review(d)
    finally:
        x.joint = old
    x.need(json.dumps(witness,sort_keys=True,separators=(",",":"),allow_nan=False).encode()+b"\n"==x.raw(root/"report.json") and bool(extra))
    return dict(**x.FLAGS, order=x.KEYS, complete=True, **extra)


if __name__=="__main__":
    try:
        x.need(len(sys.argv)==2)
        with x.redirect_stdout(x.StringIO()):
            data = run(Path(sys.argv[1]).resolve(strict=True))
        result = json.dumps(data,sort_keys=True,separators=(",",":"),allow_nan=False)
        x.need(not re.search("[0-9a-f]{64}", result, re.I))
        print(result)
    except Exception as exc:
        frames = []
        tb = exc.__traceback__
        while tb:
            frames.append([Path(tb.tb_frame.f_code.co_filename).name, tb.tb_lineno])
            tb = tb.tb_next
        print(json.dumps(dict(**x.FLAGS,complete=False,error=type(exc).__name__,frames=frames)))
        sys.exit(1)
