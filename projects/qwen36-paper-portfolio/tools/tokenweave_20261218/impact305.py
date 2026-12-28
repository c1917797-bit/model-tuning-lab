"""Count where a shared cold head might apply, not whether an ADD was ready."""
from collections import Counter, OrderedDict
import json
from pathlib import Path
import sys
from impact301 import OLD, STAGES, FINAL, check, digest, manifest, read, eligible
from intake220 import batch_rows


def same_head(prompts):
    if len(prompts) < 2:
        return False
    a,b = prompts[:2]
    return (224 < len(a) < 896 and 224 < len(b) < 896 and
            a[:224] == b[:224] and a[224:] != b[224:])


def inspect(l, review):
    check(digest(review) == FINAL, "MMLU seal")
    profiles = {}
    for k, ref in read(review)["profiles"].items():
        old = l.parent/OLD
        check(ref["indices"] == list(STAGES), "order")
        counts, examples = Counter(), []
        for i, pin in zip(STAGES, ref["receipts"], strict=True):
            job = (l/"tw200-fill.Sf0MITCl" if i < 20 else
                   old/"tw180-release.PXYluumt" if i <= 95 else l/"tw195-resume.4gXHL2fW")
            part = job/k/f"part-{i:03d}"
            a, b = [read(part/(arm+".score.json")) for arm in "AB"]
            check(manifest(part, [a["owner"], b["owner"]]) == pin, "manifest")
            native = (old if i < 20 else job.parent)/a["owner"]/"native"
            plugin = job.parent/b["owner"]/"candidate"
            history = OrderedDict()
            x = batch_rows(native, i, a["scored"])
            y = batch_rows(plugin, i, b["scored"])
            for p, q in zip(x,y,strict=True):
                file = native/f"batch-{p[0]:05d}"/"REQUEST.json"
                check(digest(file) == p[1] == q[1], "packet")
                prompts = read(file)["prompt"]
                warm = eligible(history,prompts)
                counts["packets"] += 1
                if warm or not same_head(prompts):
                    continue
                counts["shared_cold"] += 1
                x0,y0 = p[2][0][0],q[2][0][0]
                counts["native_multi"] += int(x0>1)
                counts["plugin_multi"] += int(y0>1)
                if x0>1 or y0>1:
                    examples.append([i,p[0],x0,y0])
        check(counts["packets"]==439,"all inputs")
        profiles[k] = dict(counts=counts,cases=examples)
    return dict(profiles=profiles, reference=FINAL, version="0.2.0", formal=False,
                inferred=True, observed_activation=False, actual_arrival_known=False)


if __name__ == "__main__":
    print(json.dumps(inspect(*map(Path,sys.argv[1:])), sort_keys=True, allow_nan=False))
