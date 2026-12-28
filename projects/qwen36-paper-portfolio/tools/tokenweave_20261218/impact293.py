"""Input-only applicability of the short-prefix hint on frozen S227 A/B.
A token block may be evicted or salted. This is potential coverage only.
"""
from collections import Counter, OrderedDict
from hashlib import sha256
import json
from pathlib import Path
import sys

from capacity223 import OLD, STAGES, FINAL, check, digest, manifest, read
from intake220 import batch_rows, stats


def seen(history, prompts):
    hot = False
    for j, p in enumerate(prompts):
        if not 896 < len(p) <= 1792:
            continue
        key = sha256(json.dumps(p[:896], separators=(",", ":")).encode()).digest()
        if j == 0:
            hot = key in history
        history[key] = None
        history.move_to_end(key)
        if len(history) > 256:
            history.popitem(last=False)
    return hot


def packed(prompts, steps, gap):
    # Only resolve unique cached lengths and the exact, complete FIFO second step.
    rows = [len(p) for p in prompts]
    saved = [(v-1)//896*896 for v in rows]
    if gap != sum(saved) or len(steps) < 2:
        return None
    sizes = [x-y for x, y in zip(rows, saved, strict=True)]
    count, work, active, drafts = steps[1]
    if (tuple(steps[0]) != (1,sizes[0],0,0) or not 1 <= count < len(sizes) or
            (active, drafts) != (1, 2) or work != sum(sizes[1:1+count])):
        return None
    check(work+drafts <= 8064, "budget")
    return "full" if 1+count == len(sizes) or work+drafts+sizes[1+count] > 8064 else "short"


def inspect(l, review):
    check(digest(review) == FINAL, "MMLU seal")
    profiles = {}
    for k, ref in read(review)["profiles"].items():
        old = l.parent/OLD
        check(ref["indices"] == list(STAGES), "order")
        groups, losses = {}, []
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
            for p, q in zip(x, y, strict=True):
                label, rec, lost = stats(p, q)
                file = native/f"batch-{p[0]:05d}"/"REQUEST.json"
                check(digest(file) == p[1], "packet")
                prompts = read(file)["prompt"]
                check(len(prompts) == rec["rows"], "width")
                hot = seen(history, prompts)
                key = "outside"
                if hot:
                    u, v = [packed(prompts, item[2], item[3]) for item in (p, q)]
                    key = f"{u}-{v}" if u and v else "unresolved"
                groups.setdefault(key, Counter()).update(rec)
                if lost:
                    losses.append(dict(index=i, first=p[0], ids=lost, category=key, change=label))
        total = sum(groups.values(), Counter())
        check(total["packets"] == 439 and total["rows"] == 14042 and
              total["changed"] == 14042-ref["exact"] and total["lost"] == len(ref["frozen"]["lost"]),
              "coverage")
        profiles[k] = dict(groups=groups, total=total, losses=losses)
    return dict(profiles=profiles, reference=FINAL, version="0.2.0", formal=False,
                inferred=True, observed_activation=False, actual_arrival_known=False)


if __name__ == "__main__":
    print(json.dumps(inspect(*map(Path,sys.argv[1:])), sort_keys=True, allow_nan=False))
