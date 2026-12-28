"""Offline short-prefix scope. Reads inputs, never configures the live engine."""
from collections import Counter, OrderedDict
import json
from pathlib import Path
import sys
from capacity223 import OLD, STAGES, FINAL, check, digest, manifest, read, bound
from intake220 import batch_rows, stats


def eligible(cache, prompts):
    active = False
    for i, ids in enumerate(prompts):
        if not 224 < len(ids) < 896:
            continue
        key = tuple(ids[:224])
        suffix = tuple(ids[224:])
        if not i:
            active = key in cache and cache[key] is None
        if key not in cache:
            cache[key] = suffix
        elif cache[key] != suffix:
            cache[key] = None
        cache.move_to_end(key)
        if len(cache) > 256:
            cache.popitem(last=False)
    return active


def inspect(l, review):
    check(digest(review) == FINAL, "MMLU seal")
    profiles = {}
    for k, ref in read(review)["profiles"].items():
        old = l.parent/OLD
        check(ref["indices"] == list(STAGES), "order")
        groups, losses, different, shard116 = {}, [], [], []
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
                included = eligible(history,prompts)
                key = "outside"
                if included:
                    z = [bound(list(map(len,prompts)), z[2], z[3]) for z in (p,q)]
                    key = ("-".join("full" if t["observed"] == t["capacity"] else "short"
                                    for t in z) if all(z) else "unresolved")
                    if i == 116:
                        shard116.append(p[0])
                    if rec["changed"]:
                        different.append([i,p[0],key,rec["changed"]])
                groups.setdefault(key, Counter()).update(rec)
                if lost:
                    losses.append(dict(index=i, first=p[0], ids=lost, category=key, change=label))
        total = sum(groups.values(), Counter())
        check(total["packets"] == 439 and total["rows"] == 14042 and
              total["changed"] == 14042-ref["exact"] and total["lost"] == len(ref["frozen"]["lost"]),
              "coverage")
        profiles[k] = dict(groups=groups, total=total, losses=losses,
                           eligible_116=shard116, different=different)
    return dict(profiles=profiles, reference=FINAL, version="0.2.0", formal=False,
                inferred=True, observed_activation=False, actual_arrival_known=False)


if __name__ == "__main__":
    print(json.dumps(inspect(*map(Path,sys.argv[1:])), sort_keys=True, allow_nan=False))
