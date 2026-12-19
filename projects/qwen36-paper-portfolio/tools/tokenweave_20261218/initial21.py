"""Contrast Q64 first-token choices across free runs with an ordered witness.

All output labels are equivalence classes for one request only. No raw tokens
or request contents are emitted. Never use ordered runs as acceptance data.
"""
import argparse
import json
from pathlib import Path

import period21
from q64_audit import check, digest, read

PERIOD = "6a76f8f671d3395d62a76356c8a6492555075f1dd1547a134d374c06e0209cb2"
WAVE = "6d5ca30963cb155f46881f3ac052f3a9a7add23e1342d8dc7f822807dfddfae2"


def classes(arms):
    check(len(arms) == 8 and all(len(v) == 34 for v in arms.values()), "arm count")
    result = {}
    for i, key in enumerate(period21.fc.KEYS):
        check(len({(v[i]["request"], v[i]["cached"]) for v in arms.values()}) == 1,
              "request or APC mismatch")
        if i < 2:
            continue
        row = {}
        for role, stream in arms.items():
            first = stream[i]["ids"][0]
            row.setdefault(first, []).append(role)
        if len(row) > 1:
            result[key] = sorted(sorted(v) for v in row.values())
    return result


def replay(folder):
    prior = folder/"tw21-period.json"
    wave = folder/"tw19-aw64-audit.json"
    check(digest(prior) == PERIOD and digest(wave) == WAVE, "archived report drift")
    p, w = read(prior)["q64"], read(wave)
    arms = p["paths"].copy()
    pins = p["sse_set_sha256"].copy()
    for role in ("Aobs","Bobs"):
        arms[role] = w[role]["owner"]+"/"+role
        pins[role] = w[role]["sse_set_sha256"]
    data = {k:period21.load(folder.parent.parent/v,65536) for k,v in arms.items()}
    for k,v in data.items():
        check(period21.fc.sha("".join(r["sse"] for r in v).encode()) == pins[k], "SSE drift")
    check(all(a["ids"] == b["ids"] for a,b in zip(data["Aobs"],data["Bobs"])),
          "ordered comparison changed")
    return dict(first_output_groups=classes(data),ordered_only=["Aobs","Bobs"],
                period_sha256=PERIOD,ordered_sha256=WAVE,acceptance=False,causal=False)


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("folder", type=Path)
    print(json.dumps(replay(arg.parse_args().folder.resolve(strict=True)),sort_keys=True))
