"""S137 task outputs. Compute first unequal positions locally, no decoded text."""
from pathlib import Path
import json
import sys
import risk138
from mixed137 import need


def first(x, y):
    pos = next((i for i, (a, b) in enumerate(zip(x, y), 1) if a != b), None)
    if pos is None and len(x) != len(y):
        return min(len(x), len(y)) + 1
    return pos


def check(d):
    z = d/"tw137-graded.GZF9QuS7"
    risk138.pinned(z/"score137.py", "16b944acce0d3bf8a96c4984eb9057fa367ac0d9918abf21e65618a56a639ff6")
    sys.path.insert(0, str(z))
    import score137 as reader
    t = reader.q.setup(d)
    sides = {}
    grades = {}
    with reader.q.wave(t):
        for arm in ("A", "B"):
            owner, _, _, rows = reader.checked(d, t, arm)
            grades[arm] = json.loads((z/"grades"/(arm+".json")).read_bytes())
            need(owner.name == grades[arm]["owner"] and grades[arm]["wave"] == t.wave, "identity")
            sides[arm] = [t.wire.planner.S.completion(row["record"], i["task"],
                          {"id": i["id"], "prompt_token_ids": body["prompt"]}, body["model"])[0]
                          for (i, body), row in zip(t.batch[0], rows, strict=True)]
    docs = []
    for j, (i, body) in enumerate(t.batch[0]):
        if not i["score_frozen_smoke"]:
            continue
        x, y = sides["A"][j], sides["B"][j]
        for arm in ("A", "B"):
            row = grades[arm]["scored"][j]
            need(row["ordinal"] == i["ordinal"] and row["task"] == i["task"]
                 and row["length"] == len(sides[arm][j]), "case association")
        docs.append(dict(task=i["task"], ordinal=i["ordinal"], lengths=[len(x), len(y)], first=first(x, y)))
    need(len(docs) == 6 and len({r["ordinal"] for r in docs}) == 6, "six scored")
    return dict(cases=docs, formal=False, first_is_one_based=True, causal_attribution=False)


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1]).resolve(strict=True)), sort_keys=True))
