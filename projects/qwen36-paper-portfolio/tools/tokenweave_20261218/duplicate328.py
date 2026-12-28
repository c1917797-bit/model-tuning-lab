"""Can one fixed output per prompt match the frozen native MMLU responses?

Each deployment is independent. A bound on equality to historical outputs is
not a bound on correctness loss. No prompt, response or digest is exported.
"""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import catalog187
from join313 import FINAL, OLD, STAGES, native
from proof310 import answers, read, need
from q64_audit import check_list
from roll187 import interval, match_packets, packet_hash


def observation(request, prompt, answer, row):
    ids, text, finish, stop = answer
    need(len(ids) == row["length"] and packet_hash(ids) == row["ids"]
         and sha256(text.encode()).hexdigest() == row["text"]
         and finish == row["finish"], "unbound response")
    correct, missing = row["correct"], row["missing"]
    need(type(correct) is bool and type(missing) is bool and not (correct and missing),
         "invalid grade")
    # Keep every generation parameter. Other prompts and slot are batch context.
    key = packet_hash(dict(request, prompt=prompt))
    return key, (row["ordinal"], row["ids"], packet_hash(answer), correct, missing)


def summarize(rows):
    groups = defaultdict(list)
    seen = set()
    for key, row in rows:
        need(row[0] not in seen, "duplicate ordinal")
        seen.add(row[0])
        groups[key].append(row)
    repeated = [v for v in groups.values() if len(v) > 1]

    def conflicts(key):
        ordinals = []
        mismatches = 0
        for records in repeated:
            counts = Counter(map(key, records))
            if len(counts) > 1:
                ordinals.append(sorted(x[0] for x in records))
                mismatches += len(records) - max(counts.values())
        return dict(groups=len(ordinals), ordinals=sorted(ordinals),
                    min_mismatches_if_fixed=mismatches)

    return dict(rows=len(seen), unique_inputs=len(groups), repeated_groups=len(repeated),
                repeated_rows=sum(map(len, repeated)),
                ids=conflicts(lambda x: x[1]), response=conflicts(lambda x: x[2]),
                frozen_correct=conflicts(lambda x: x[3]),
                frozen_correct_wrong_missing=conflicts(lambda x: x[3:]))


def observations(l, ref, profile, packets):
    for i in STAGES:
        root, score = native(l, ref, profile, i)
        job = (l / "tw200-fill.Sf0MITCl" if i < 20 else
               l.parent / OLD / "tw180-release.PXYluumt" if i <= 95 else
               l / "tw195-resume.4gXHL2fW")
        part = job / profile / f"part-{i:03d}"
        check_list(root.parent, part / (root.parent.name + ".evidence"), full=True)
        start, end = interval(i)
        paths = sorted(root.glob("batch-*"))
        requests = [read(p / "REQUEST.json") for p in paths]
        match_packets(requests, packets[start//32:(end+31)//32], end-start)
        need(len(score) == end-start, "score coverage")
        n = 0
        for p, req in zip(paths, requests, strict=True):
            need(p.name == f"batch-{1483+start+n:05d}", "packet order")
            for prompt, answer in zip(req["prompt"], answers(p, req), strict=True):
                need(score[n]["ordinal"] == 1483+start+n, "row order")
                yield observation(req, prompt, answer, score[n])
                n += 1
        need(n == end-start, "response coverage")


def audit(l, review):
    refs = read(review, FINAL)["profiles"]
    packets = read(l / "tw195-resume.4gXHL2fW/map.json")
    need(len(packets) == 439 and catalog187.packet_digest(packets) == catalog187.EXPECTED,
         "input catalog")
    result = {k: summarize(observations(l, refs[k], k, packets)) for k in ("32", "64")}
    need(all(x["rows"] == 14042 for x in result.values()), "native coverage")
    return dict(profiles=result, formal=False, lossless=False)


if __name__ == "__main__":
    print(json.dumps(audit(*map(Path, sys.argv[1:])), sort_keys=True))
