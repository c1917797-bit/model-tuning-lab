"""Compare the two sealed stock runs with the actual 0.2.0 MMLU candidate.

Read-only on the original node. No prompts, responses or token IDs are emitted.
The fixed-output bound is descriptive and never replaces an original score.
"""
from collections import Counter
import json
from pathlib import Path
import sys

from cross213 import rows
from detail197 import AUDIT, first
from pair186 import audit
from q64_audit import check, check_list, closed, digest, read

PAIR = "3bb1b488c1a58faf9a05f752aad76108486b4b0e7577be94d7dee1d60d6d7ed3"
GROUPS = ("all_equal", "B_only_A", "B_only_repeat", "native_same_B_diff", "all_different")
PAIRS = (("AB", 0, 1), ("AA_repeat", 0, 2), ("B_repeat", 1, 2))


def compare(arms, width=32):
    """Arms are A, original B and independent A repeat, in that order."""
    frames, tables = zip(*arms, strict=True)
    check(len(tables) == 3 and frames[0] and width > 0, "missing arm")
    totals = Counter(dict.fromkeys(GROUPS, 0))
    stats = {k: Counter(rows=0, different=0, same_layout=0, same_layout_different=0)
             for k, _, _ in PAIRS}
    changes = []
    packets = []
    ordered = []
    for group in zip(*frames, strict=True):
        base = group[0]["first"]
        check(len({(f["first"], f["request"]) for f in group}) == 1, "packet binding")
        same = {k: (group[i]["prefill"], group[i]["gap"]) ==
                   (group[j]["prefill"], group[j]["gap"]) for k, i, j in PAIRS}
        packet_counts = Counter()
        for ordinal in range(base, base+width):
            ordered.append(ordinal)
            check(all(ordinal in table for table in tables), "missing response")
            seq = [t[ordinal] for t in tables]
            positions = {}
            for k, i, j in PAIRS:
                left, right = seq[i], seq[j]
                positions[k] = first(left[0], right[0])
                diff = positions[k] is not None
                check(diff or left[1] == right[1], "termination mismatch on identical IDs")
                stats[k].update(rows=1, different=int(diff), same_layout=int(same[k]),
                                same_layout_different=int(diff and same[k]))
            ab, aa, br = (positions[k] is None for k, _, _ in PAIRS)
            category = ("all_equal" if ab and aa else "B_only_A" if ab else
                        "B_only_repeat" if br else "native_same_B_diff" if aa else "all_different")
            totals[category] += 1
            if category != "all_equal":
                changes.append(dict(ordinal=ordinal, group=category, first_difference=positions))
                packet_counts[category] += 1
        packets.append(dict(start=base, same_prefill_and_gap=same, differences=packet_counts))
    check(all(list(t) == ordered for t in tables), "incomplete or reordered responses")
    lower = stats["AA_repeat"]["different"]
    observed = stats["AB"]["different"] + stats["B_repeat"]["different"]
    check(observed == lower + 2*totals["native_same_B_diff"] + totals["all_different"],
          "comparison partition")
    return dict(count=len(ordered), counts=totals, pairs=stats, packets=packets,
                fixed_output=dict(comparisons=2*len(ordered), minimum_mismatches=lower,
                                  observed_mismatches=observed), changes=changes)


def inspect(home):
    job = home/"tw180-release.PXYluumt"
    part = job/"32/part-071"
    path = home/"tw197-aa.Nn6JtvST/audit197.json"
    check(digest(path) == AUDIT, "native repeat pin")
    repeat = read(path)
    check(repeat["reference"] == PAIR and repeat["profile"] == 32 and repeat["count"] == 384,
          "repeat reference")
    frozen = audit(job, 32, 71, PAIR)
    cards = [read(part/(key+".score.json")) for key in "AB"]
    roots = [home/cards[0]["owner"]/"native", home/cards[1]["owner"]/"candidate",
             home/repeat["owner"]/"native"]
    owner = roots[2].parent
    listing = owner/"repeat.sha256"
    check(len({r.parent for r in roots}) == 3 and owner.parent == home and
          digest(listing) == repeat["manifest"] and
          digest(roots[2]/"ENTRY_PLAN.json") == repeat["entry"], "repeat owner")
    closed(owner)
    check_list(owner, listing, full=False)
    a, second = (read(roots[i]/"ENTRY_PLAN.json") for i in (0, 2))
    argv = a["argv"].copy()
    argv[argv.index("--port")+1] = str(second["port"])
    check(second["argv"] == argv and all(a[x] == second[x] for x in
          ("base_env_sha", "generation", "common_window", "catalog", "concurrency", "spec"))
          and all(not x["plugin_env"] and not x["plugin_hashes"] for x in (a, second)),
          "native configuration")
    arms = [rows(root) for root in roots]
    result = compare(arms)
    check(result["count"] == 384 and len(result["packets"]) == 12 and
          [p["start"] for p in result["packets"]] == [p["start"] for p in repeat["packets"]],
          "packet coverage")
    by_id = {p["ordinal"]: p for p in result["changes"]}
    for key, reference in (("AA_repeat", repeat["same_native_changes"]),
                           ("AB", frozen["different_ids"])):
        check([i for i, p in by_id.items() if p["first_difference"][key] is not None] == reference,
              "sealed differences")
    check(sum(len(ids) for ids, _ in arms[2][1].values()) == repeat["tokens"], "repeat outputs")
    return dict(result, profile=32, part=71, native_repeat_pin=AUDIT, pair_pin=PAIR,
                lost=[by_id[i] for i in frozen["frozen_lost"]], won=frozen["frozen_won"],
                frozen_correct=[card["correct"] for card in cards] + [repeat["correct"]],
                explicit_last_loss=frozen["diagnostic_ordinals"].get("explicit_loss", []),
                accepted=False, formal=False, lossless=False)


if __name__ == "__main__":
    print(json.dumps(inspect(Path(sys.argv[1])), sort_keys=True, allow_nan=False))
