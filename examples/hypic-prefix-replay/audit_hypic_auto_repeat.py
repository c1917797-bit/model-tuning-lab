"""Cross-run long-sequence agreement from verified, fixed-output SSE ledgers."""
from collections import Counter
import json
from pathlib import Path
from statistics import median
import sys
from audit_fixed_prefix_waves import audit


def summarize(a,b,manifest):
    r=audit(a,b,manifest)
    def ids(item):
        return {x["index"] for x in item["measured"]["differences"]}
    cross=[ids(x) for x in r["pairs"]]
    all_cross=set.intersection(*cross)
    within={k:set.union(*(ids(x) for x in v)) for k,v in r["within_arm"].items()}
    stable=all_cross-within["A"]-within["B"]
    diff=[row["first_token_difference"]["position"] for x in r["pairs"]
          for row in x["measured"]["differences"] if "first_token_difference" in row]
    return dict(paired_equal=[40-len(c) for c in cross],
                within_pairs={k:[40-len(ids(x)) for x in v] for k,v in r["within_arm"].items()},
                changed_across_all_three=len(all_cross),stable_distinct_indices=sorted(stable),
                first_difference_min=min(diff,default=None),first_difference_median=median(diff) if diff else None,
                first_difference_top=Counter(diff).most_common(8),all_equal=len(diff)==0)


if __name__=="__main__":
    print(json.dumps(summarize(*map(Path,sys.argv[1:]))))
