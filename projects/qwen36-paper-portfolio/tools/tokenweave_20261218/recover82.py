"""Reproduce the S82 JSON list/tuple rejection and replay the frozen audit.

Read-only. No model or device access. An exit of 0 confirms the recheck,
including if the replay itself failed its numerical screen.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import fia82 as original
from replay31 import require

SOURCE = "474eafe68210a909762a3b6a0f27285e75efbd9e7aab59b4bb92cf1741ea7035"


def verify():
    original.verify()
    require(Path(original.__file__).resolve() == Path(__file__).resolve().with_name("fia82.py")
            and original.source() == SOURCE, "unexpected S82 source")


def unique(pairs):
    row = dict(pairs)
    require(len(row) == len(pairs), "duplicate JSON key")
    return row


def audit(raw, rank=None, exit_code=None):
    verify()
    data = json.loads(raw, object_pairs_hook=unique)
    require(data["source"] == SOURCE and
            (rank is None or type(rank) is int and rank == data["rank"]), "source or rank")
    try:
        original.audit(data)
    except ValueError as exc:
        if str(exc) != "trial":
            raise
    else:
        raise ValueError("missing original rejection")
    # Only the list encoding of each two-integer interval changes in memory.
    # Require the exact ranges before conversion, then call the original audit.
    restored = json.loads(raw, object_pairs_hook=unique)
    for block in restored["blocks"]:
        for item in block:
            ranges = item["heads"]
            require(type(ranges) is list and all(type(pair) is list and len(pair) == 2 and
                    all(type(i) is int for i in pair) for pair in ranges), "head encoding")
            require(ranges == [list(pair) for pair in original.layout(item["mode"])],
                    "head ranges")
            item["heads"] = [tuple(pair) for pair in ranges]
    packed = json.dumps(restored, sort_keys=True, allow_nan=False, separators=(",", ":"))
    require(packed == json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")),
            "payload changed")
    result = original.audit(restored)
    expected = 0 if result["exact"] else 2
    require(exit_code is None or type(exit_code) is int and exit_code == expected, "owner exit")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--rank", type=int, choices=range(4))
    parser.add_argument("--exit-code", type=int, choices=(0, 2))
    parser.add_argument("--sha256")
    args = parser.parse_args()
    path = args.audit
    require(path.is_file() and not path.is_symlink(), "invalid receipt")
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    require(args.sha256 is None or args.sha256 == digest, "receipt SHA mismatch")
    result = audit(raw, args.rank, args.exit_code)
    print("Reproduced original ValueError: trial. Restored heads tuples only. SHA256 " +
          digest, file=sys.stderr)
    print(json.dumps(result, sort_keys=True, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
