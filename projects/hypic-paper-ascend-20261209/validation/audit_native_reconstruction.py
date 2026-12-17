"""Reconstruct the live candidate's order natively. Never qualifies as a pair."""
import json
from pathlib import Path
import sys

import audit_decode_replay as diag
import audit_hypic_34 as gate


def audit(native, candidate, inputs, tools):
    prompts = gate.freeze(inputs)
    reader = gate.load_reader(tools)
    a, left, ac, sa, pa, _ = diag.inspect(native, prompts, reader, True)
    b, right, bc, sb, pb, _ = diag.inspect(candidate, prompts, reader, False)
    gate.require(ac == bc and pa["reconstructed_native"] and not pa["candidate_installed"]
                 and pb["simultaneous"] and pb["requested_order"] is None, "control identity")
    gate.require(pb["plugin_sha256"] == "a75dd748bdc4e8d07ad2dff0e00d02a60f0d33206174280b5bbb8ce325042134",
                 "unrecognized replay")
    gate.require((a/"RUNTIME_IDENTITY.json").read_bytes() == (b/"RUNTIME_IDENTITY.json").read_bytes(),
                 "different runtime")
    gate.require(all(p["primed_rows"] == 0 for p in (pa, pb)) and
                 all(not (d/"projection-prime.json").exists() for d in (a, b)), "unexpected prime")
    workers = diag.receipts(b, sb["pure_bs32_ticks"], True)
    pair = diag.verify_trace(a, b, pa, pb)
    gate.require(pair["replay"]["order"] == pa["requested_order"], "wrong reconstructed permutation")
    return dict(observed=candidate.name, control=native.name, formal_qualified=False,
                comparison=gate.compare(left, right), workers=workers, pair=pair,
                sse_sha256=[s["sse_index_sha256"] for s in (sa, sb)])


if __name__ == "__main__":
    result = audit(*map(Path, sys.argv[1:]))
    print(json.dumps(result, indent=2))
    if not result["comparison"]["full_token_match"]:
        sys.exit(2)
    sys.exit(0 if all(result["pair"][k] for k in ("same_order", "same_layout", "same_targets")) else 3)
