"""Data-plane gate for a single-plugin GDN diagnostic, using only host evidence."""
from hashlib import sha256
import json
from pathlib import Path
import sys


def require(value):
    if not value:
        raise ValueError("unverified GDN candidate")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def audit(folder, audited):
    summary = json.loads(audited.read_bytes())
    plan = json.loads((folder/"ENTRY_PLAN.json").read_bytes())
    expected = {"gdn_candidate.py":"938faf05f09af84f7b12fa2ffc98b28e8b55f548758bc2961b0bb6aa0cbed4ff",
                "gdn_prefill_probe.py":"d3b521ed8df2bb70a947c8d8504e7b29715006823563434037972e34e485336f"}
    require(plan["arm"] == "B" and plan["plugin_hashes"] == expected
            and all(digest(folder/"site"/k) == v for k,v in expected.items())
            and summary["plugins"] == ["gdn_candidate"] and summary["formal_comparison"] is False
            and plan["plugin_env"]["GDN_PREFILL_CANDIDATE"] == "1"
            and Path(plan["plugin_env"]["GDN_PREFILL_CANDIDATE_OUT"]) == folder/"gdn_candidate"
            and "GDN_PREFILL_CANDIDATE_SPLIT_TRACE" not in plan["plugin_env"])
    geometry, pids = [], set()
    for rank in range(4):
        r = json.loads((folder/"gdn_candidate"/f"gdn-candidate-{rank}.json").read_bytes())
        require(r["event"] == "first_returned_step" and r["rank"] == rank
                and r["plugin"] == expected["gdn_candidate.py"]
                and r["layout"] == expected["gdn_prefill_probe.py"]
                and r["head_first"] is True and not r["split"]
                and r["output_dtype"] == "torch.bfloat16" and r["state_dtype"] == "torch.float32"
                and r["q"] == [1, r["scheduled"], 4, 128] and r["v"] == [1, r["scheduled"], 12, 128])
        pids.add(r["pid"])
        geometry.append([r[k] for k in ("requests", "scheduled", "q", "v", "state", "native")])
    require(len(pids) == 4 and all(g == geometry[0] for g in geometry))
    ordered = not plan["simultaneous"]
    require(ordered == ("order" in summary))
    if ordered:
        check = summary["order"]
        require(check["diagnostic_match"] is True and check["full_token_match"] is True
                and check["geometry_equal"] and check["same_sse_widths"]
                and summary["measured_exact"] == 32 and summary["exact_streams"] == 34)
    return dict(first_returned_ranks=4, first_frame_rows=geometry[0][1], ordered=ordered,
                measured_exact=summary["measured_exact"], source_sha256=digest(audited),
                total_hit_count_verified=False, formal_performance=False)


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1]), Path(sys.argv[2])), sort_keys=True))
