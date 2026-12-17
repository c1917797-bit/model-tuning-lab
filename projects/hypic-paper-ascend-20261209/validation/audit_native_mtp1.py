"""Read existing native-only C32 receipts with their pinned independent parser."""
from hashlib import sha256
import json
from pathlib import Path
import statistics
import sys


def require(ok, label):
    if not ok:
        raise ValueError(label)


def load(path):
    return json.loads(path.read_bytes())


def check(stage, inputs, tools):
    for path, digest in (
        (tools / "verify_c32.py", "50277062bb24a13f3699cbd009d1cadfa802988f5198055fed3a609b7ce14060"),
        (tools / "timed_c32_client.py", "6fe4e5ff4545d777381b44fe15799a981a3ca88a884ec4de5bf5ea32d14d3528"),
        (inputs, "d822f49d6d28fd33dc73e0217e925518044a928a898277006b63a4ea68b3ab99"),
    ):
        require(sha256(path.read_bytes()).hexdigest() == digest, path.name)
    sys.path.insert(0, str(tools.resolve()))
    import verify_c32 as reader

    root = stage / "native"
    receipt = load(root / "NATIVE_RAW_ARM_RESULT.json")
    cleanup = load(root / "CLEANUP.json")
    require(load(stage / "exit_code") == 0 and not cleanup["members_after"] and cleanup["server_exit_code"] == 0,
            "incomplete cleanup")
    require(receipt["complete"] and receipt["candidate_activated"] is False
            and receipt["formal_comparison"] is False, "native diagnostic only")
    argv = load(root / "ENTRY_PLAN.json")["argv"]
    spec = json.loads(argv[argv.index("--speculative-config") + 1])
    require(spec == {"method": "qwen3_5_mtp", "num_speculative_tokens": 1}, "MTP1")
    packet = load(inputs)
    client = root / "client"
    summary = load(client / "CLIENT_RESULT.json")
    geometry = load(client / "NATIVE_ITERATION_GEOMETRY.json")
    measured, ids = [], set()
    for part, label, name, size in (("warmup", "warmup", "warmups", 2), ("requests", "request", "measured", 32)):
        require(len(packet[part]) == len(summary[name]) == size, part)
        for i, prompt in enumerate(packet[part]):
            row = reader.exact_request(client, f"{label}-{i:02}", prompt, "qwen38-27b", summary[name][i])
            ids.add(row["response_id"])
            if name == "measured":
                measured.append(row)
    require(len(ids) == 34 and reader.peak_inflight(measured) == 32
            and geometry["pure_stock_MTP1_BS32_64_ticks"] > 0, "missing BS32")
    wall = (max(r["done_ns"] for r in measured) - min(r["submit_ns"] for r in measured)) / 1e9
    latencies = sorted((r["done_ns"] - r["submit_ns"]) / 1e9 for r in measured)
    result = dict(output_tokens_per_second=16384 / wall,
                  mean_ttft_ms=statistics.fmean(r["ttft_ns"] / 1e6 for r in measured),
                  mean_tpot_ms=statistics.fmean(float(r["tpot_ns"]) / 1e6 for r in measured))
    require(all(abs(result[k] - receipt["metrics"][k]) < 1e-8 for k in result), "metrics")
    print(json.dumps(dict(**result, wall_s=wall, mean_e2e_s=statistics.fmean(latencies),
                          p95_e2e_s=latencies[30], streams=len(ids), formal_comparison=False)))


if __name__ == "__main__":
    check(*(Path(arg) for arg in sys.argv[1:]))
