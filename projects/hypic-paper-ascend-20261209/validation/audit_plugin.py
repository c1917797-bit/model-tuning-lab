"""Audit one completed TP4 plugin_smoke directory without importing the plugin.

Exit codes: 0 means matching sampled tokens, 2 means the path fired but
tokens differed. Missing or inconsistent receipts raise an error (exit 1).
No throughput or general accuracy decision can be made from these fixtures.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys


def require(condition, name):
    if not condition:
        raise ValueError(name)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def audit(root):
    root = Path(root)
    require((root/"exit_code").read_text().strip() == "0", "incomplete owner")
    cleanup = read(root/"cleanup.json")
    require(cleanup["pid"] == read(root/"pid.json")["pid"] and cleanup["server_exit"] == 0,
            "server cleanup")
    launch = read(root/"launch.json")
    cmd = launch["command"]
    public = launch["public"]
    if isinstance(public, str):
        public = [public]
    short = read(root/"short.json")
    long = (root/"long.json").exists()
    mtp = "--speculative-config" in cmd
    if mtp:
        spec = json.loads(cmd[cmd.index("--speculative-config")+1])
        require(spec["method"] == "qwen3_5_mtp" and spec["num_speculative_tokens"] == 1, "MTP1")
    expected = [(80, 512, 640), (112, 512, 688)]
    if long:
        expected.append((3264, 16384 if len(public) == 2 else 512, 32768))
    checks = {}
    files = set()
    request_ids = {}

    def tokens(label, count, n):
        file = root/(label+".json")
        files.add(file)
        r = read(file)
        request_ids[label] = hashlib.sha256((r["id"]+"-0").encode()).hexdigest()
        c = r["choices"][0]
        require(len(r["choices"]) == 1 and c["finish_reason"] == "length"
                and r["usage"]["prompt_tokens"] == count and r["usage"]["completion_tokens"] == n
                and len(c["token_ids"]) == n and all(type(x) is int and x >= 0 for x in c["token_ids"]),
                "bad HTTP stream " + label)
        return c["token_ids"]

    def compare(base, candidate, count, n):
        left = tokens(base, count, n)
        right = tokens(candidate, count, n)
        diffs = [i+1 for i,(a,b) in enumerate(zip(left,right)) if a!=b]
        checks[candidate] = dict(prompt=count, output=n, first_diff=diffs[0] if diffs else None,
                                 differing_positions=len(diffs))
        return not diffs

    require(compare("off", "auto", 640, 8) == short["full_token_match"], "short mismatch")
    tokens("warm", 512, 1)
    if len(public) == 2:
        tokens("warm-full", 16384, 1)
    if (root/"shift-off.json").exists():
        require(compare("shift-off", "shift", 688, 8) == short["shifted_match"], "shift mismatch")
        require(compare("negative-off", "negative", 640, 8), "false positive")
    else:
        tokens("shift", 688, 8)
        tokens("negative", 640, 8)
    if long:
        if len(public) == 2:
            require(cmd[cmd.index("--max-num-batched-tokens")+1] == "21504"
                    and cmd[cmd.index("--gpu-memory-utilization")+1] == "0.82", "document envelope")
            compare("long-off", "long-repeat", 32768, 512)
        elif mtp:
            require(cmd[cmd.index("--max-num-batched-tokens")+1] == "8064"
                    and cmd[cmd.index("--gpu-memory-utilization")+1] == "0.94", "native envelope")
        require(compare("long-off", "long-hot", 32768, 512) == read(root/"long.json")["full_token_match"],
                "long mismatch")

    workers = root/"workers"
    sources, pids, routes = set(), set(), set()
    for rank in range(4):
        path = workers/f"worker-{rank}.json"
        files.add(path)
        w = read(path)
        pid = w["serving_pid"]
        sources.add(w["source_sha256"])
        pids.add(pid)
        require(w["rank"]==rank and w["physical_npu"]==rank+2 and w["mtp"]==mtp
                and w["adapter"] == ("0.30.0" if mtp else "0.23.0")
                and len(w["gdn_layers"])==48 and len(w["fa_layers"])==16
                and sorted(w["gdn_layers"]+w["fa_layers"])==list(range(64)), "worker identity")

        def records(name):
            path = workers/f"{name}-{rank}.jsonl"
            files.add(path)
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            for r in rows:
                require(all(r[k] == w[k] for k in ("physical_npu","rank","serving_pid","source_sha256")),
                        "detached record")
            return rows

        warm, hits, layers = map(records, ("warm","hit","rank"))
        require([r["segment_sha256"] for r in warm] == public
                and all(r["admitted"] and r["cache_bytes"] <= r["cache_max_bytes"] for r in warm),
                "publication")
        require(len(hits)==len(expected) and len(layers)==64*len(hits), "unexpected hit or missing handoff")
        ids = tuple(hit["request_id"] for hit in hits)
        routes.add(ids)
        labels = ["auto", "shift"] + (["long-hot"] if long else [])
        require(ids == tuple(request_ids[name] for name in labels), "HTTP to worker identity")
        require([r["request_id"] for r in warm] == ["warm","warm-full"][:len(public)], "warm identity")
        for hit, (start, width, end) in zip(hits, expected):
            digest = public[int(width==16384)]
            require(hit["skipped_rows"] == width-8 and hit["segment_start"] == start
                    and hit["segment_length"] == width and hit["segment_sha256"] == digest
                    and hit["readback_enabled"] and hit["input_batch_native_decodes"]==0, "reuse geometry")
            req = [r for r in layers if r["request_id"] == hit["request_id"]]
            require(sorted(r["layer"] for r in req) == list(range(64)), "layer set")
            for r in req:
                require(r["body_tokens"] == width-8 and r["segment_sha256"] == digest
                        and r["global_body_start"] == start+8 and r["hit"] and r["written"]
                        and r["decode_handoff"] and r["native_decode_position"] == end
                        and r["logical_positions"] == list(range(start+8,start+width)), "layer geometry")
                h = r["cache_write_sha256"]
                require(re.fullmatch("[0-9a-f]{64}",h) and h==r["cache_write_readback_sha256"], "write")
                pos = r["hypic_prefill_end"]
                require(pos == hit["stage_end"], "prefill")
                for step in r["native_prefill_handoffs"]:
                    require(step["logical_start"]==pos and step["rows"]>0 and step["before_sha256"]==h,
                            "broken state chain")
                    h = step["after_sha256"]
                    pos += step["rows"]
                require(pos == end and h==r["decode_handoff_sha256"]==r["decode_readback_sha256"], "decode")
                if r["layer"] in w["fa_layers"]:
                    require(r["kind"]=="fa" and r["physical_slots"]==r["decode_physical_slots"]
                            and len(set(r["physical_slots"]))==width-8, "FA pages")
                else:
                    require(r["kind"]=="gdn" and min(r["state_slot"], r["decode_state_slot"])>=0, "GDN slots")
    require(len(pids)==4 and len(sources)==1 and len(routes)==1, "TP consensus")
    require(sources == {"8ea3c0cc1f3f764ba7ce4a83ff8b1eb62b637566b421e37644f4c7d18c0631bf"}, "unexpected plugin build")
    files.update(root/x for x in ("launch.json","cleanup.json","exit_code","short.json","pid.json"))
    if long:
        files.add(root/"long.json")
    fingerprint = hashlib.sha256()
    for path in sorted(files):
        fingerprint.update(path.relative_to(root).as_posix().encode()+b"\x00"+bytes.fromhex(sha(path)))
    return dict(run=root.name, source_sha256=sources.pop(), evidence_sha256=fingerprint.hexdigest(),
                files=len(files), native_mtp1=mtp, verified_layer_handoffs=256*len(expected),
                skipped_per_request=[width-8 for _,width,_ in expected], comparisons=checks,
                full_match=all(not r["differing_positions"] for r in checks.values()),
                diagnostic_only=True, formal_accepted=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    result = audit(parser.parse_args().folder)
    print(json.dumps(result, indent=2))
    sys.exit(0 if result["full_match"] else 2)
