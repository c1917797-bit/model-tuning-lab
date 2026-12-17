"""Confirm measurement parity from final plans, service receipts and the live samples available."""
import json
from pathlib import Path
import sys

import audit_hypic_34 as gate
import audit_replay_pairs as pairs


def compare(campaign):
    manifest = gate.read(campaign/"manifest.json")
    pairs.qualify(manifest)
    design = (campaign/"design.json").read_bytes()
    gate.require({k:v for k,v in manifest.items() if k != "arms"} == json.loads(design), "design changed")
    for path, key in [(campaign/"run_arm.py", "launcher_sha256"),
                      (campaign/"site"/"gdn_layer_replay.py", "plugin_sha256")]:
        gate.require(gate.sha(path.read_bytes()) == manifest[key], "implementation changed")
    ref = []
    observed = {}
    evidence = {}
    for label in pairs.ORDER:
        d = gate.locate(Path(manifest["arms"][label]))
        plan = gate.read(d/"ENTRY_PLAN.json")
        gate.require(plan["design_sha256"] == gate.sha(design), "wrong design")
        stack = gate.read(d/"RUNTIME_IDENTITY.json")
        plugins = gate.read(d/"PLUGINS.json")
        expected = "ascend,ascend_kv_connector,ascend_model_loader,ascend_service_profiling,ascend_model"
        addon = label.startswith("B")
        gate.require(plugins["plugins"] == expected + (",gdn_layer_replay" if addon else "")
                     and plugins["arm"] == label and not plugins["sampler_trace"] and not plugins["profiler"],
                     label+" plugin drift")
        gate.require(stack["stack"]["vllm_ascend"] == "0.30.0" and not stack["profiler"], "wrong stack")
        request_hashes = [gate.read(d/"client"/key/"receipt.json")["request_sha256"] for key in gate.KEYS]
        normalized = gate.command(plan["argv"])
        group = [normalized, stack, request_hashes]
        if ref:
            gate.require(ref == group, "different server, stack, or request bytes")
        else:
            ref = group
        pid = gate.read(d/"PROCESS.json")["pid"]
        evidence[label] = dict(pid=pid, port=plan["argv"][plan["argv"].index("--port")+1],
                               plugins=plugins["plugins"], path=str(d), live_sample=False)
        sample = campaign/("observed-"+label+".json")
        if sample.is_file():
            obs = gate.read(sample)
            gate.require(obs["arm"] == label and obs["pid"] == pid and obs["plugins"] == plugins["plugins"],
                         "live process receipt mismatch")
            observed[label] = obs
            evidence[label]["live_sample"] = True
    stats = {r["normalized_env_sha256"] for r in observed.values()}
    gate.require(len(stats)==1 and len({label[0] for label in observed})==2, "launch environment mismatch")
    return dict(same_normalized_argv=True, argv=ref[0], runtime=ref[1], request_index_sha256=gate.digest(ref[2]),
                same_request_count=len(ref[2]), stages=evidence, normalized_env_sha256=stats.pop(),
                sampled_labels=sorted(observed), sampled_keys=next(iter(observed.values()))["base_keys"])


if __name__ == "__main__":
    print(json.dumps(compare(Path(sys.argv[1])), indent=2))
