"""Audit one v2p2 qualification and its matched three pairs, without an NPU."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "worker"))
from benchmark_http import Completion, metrics
from validate_tp4_hypic import verify_activation, verify_hit_routes, verify_native_graph_replays
from vllm_hypic_plugin import source_hash


def check(ok, label):
    if not ok:
        raise ValueError(label)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def audit(qual, trial, model):
    expected = "dae86ca2485975d029d5adf62c30f03a638386ec00b9abc78a0352b2f2521ae8"
    fixture = "82b82a0bf20f1838735983bd5f43216daeb203f72f5288e6c9c0dba481182932"
    check(source_hash() == expected, "source")
    check(digest(model / "config.json") == "69db4eb7196bc8190813231b3018ca05d8c2e3abc7b1af19d55c157af44a9d9c", "model")
    check(digest(model / "tokenizer.json") == "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42", "tokenizer")
    launch = read(qual / "activation_launch.json")
    launchers = {digest(ROOT / role / "run_vllm_hypic_activation.py"): role for role in ("worker", "async")}
    role = launchers[launch["launcher_sha256"]]
    for root in (qual, trial):
        check((root / "exit_code").read_text().strip() == "0", "incomplete run")
        cfg = read(root / "activation_launch.json")
        check(cfg["source_sha256"] == expected and cfg["launcher_sha256"] == launch["launcher_sha256"], "launcher drift")
        check(("--no-async-scheduling" in cfg["argv"]) == (role == "worker"), "scheduling")
        check(verify_native_graph_replays(root / "workers", expected, require_native=True)["verified"], "graph")
    proof = verify_activation(read(qual / "screen-activation.json"), qual / "screen-receipts.jsonl", model / "config.json")
    check(proof["verified"] and proof["source_sha256"] == expected and proof["rows"] == 10240, "readback")
    q = read(qual / "screen-comparison.json")
    check(q["screen_manifest_sha256"] == fixture, "qualification input")
    summary = read(trial / "screen-repeated-summary.json")
    check(len(summary["pairs"]) == 3, "three pairs")
    changes = []
    for index, pair in enumerate(summary["pairs"]):
        folder = trial / f"pair-{index}"
        check(pair == read(folder / "screen-comparison.json"), "summary drift")
        check(pair["protocol"] == q["protocol"] and pair["screen_manifest_sha256"] == fixture, "protocol")
        check(pair["correctness_evidence"]["receipt_sha256"] == proof["receipt_sha256"], "qualification binding")
        manifest = read(folder / "screen-activation.json")
        check(manifest["source_sha256"] == expected, "worker")
        check(verify_hit_routes(manifest, trial / "workers")["verified"], "rank receipts")
        records = {}
        for arm in ("native", "candidate"):
            rows = [Completion(**json.loads(line)) for line in (folder / f"screen-{arm}-rows.jsonl").read_text().splitlines()]
            check(len(rows) == 40, "request count")
            for k, row in enumerate(rows):
                check(row.request_id == f"screen-{arm}-p{index}-{k}", "request order")
                check(len(row.tokens) == 1024 and row.cached_prompt_tokens == 3072, "output or APC")
                check(row.start <= row.first_token <= row.last_token <= row.done, "clock")
            check(metrics(rows) == pair["hot"][arm], "raw metrics")
            records[arm] = rows
        first_arm, second_arm = (("candidate", "native") if index % 2 else ("native", "candidate"))
        check(max(r.done for r in records[first_arm]) <= min(r.start for r in records[second_arm]), "arm order")
        diffs = [next((n for n, (x, y) in enumerate(zip(a.tokens, b.tokens), 1) if x != y), None)
                 for a, b in zip(records["native"], records["candidate"])]
        key = "output_tokens_per_second"
        gain = 100 * (pair["hot"]["candidate"][key] / pair["hot"]["native"][key] - 1)
        changes.append(gain)
        print(json.dumps(dict(pair=index, hot=pair["hot"], change_pct=gain, identical=diffs.count(None),
                              first_difference=diffs, cold=pair["cold"])))
    print(json.dumps(dict(verified_timing=True, launcher=role, mean_pct=statistics.mean(changes),
                          summary_sha256=digest(trial / "screen-repeated-summary.json"))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("qual", "trial", "model"):
        parser.add_argument(name, type=Path)
    audit(**vars(parser.parse_args()))
