"""Replay the Qwen3.8 stable30 TP4 confirmation from an extracted evidence bundle.

Run with Python -I -B and --root pointing to the directory containing SHA256SUMS.
Only the two repository checkers run. Bundle sources are hashed as data.
Worker receipts establish recorded TP4 participation. The redacted archive
cannot re-run numerical checks or establish physical device identities.
"""
import argparse
from contextlib import redirect_stdout
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys


BENCH = Path(__file__).resolve().parents[4] / "projects/qwen38-stable30-20261221/bench"
POLICY = "7bc5ce5c820bbf19225cf6910a7d3e9cd7cbdf418506c60900e57319c980afb3"
INDEX_SHA = "8c655c5c68a508da2fa096ed0ec52b39d00ab61f655ba63a77946d06db09ed06"
CASES = {"b4s": (4096, 1, 6), "b4b": (4096, 32, 4),
         "b8s": (8192, 1, 6), "b8b": (8192, 32, 4)}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def checker(name):
    require(name in ("check23", "stable30"), "unknown checker")
    path = BENCH / (name + ".py")
    require(path.resolve(strict=True) == path, "checker outside repository")
    spec = importlib.util.spec_from_file_location("_tp_matrix_" + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_index(root):
    # Pin the receipt itself before trusting any filename supplied by the bundle.
    raw = (root / "SHA256SUMS").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == INDEX_SHA, "unexpected stable30 manifest")
    for line in raw.decode().splitlines():
        expected, name = line.split("  ", 1)
        path = root / name
        require(path.resolve(strict=True) == path and path.is_file(), f"invalid artifact {name}")
        require(hashlib.sha256(path.read_bytes()).hexdigest() == expected, f"changed artifact {name}")


def validate_matrix(report, historical):
    """Recheck the matrix contract independently of the stored promotion flags."""
    require(report["verified"] is True and report["threshold_pct"] == 30
            and report["complete_matrix"] and report["common_guard"] and report["common_policy"],
            "incomplete or inconsistent matrix")
    runs = report["runs"]
    require([r["run"] for r in runs] == list(CASES), "missing or reordered workload")
    require(len({r["guard"] for r in runs}) == 1, "baseline guard drift")
    summary, all_pairs, tokens = [], [], 0
    for run in runs:
        tag = run["run"]
        prompt, batch, repeats = CASES[tag]
        require(run["verified"] and run["policy_sha256"] == POLICY, f"{tag} policy drift")
        require((run["prompt_tokens"], run["batch"], run["output_tokens"]) == (prompt, batch, 16),
                f"{tag} workload mismatch")
        old = historical[tag]
        require(old["verified"] and old["run"] == "u" + tag[1:] and old["guard"] == run["guard"]
                and run["reference"]["source"] == "native_eager" and old["reference"] == run["reference"],
                f"{tag} native reference mismatch")
        workers = run["ranks"]["workers"]
        require(len(workers) == len(set(workers)) == 4 and all(type(pid) is int and pid > 0 for pid in workers),
                f"{tag} distinct TP4 workers required")
        # Three verification slots and four warmups, then four arms per repeat.
        compared = (6 + 4*repeats)*batch*16
        require(run["token_mismatches"] == 0 and run["compared_tokens"] == compared,
                f"{tag} output token coverage")
        tokens += compared
        combined = run["comparisons"]["combined"]
        pairs = combined["pair_rows"]
        require(combined["arm"] == 3 and combined["pairs"] == len(pairs) == repeats
                and [p["iteration"] for p in pairs] == list(range(repeats)), f"{tag} incomplete pairs")
        durations = []
        for pair in pairs:
            base, trial = pair["baseline_ns"], pair["trial_ns"]
            require(all(type(v) is int and v > 0 for v in (base, trial)), f"{tag} invalid timing")
            require(10*base >= 13*trial and pair["at_least_30pct"] is True,
                    f"{tag} iteration {pair['iteration']} below 30 percent")
            durations.append((base, trial))
        all_pairs.extend(durations)
        summary.append(dict(run=tag, pairs=repeats, compared_tokens=compared,
                            gain_pct=pooled_gain(durations),
                            floor_pct=min(100*(a-b)/b for a, b in durations)))
    require(report["all_workloads_at_target"] is True and report["pooled_at_least_30pct"] is True,
            "inconsistent matrix decision")
    return dict(verified=True, policy_sha256=POLICY, pairs=len(all_pairs), compared_tokens=tokens,
                token_mismatches=0, pooled_gain_pct=pooled_gain(all_pairs),
                floor_pct=min(r["floor_pct"] for r in summary), runs=summary)


def pooled_gain(pairs):
    total = sum(a for a, _ in pairs)
    trial = sum(b for _, b in pairs)
    return 100*(total-trial)/trial


def audit(root):
    require(__debug__, "run without -O so the extension checks are enabled")
    root = root.resolve(strict=True)
    verify_index(root)
    timing, stable = checker("check23"), checker("stable30")
    plan = timing.decode((root / "evidence/plan30.json").read_bytes())
    require(plan["version"] == "stable30" and plan["final"] == plan["sets"]["stable30"] == list(CASES),
            "unexpected experiment plan")
    paths = [root / "results" / tag for tag in CASES]
    report = timing.evaluate(paths)
    previous = {}
    for folder in paths:
        doc = timing.decode((folder / "audit21.json").read_bytes())
        require(doc["runtime"] == {"vllm": "0.30.0", "vllm_ascend": "0.30.0"}, "runtime drift")
        with redirect_stdout(io.StringIO()):
            stable.verify(folder, artifact_root=root)
        prior = root / "history30/results" / ("u" + folder.name[1:])
        previous[folder.name] = timing.verify(prior)
    summary = validate_matrix(report, previous)
    stored = timing.decode((root / "evidence/metrics30.json").read_bytes())
    require(report == stored, "recomputed report differs from archived metrics")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = audit(args.root)
    except (OSError, ValueError, AssertionError, LookupError, TypeError, ArithmeticError) as exc:
        print(json.dumps(dict(verified=False, error=str(exc) or "extension check failed")))
        return 1
    print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
