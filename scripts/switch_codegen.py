"""Generate reviewed gate implementations without importing model code."""

import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
TEMPLATES = ROOT / "scripts/switch_gate_templates"
CHECKER = ROOT / ".agents/skills/ascend-operator-optimization/scripts/check_score_inputs.py"
TOLERANCES = {"float32": 2e-6, "float16": 0.002, "bfloat16": 0.016}
FILES = ("adapter.py", "kernel.py", "check_cpu.py", "standalone.py")


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _json(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def _read(path):
    _check(
        not path.is_symlink() and path.is_file() and path.stat().st_size <= 1024**2,
        "expected bounded regular file",
    )
    return path.read_bytes()


def supports_silu_mul_shape(shape):
    """Keep candidate admission and package rendering on the same shape contract."""
    return (
        type(shape) is list
        and 1 <= len(shape) <= 5
        and all(type(i) is int and i > 0 for i in shape)
        and math.prod(shape) <= 4194304
    )


def _render(task):
    if type(task) is dict and task.get("kind") == "rms_norm_gated":
        from switch_gated_norm import render

        return render(task)
    _check(
        type(task) is dict
        and set(task) == {"kind", "node", "shape", "dtype", "graph_sha256"}
        and task["kind"] == "silu_mul",
        "expected a single reviewed silu_mul task",
    )
    node, shape, dtype = task["node"], task["shape"], task["dtype"]
    _check(
        type(node) is str
        and re.fullmatch("n[0-9]{1,6}", node)
        and type(dtype) is str
        and dtype in TOLERANCES,
        "unsupported task identity",
    )
    _check(
        type(task["graph_sha256"]) is str and re.fullmatch("[a-f0-9]{64}", task["graph_sha256"]),
        "missing graph identity",
    )
    _check(supports_silu_mul_shape(shape), "unsupported shape")
    key = _sha(_json(task))[:16]
    block = min(1024, max(64, 1 << (math.prod(shape) - 1).bit_length()))
    cases = []
    for label, dims in [
        ("selected", shape),
        ("aligned", [block]),
        ("tail", [block + 1]),
        ("single", [1]),
    ]:
        if not any(row["shape"] == dims for row in cases):
            cases.append(dict(case_id=key + "-" + label, shape=dims, dtype=dtype))
    # FP32 sigmoid(-90) can round to zero even when multiplication by a
    # large value would make the mathematical result significant.
    limit = 500 if dtype == "float16" else 1.0e30
    constants = {
        "SHAPE": repr(tuple(shape)),
        "DTYPE": dtype,
        "NAMESPACE": "mst_gate_" + key,
        "UP_LIMIT": repr(limit),
        "SHAPES": repr(tuple(tuple(row["shape"]) for row in cases)),
        "BLOCK": str(block),
        "CASES": repr(cases),
        "TOL": repr(TOLERANCES[dtype]),
    }
    files = {}
    for name in FILES:
        code = (TEMPLATES / (name + ".in")).read_text(encoding="utf-8-sig")
        for marker, value in constants.items():
            code = code.replace("@" + marker + "@", value)
        compile(code, name, "exec", dont_inherit=True)
        files[name] = code.encode()
    files["cases.json"] = _json(
        dict(
            operator="mst_silu_mul",
            cases=cases,
            block=block,
            oracle="fp64_silu_times_up_then_cast",
            atol=TOLERANCES[dtype],
            rtol=TOLERANCES[dtype],
            finite_only=True,
            gate_abs_max=80,
            up_abs_max=limit,
        )
    )
    manifest = dict(
        schema="switch-gate-source/v1",
        task=task,
        namespace="mst_gate_" + key,
        files={name: _sha(data) for name, data in files.items()},
        status="partial-component",
        enabled_by_default=False,
        backend="triton-ascend",
        device_compiled=False,
        deployment_permitted=False,
        cannbot=dict(
            mode="standalone",
            status="missing_measurements",
            requires=["pinned_scoring_revision", "campaign", "device_report"],
        ),
    )
    files["manifest.json"] = _json(manifest)
    return files


def _write(files, directory):
    for name, data in files.items():
        with (directory / name).open("xb") as file:
            file.write(data)


def generate(task, out):
    """Emit deterministic source bytes into an unused directory, never overwrite."""
    files = _render(task)
    root = Path(out)
    root.mkdir(exist_ok=False)
    _write(files, root)
    return json.loads(files["manifest.json"])


def _checked(package):
    """Match every byte to a local template. Self-reported hashes cannot admit new code."""
    path = Path(package)
    _check(path.is_dir() and not path.is_symlink(), "invalid package directory")
    manifest = json.loads(_read(path / "manifest.json"))
    files = _render(manifest["task"])
    _check(
        {p.name for p in path.iterdir()} == set(files)
        and all(_read(path / name) == data for name, data in files.items()),
        "package differs from trusted generator",
    )
    return files


@contextmanager
def registered(package, *, enabled=False):
    """Explicit, process-local PyTorch dispatcher. Only load regenerated trusted bytes."""
    files = _checked(package)
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        _write(files, root)
        spec = importlib.util.spec_from_file_location("mst_gate_adapter", root / "adapter.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with module.registered(enabled=enabled) as handle:
            yield handle


def verify(package):
    """Run isolated CPU TorchScript and fallback tests, never a device workload."""
    files = _checked(package)
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        _write(files, root)
        result = subprocess.run(
            [sys.executable, "-I", "-B", str(root / "check_cpu.py")],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if result.returncode:
            raise RuntimeError(
                "CPU check requires CPU torch with removable Library: " + result.stderr[-700:]
            )
        evidence = json.loads(result.stdout)
    return dict(
        manifest_sha256=_sha(files["manifest.json"]),
        **evidence,
        device_compiled=False,
        deployment_permitted=False,
    )


def score_inputs(package, campaign, revision, report=None):
    """Read the real CannBot scoring domain. Never invent anchors or device samples."""
    files = _checked(package)
    contract = json.loads(files["cases.json"])
    _check(contract["operator"] == "mst_silu_mul", "CPU-only norm has no device scoring campaign")
    _check(revision in ("3ed2864", "ba2de6e"), "unknown scoring revision")
    cmd = [sys.executable, "-B", str(CHECKER), "--scoring-revision", revision]
    with tempfile.TemporaryDirectory() as work:
        for label, path in (("campaign", campaign), ("report", report)):
            if label == "report" and path is None:
                continue
            raw = _read(Path(path))
            data = json.loads(raw)
            _check(
                data["operator"] == contract["operator"]
                and sorted(row["case_id"] for row in data["cases"])
                == sorted(row["case_id"] for row in contract["cases"]),
                "operator or case coverage mismatch",
            )
            frozen = Path(work) / (label + ".json")
            frozen.write_bytes(raw)
            cmd.extend(["--" + label, str(frozen)])
        result = subprocess.run(cmd, cwd=work, capture_output=True, text=True, timeout=30)
        _check(result.returncode in (0, 1) and result.stdout, "official score-input check failed")
        receipt = json.loads(result.stdout)
    return dict(
        check=receipt,
        missing_report=report is None,
        deployment_permitted=False,
        checker_sha256=_sha(CHECKER.read_bytes()),
        campaign_validated=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    gen = commands.add_parser("generate")
    gen.add_argument("task", type=Path)
    gen.add_argument("--out", type=Path, required=True)
    commands.add_parser("verify").add_argument("package", type=Path)
    score = commands.add_parser("score-inputs")
    score.add_argument("package", type=Path)
    score.add_argument("--campaign", type=Path, required=True)
    score.add_argument("--scoring-revision", choices=("3ed2864", "ba2de6e"), required=True)
    score.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.action == "generate":
        result = generate(json.loads(_read(args.task).decode("utf-8-sig")), args.out)
    elif args.action == "verify":
        result = verify(args.package)
    else:
        result = score_inputs(args.package, args.campaign, args.scoring_revision, args.report)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
