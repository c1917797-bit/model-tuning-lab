"""Versioned, removable gate patches with isolated CPU verification."""

import argparse
from contextlib import contextmanager, ExitStack
import importlib.metadata
import importlib.util
import io
import json
import keyword
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import MethodType, SimpleNamespace
import zipfile

import switch_codegen as codegen
import switch_gated_norm as norm
import switch_norm_runtime as norm_runtime
import validate_monkeypatch_package as delivery
from switch_codegen import _check, _json, _read, _sha

ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / ".agents/skills/runtime-monkeypatch-delivery"
VERSION = "1.0.0"
NAME = "mst-switch-gate-" + VERSION
NORM_NAME = "mst-switch-rms-norm-gated-" + VERSION
TEMPLATES = ROOT / "scripts/switch_patch_templates" / VERSION
SWITCH = "MST_GATE_PATCH_ENABLE"
FIXTURE = ROOT / "examples/switch_graph/modeling.py"
SOURCE = "7fee3d8b95d69c9afbff3d05d97f12cd3766a2ff29cbaf5388fb5a1bb9dda524"
TASK = dict(
    kind="silu_mul",
    node="n3",
    shape=[16, 64],
    dtype="float32",
    graph_sha256="1916574716a6b401df5c0469161ca916ab723e3103fd373e44f2b8f4d46f1023",
)


@contextmanager
def applied_norm(model, packages, *, enabled=False):
    """Temporarily bind generated norm operators to one already loaded, trusted CPU model."""
    report = SimpleNamespace(stats=dict(cpu=0, npu=0, fallback=0), hits={}, restored=True)
    if enabled is not True:
        yield report
        return
    _check(importlib.metadata.version("transformers") == norm.VERSION, "unreviewed transformers")
    owner, original = norm_runtime.original_class(norm.MODULE, norm.OWNER, norm.SOURCE)
    modules = [m for m in model.modules() if type(m) is owner]
    _check(modules and all("forward" not in vars(m) for m in modules), "missing or patched norm")
    with ExitStack() as stack:
        handles = {}
        for path in packages:
            task = json.loads(codegen._checked(path)["manifest.json"])["task"]
            _check(task["kind"] == norm.KIND, "unexpected norm task")
            shape = tuple(task["shape"])
            key = (shape, "torch." + task["dtype"])
            _check(key not in handles, "duplicate norm signature")
            handles[key] = stack.enter_context(codegen.registered(path, enabled=True))
            report.hits["x".join(map(str, shape))] = 0
        _check(handles, "empty norm dispatch")
        run = norm_runtime.replacement(original, handles, report.stats, report.hits, lambda _: None)
        changed = []
        report.restored = False
        try:
            for m in modules:
                method = MethodType(run, m)
                m.forward = method
                changed.append((m, method))
            yield report
        finally:
            for m, method in changed:
                if vars(m).get("forward") is method:
                    del m.forward
            report.restored = all(
                "forward" not in vars(m) and type(m).forward is original for m, _ in changed
            )
            _check(report.restored, "norm hook ownership changed")


def _identifier(name):
    _check(
        isinstance(name, str)
        and delivery.IDENT.fullmatch(name)
        and not keyword.iskeyword(name)
        and not name.startswith("__"),
        "invalid target",
    )


def _binding(binding):
    if binding is None:
        return dict(
            module="mst_gate_fixture",
            owner="GatedBlock",
            entry="forward",
            source_sha256=SOURCE,
            task=TASK,
            seam="block",
            backend="cpu",
            torch_version=importlib.metadata.version("torch"),
        )
    fields = {"module", "owner", "entry", "source_sha256", "review_sha256", "task", "reviewed"}
    _check(
        type(binding) is dict
        and fields <= set(binding) <= fields | {"provenance", "backend", "decode_task"}
        and binding["reviewed"] is True,
        "explicit reviewed gate binding required",
    )
    backend = binding.get("backend", "cpu")
    _check(backend in ("cpu", "npu"), "unknown gate backend")
    _check(backend == "cpu" or "provenance" in binding, "NPU requires complete provenance")
    _check(isinstance(binding["module"], str), "module name required")
    for item in binding["module"].split("."):
        _identifier(item)
    if binding["owner"] is not None:
        _identifier(binding["owner"])
    _identifier(binding["entry"])
    for key in ("source_sha256", "review_sha256"):
        delivery.digest(binding[key], key)
    _check(isinstance(binding["task"], dict), "invalid operator task")
    if "decode_task" in binding:
        primary, decode = binding["task"], binding["decode_task"]
        _check(
            primary.get("kind") == norm.KIND
            and type(decode) is dict
            and all(
                primary.get(k) == decode.get(k) for k in ("kind", "source_sha256", "dtype", "eps")
            )
            and primary.get("shape") != decode.get("shape")
            and primary.get("graph_sha256") != decode.get("graph_sha256"),
            "need two compatible RMSNormGated tasks with distinct shapes and graph identities",
        )
    if binding["task"].get("kind") == norm.KIND:
        _check(
            backend == "cpu"
            and binding["module"] == norm.MODULE
            and binding["owner"] == norm.OWNER
            and binding["entry"] == "forward"
            and binding["source_sha256"] == norm.SOURCE
            and binding["review_sha256"] != norm.SOURCE
            and importlib.metadata.version("transformers") == norm.VERSION,
            "need pinned CPU RMSNormGated binding",
        )
    if "provenance" in binding:
        p = binding["provenance"]
        _check(
            type(p) is dict
            and set(p) == {"image_digest", "cann_version", "experiment_id", "branch", "commit"},
            "incomplete delivery provenance",
        )
        _check(
            isinstance(p["image_digest"], str) and p["image_digest"].startswith("sha256:"),
            "expected image SHA256",
        )
        delivery.digest(p["image_digest"][7:], "image_digest")
        delivery.digest(p["commit"], "commit", length=40)
        for key in ("cann_version", "experiment_id", "branch"):
            delivery.nonplaceholder(p[key], key)
        _check(
            p["branch"].startswith("work/") and p["branch"][5:].strip(),
            "expected work/* evidence branch",
        )
    if binding["task"].get("kind") == norm.KIND:
        return dict(
            binding,
            seam=norm.KIND,
            backend=backend,
            torch_version=importlib.metadata.version("torch"),
            transformers_version=norm.VERSION,
        )
    return dict(
        binding, seam="gate", backend=backend, torch_version=importlib.metadata.version("torch")
    )


def _template(name, *, templates=TEMPLATES, **values):
    text = (templates / (name + ".in")).read_text(encoding="utf-8-sig")
    for key, value in values.items():
        text = text.replace("@" + key + "@", value)
    if name.endswith(".py"):
        compile(text, name, "exec", dont_inherit=True)
    return text.encode()


def _render(binding):
    target = _binding(binding)
    operator = codegen._render(target["task"])
    files = {"operator/" + key: data for key, data in operator.items()}
    is_norm = target["seam"] == norm.KIND
    if binding is None:
        source = FIXTURE.read_text(encoding="utf-8").encode()
        _check(_sha(source) == SOURCE, "unreviewed model change")
        files["example/mst_gate_fixture.py"] = source
        files["example/probe.py"] = _template("probe.py")
    pins = dict(
        BINDING_HASH=_sha(json.dumps(target, sort_keys=True, separators=(",", ":")).encode()),
        ADAPTER_HASH=_sha(operator["adapter.py"]),
    )
    if is_norm:
        adapters = {"operator": pins["ADAPTER_HASH"]}
        rows = [target["task"]["shape"][0]]
        if "decode_task" in target:
            decode = codegen._render(target["decode_task"])
            files.update({"decode_operator/" + key: data for key, data in decode.items()})
            adapters["decode_operator"] = _sha(decode["adapter.py"])
            rows.append(target["decode_task"]["shape"][0])
        files["patch.py"] = _template(
            "patch.py",
            templates=norm.TEMPLATES,
            RUNTIME=Path(norm_runtime.__file__).read_text(encoding="utf-8-sig"),
            ADAPTER_HASHES=repr(adapters),
            **pins,
        )
        files["example/probe.py"] = _template(
            "probe.py",
            templates=norm.TEMPLATES,
            ROWS=repr(rows),
            DTYPE=target["task"]["dtype"],
        )
    else:
        files["patch.py"] = _template(
            "patch.py",
            **pins,
            KERNEL_HASH=_sha(operator["kernel.py"]),
            UP_LIMIT=repr(json.loads(operator["cases.json"])["up_abs_max"]),
        )
    files["sitecustomize.py"] = _template("sitecustomize.py", PATCH_HASH=_sha(files["patch.py"]))
    files["run_with_patch.sh"] = _template("run_with_patch.sh")
    template = (SKILL / "assets/template/MANIFEST.json").read_text(encoding="utf-8")
    manifest = json.loads(template)
    provenance = target.get("provenance", {})
    manifest.update(
        name=NORM_NAME if is_norm else NAME,
        version=VERSION,
        status="partial-component",
        binding=target,
        deployment_permitted=False,
        backend=target["backend"],
        template_sha256=_sha(template.encode()),
        source_contract=dict(
            live_module=target["module"],
            live_object=target["owner"] or target["entry"],
            live_method=target["entry"] if target["owner"] else None,
            source_sha256=target["source_sha256"],
            framework_version=target["torch_version"],
            image_digest=provenance.get("image_digest"),
            cann_version=provenance.get("cann_version"),
        ),
        evidence={key: provenance.get(key) for key in ("branch", "commit", "experiment_id")},
        payload={key: _sha(data) for key, data in files.items()},
    )
    treatment = manifest["treatment"]
    treatment.update(switch=SWITCH)
    for field in ("launcher", "loader", "patch"):
        treatment[field + "_sha256"] = _sha(files[treatment[field + "_file"]])
    manifest["activation"].update(
        marker_prefix="MST_GATE_ACTIVE", required_roles=[target["backend"] + "-worker"]
    )
    manifest["rollback"].update(
        disable_command=SWITCH + "=0",
        uninstall_command="restart without run_with_patch.sh or patch PYTHONPATH",
    )
    files["MANIFEST.json"] = _json(manifest)
    return files


def _zip(files):
    buffer = io.BytesIO()
    package_name = json.loads(files["MANIFEST.json"])["name"]
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in sorted(files.items()):
            info = zipfile.ZipInfo(package_name + "/" + name)
            info.create_system = 3
            info.external_attr = (0o100755 if name.endswith(".sh") else 0o100644) << 16
            archive.writestr(info, data)
    return buffer.getvalue()


def _write(root, files):
    root.mkdir()
    for name, data in files.items():
        path = root / name
        path.parent.mkdir(exist_ok=True)
        with path.open("xb") as stream:
            stream.write(data)
        if name.endswith(".sh"):
            path.chmod(0o755)


def _static(root):
    path = SKILL / "scripts/validate_monkeypatch_package.py"
    spec = importlib.util.spec_from_file_location("mst_skill_validator", path)
    skill = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(skill)
    result = {}
    for key, checker in (("skill", skill), ("repository", delivery)):
        try:
            checker.validate(root)
        except ValueError as exc:
            result[key] = dict(static_identity_valid=False, error=str(exc))
        else:
            result[key] = dict(static_identity_valid=True)
    return result


def _validate_npu(files, checks):
    """A positive static candidate is never admission to run or deploy."""
    manifest = json.loads(files["MANIFEST.json"])
    if manifest["backend"] != "npu":
        return False
    _check(
        manifest["binding"]["seam"] == "gate"
        and manifest["binding"]["reviewed"] is True
        and set(checks) == {"skill", "repository"}
        and all(check["static_identity_valid"] is True for check in checks.values()),
        "NPU requires both delivery validators to pass",
    )
    return True


def _probe(root, mode, *, is_norm=False):
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.upper().startswith("PYTHON") and k.upper() != SWITCH
    }
    example = root / "example"
    if is_norm:
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    if mode != "uninstalled":
        env["PYTHONPATH"] = os.pathsep.join((str(root), str(example)))
    if mode == "enabled":
        env[SWITCH] = "1"
    result = subprocess.run(
        [sys.executable, "-s", "-B", str(example / "probe.py")],
        env=env,
        cwd=example,
        text=True,
        capture_output=True,
        timeout=90,
    )
    _check(result.returncode == 0, "CPU patch check failed: " + result.stderr[-700:])
    record = json.loads(result.stdout)
    events = [json.loads(line) for line in result.stderr.splitlines() if line.startswith("{")]
    active = mode == "enabled"
    expected = ["MST_GATE_ACTIVE", "MST_GATE_HOT", "MST_GATE_FALLBACK", "MST_GATE_ROLLBACK"]
    _check(
        record["activated"] is active
        and record["rollback"] is active
        and [e["event"] for e in events] == (expected if active else []),
        "activation, hot call or rollback mismatch",
    )
    if active:
        count = 1
        if is_norm:
            target = json.loads(_read(root / "MANIFEST.json"))["binding"]
            hits = {
                "x".join(map(str, target[key]["shape"])): 1
                for key in ("task", "decode_task")
                if key in target
            }
            _check(events[-1]["hits"] == hits, "not all reviewed norm shapes were dispatched")
            record["hits"] = hits
            count = len(hits)
        _check(
            all(
                e["pid"] == record["pid"]
                and e["role"] == "cpu-worker"
                and e["manifest_sha256"] == _sha(_read(root / "MANIFEST.json"))
                and e["patch_sha256"] == _sha(_read(root / "patch.py"))
                and e["source_sha256"] == (norm.SOURCE if is_norm else SOURCE)
                for e in events
            )
            and events[-1]["stats"] == {"cpu": count, "npu": 0, "fallback": count if is_norm else 0},
            "unexpected process identity or dispatcher stats",
        )
    return dict(record, events=events)


def _compare(root, files):
    _check(
        root.is_dir() and not root.is_symlink() and root.resolve() == root.absolute(),
        "invalid package directory",
    )
    expected = set(files) | {Path(name).parent.as_posix() for name in files if "/" in name}
    observed = set()
    for path in root.rglob("*"):
        name = path.relative_to(root).as_posix()
        _check(
            name in expected and not path.is_symlink() and path.resolve() == path.absolute(),
            "unrecognized package entry",
        )
        if name in files:
            _check(_read(path) == files[name], "package differs from trusted templates")
        else:
            _check(path.is_dir(), "unexpected file")
        observed.add(name)
    _check(expected == observed, "missing package entry")


def verify(out, *, binding=None):
    """Compare every byte, including archive metadata. Never import from the input."""
    out = Path(os.path.abspath(out))
    files = _render(binding)
    name = json.loads(files["MANIFEST.json"])["name"]
    package = out / name
    archive = out / (name + ".zip")
    _compare(package, files)
    data = _zip(files)
    _check(_read(archive) == data, "archive differs from trusted templates")
    probes = {}
    with tempfile.TemporaryDirectory() as work:
        root = Path(work) / name
        _write(root, files)
        checks = _static(root)
        candidate = _validate_npu(files, checks)
        if binding is None or name == NORM_NAME:
            for mode in ("disabled", "enabled", "uninstalled"):
                probes[mode] = _probe(root, mode, is_norm=name == NORM_NAME)
            _check(
                len({p["reference_sha256"] for p in probes.values()}) == 1,
                "baseline changed across restarts",
            )
    result = dict(
        schema="switch-patch-check/v1",
        status="partial-component",
        version=VERSION,
        package=str(package),
        archive=str(archive),
        archive_sha256=_sha(data),
        manifest_sha256=_sha(files["MANIFEST.json"]),
        operator_sha256=_sha(files["operator/manifest.json"]),
        activated=bool(probes),
        rollback=bool(probes),
        probes=probes,
        validators=checks,
        backend=json.loads(files["MANIFEST.json"])["backend"],
        npu_candidate=candidate,
        deployment_permitted=False,
        device_compiled=False,
    )
    if "decode_operator/manifest.json" in files:
        result["decode_operator_sha256"] = _sha(files["decode_operator/manifest.json"])
    return result


def build(operator_dir, out, *, binding=None, decode_dir=None):
    """Package an exact gate or a matched prefill/decode norm pair under one switch."""
    operator = codegen._checked(operator_dir)
    files = _render(binding)
    _check(
        all(files.get("operator/" + k) == v for k, v in operator.items()),
        "operator does not match the reviewed binding",
    )
    _check(
        (decode_dir is not None) == ("decode_operator/manifest.json" in files),
        "decode_dir and decode_task must be provided together",
    )
    if decode_dir is not None:
        decode = codegen._checked(decode_dir)
        _check(
            all(files.get("decode_operator/" + k) == v for k, v in decode.items()),
            "decode operator does not match the reviewed binding",
        )
    out = Path(os.path.abspath(out))
    _check(not out.is_symlink() and out.resolve() == out, "invalid output directory")
    if binding is not None and binding.get("backend") == "npu":
        # A failed check must not leave a launchable candidate at the destination.
        with tempfile.TemporaryDirectory() as work:
            root = Path(work) / NAME
            _write(root, files)
            _validate_npu(files, _static(root))
    out.mkdir(parents=True, exist_ok=False)
    name = json.loads(files["MANIFEST.json"])["name"]
    _write(out / name, files)
    with (out / (name + ".zip")).open("xb") as stream:
        stream.write(_zip(files))
    return verify(out, binding=binding)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    build_cmd = commands.add_parser("build")
    build_cmd.add_argument("operator", type=Path)
    build_cmd.add_argument("--decode-dir", type=Path)
    build_cmd.add_argument("--out", type=Path, required=True)
    check_cmd = commands.add_parser("verify")
    check_cmd.add_argument("out", type=Path)
    for cmd in (build_cmd, check_cmd):
        cmd.add_argument("--binding", type=Path)
    args = parser.parse_args()
    binding = json.loads(_read(args.binding).decode("utf-8-sig")) if args.binding else None
    if args.action == "build":
        result = build(args.operator, args.out, binding=binding, decode_dir=args.decode_dir)
    else:
        result = verify(args.out, binding=binding)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
