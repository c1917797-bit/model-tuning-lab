"""Rebuild two independent, explicitly scoped Qwen3Next CPU patch archives."""

from contextlib import contextmanager
import io
import json
import os
from pathlib import Path
import tempfile
import zipfile

import switch_gated_norm as norm
import switch_patch as patch
from switch_codegen import _check, _json, _read, _sha
from validate_monkeypatch_package import digest


VERSION = "1.0.0"
TORCH = "2.8.0+cpu"
SWITCH = "MST_GDN_PATCH_ENABLE"
ENTRIES = {"conv": "causal_conv1d_update", "chunk": "chunk_gated_delta_rule"}
TEMPLATES = Path(__file__).with_name("switch_gdn_templates")
KERNELS = Path(__file__).with_name("switch_gdn_kernels")


def _render(kind, evidence_sha256, commit):
    _check(type(kind) is str and kind in ENTRIES, "unknown GDN treatment")
    digest(evidence_sha256, "evidence_sha256")
    digest(commit, "commit", length=40)
    template = (patch.SKILL / "assets/template/MANIFEST.json").read_text(encoding="utf-8")
    manifest = json.loads(template)
    kernel = (KERNELS / (kind + ".py")).read_text(encoding="utf-8-sig").encode()
    compile(kernel, "kernel.py", "exec", dont_inherit=True)
    files = {
        "kernel.py": kernel,
        "patch.py": patch._template(
            "patch.py",
            templates=TEMPLATES,
            KIND=kind,
            ENTRY=ENTRIES[kind],
            KERNEL_HASH=_sha(kernel),
            MODULE=norm.MODULE,
            SOURCE=norm.SOURCE,
            HF=norm.VERSION,
            TORCH=TORCH,
            SWITCH=SWITCH,
        ),
        "run_with_patch.sh": patch._template("run_with_patch.sh"),
    }
    files["sitecustomize.py"] = patch._template(
        "sitecustomize.py", templates=TEMPLATES, KIND=kind, PATCH_HASH=_sha(files["patch.py"])
    )
    manifest.update(
        name=f"mst-switch-gdn-{kind}-{VERSION}",
        version=VERSION,
        status="partial-component",
        backend="cpu",
        kind=kind,
        deployment_permitted=False,
        npu_candidate=False,
        template_sha256=_sha(template.encode()),
        source_contract=dict(
            live_module=norm.MODULE,
            live_object="Qwen3NextGatedDeltaNet",
            live_method=ENTRIES[kind],
            original="torch_" + ENTRIES[kind],
            source_sha256=norm.SOURCE,
            transformers_version=norm.VERSION,
            framework_version=TORCH,
            image_digest=None,
            cann_version=None,
            layers=[0, 2],
            dtype="float32",
            threads=1,
        ),
        evidence=dict(
            commit=commit, evidence_sha256=evidence_sha256, experiment_id=None, branch=None
        ),
        payload={key: _sha(data) for key, data in files.items()},
    )
    treatment = manifest["treatment"]
    treatment.update(switch=SWITCH, entrypoint="patch:activate", scope="explicit-model-context")
    for role in ("launcher", "loader", "patch"):
        treatment[role + "_sha256"] = _sha(files[treatment[role + "_file"]])
    manifest["activation"].update(marker_prefix="MST_GDN_ACTIVE", required_roles=["cpu-worker"])
    manifest["rollback"].update(
        disable_command=SWITCH + "=0",
        uninstall_command="leave the context, remove the package path and restart a native worker",
    )
    files["MANIFEST.json"] = _json(manifest)
    return files


def _folder(folder):
    path = Path(os.path.abspath(folder))
    _check(not path.is_symlink() and path.resolve() == path, "invalid GDN package directory")
    return path


def build(kind, folder, *, evidence_sha256, commit):
    """Write a new immutable-by-convention directory. Never replace a measured version."""
    out = _folder(folder)
    files = _render(kind, evidence_sha256, commit)
    name = json.loads(files["MANIFEST.json"])["name"]
    out.mkdir(parents=True, exist_ok=False)
    patch._write(out / name, files)
    with (out / (name + ".zip")).open("xb") as stream:
        stream.write(patch._zip(files))
    return verify(kind, out, evidence_sha256=evidence_sha256, commit=commit)


def _checked(kind, folder, evidence_sha256, commit):
    out = _folder(folder)
    files = _render(kind, evidence_sha256, commit)
    name = json.loads(files["MANIFEST.json"])["name"]
    archive = name + ".zip"
    _check(
        out.is_dir() and {p.name for p in out.iterdir()} == {name, archive},
        "unexpected GDN delivery contents",
    )
    patch._compare(out / name, files)
    data = _read(out / archive)
    _check(data == patch._zip(files), "GDN archive differs from trusted rebuild")
    checks = patch._static(out / name)
    _check(
        all(
            not check["static_identity_valid"] and "image_digest" in check["error"]
            for check in checks.values()
        ),
        "expected the official image gate to remain closed",
    )
    result = dict(
        schema="switch-gdn-delivery/v1",
        kind=kind,
        status="partial-component",
        version=VERSION,
        package=name,
        archive=archive,
        archive_sha256=_sha(data),
        manifest_sha256=_sha(files["MANIFEST.json"]),
        patch_sha256=_sha(files["patch.py"]),
        kernel_sha256=_sha(files["kernel.py"]),
        source_sha256=norm.SOURCE,
        evidence_sha256=evidence_sha256,
        commit=commit,
        validators=checks,
        backend="cpu",
        npu_candidate=False,
        device_compiled=False,
        deployment_permitted=False,
    )
    return result, data, files


def verify(kind, folder, *, evidence_sha256, commit):
    """Static replay only. Never load code from the archive, model or supplied directory."""
    return _checked(kind, folder, evidence_sha256, commit)[0]


@contextmanager
def applied(kind, folder, model, *, evidence_sha256, commit):
    """Use a private extraction of the exact checked bytes. No sys.path or class patch."""
    report, data, files = _checked(kind, folder, evidence_sha256, commit)
    with tempfile.TemporaryDirectory() as work:
        root = Path(work) / report["package"]
        # All paths and bytes are identical to the trusted deterministic archive.
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            archive.extractall(work)
        patch._compare(root, files)
        loader = root / "sitecustomize.py"
        namespace = {"__name__": f"mst_gdn_{kind}_loader", "__file__": str(loader)}
        exec(compile(files[loader.name], str(loader), "exec", dont_inherit=True), namespace)
        with namespace["applied"](model) as stats:
            yield stats
