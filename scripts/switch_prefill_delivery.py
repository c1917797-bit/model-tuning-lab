"""Rebuild and statically verify the tiny CPU Qwen3Next prefill continuation patch."""

from contextlib import contextmanager
import io
import json
from pathlib import Path
import tempfile
import zipfile

import switch_gdn_delivery as gdn
import switch_patch as patch
from switch_codegen import _check, _json, _read, _sha
from validate_monkeypatch_package import digest


VERSION = "1.0.0"
NAME = "mst-switch-prefill-state-" + VERSION
KIND = "prefill"
SWITCH = "MST_PREFILL_STATE_ENABLE"
TEMPLATES = Path(__file__).with_name("switch_prefill_templates")
RUNTIME = Path(__file__).with_name("switch_prefill_runtime.py")
# Reviewed GDN guard through _targets, with its single kernel digest slot still unfilled.
GUARD = "76286c2514b39a261cfbd075b9bcbb9a6d3d6de979b3f9fdf79758c92147769b"
DECORATOR = "94728825190dff491f2e0b93beb59c8246adb0b6049e3203c511405f43bb7e30"


def _guard(kernel_sha256):
    source = patch._template(
        "patch.py",
        templates=gdn.TEMPLATES,
        KIND=KIND,
        ENTRY=gdn.ENTRIES["chunk"],
        MODULE=gdn.norm.MODULE,
        SOURCE=gdn.norm.SOURCE,
        HF=gdn.norm.VERSION,
        TORCH=gdn.TORCH,
        SWITCH=SWITCH,
    )
    guard, marker, _ = source.partition(b"@contextmanager\ndef activate(model):\n")
    _check(
        marker and _sha(guard) == GUARD and guard.count(b"@KERNEL_HASH@") == 1,
        "unreviewed prefill target guard",
    )
    return guard.replace(b"@KERNEL_HASH@", kernel_sha256.encode())


def _render(evidence_sha256, commit):
    digest(evidence_sha256, "evidence_sha256")
    digest(commit, "commit", length=40)
    template = (patch.SKILL / "assets/template/MANIFEST.json").read_text(encoding="utf-8")
    manifest = json.loads(template)
    kernel = _read(RUNTIME).decode("utf-8-sig").replace("\r\n", "\n").encode()
    compile(kernel, "kernel.py", "exec", dont_inherit=True)
    guard = _guard(_sha(kernel))
    entry = guard + patch._template(
        "activate.py", templates=TEMPLATES, SWITCH=SWITCH, DECORATOR=DECORATOR
    )
    compile(entry, "patch.py", "exec", dont_inherit=True)
    files = {
        "kernel.py": kernel,
        "patch.py": entry,
        "run_with_patch.sh": patch._template("run_with_patch.sh"),
        "sitecustomize.py": patch._template(
            "sitecustomize.py", templates=gdn.TEMPLATES, KIND=KIND, PATCH_HASH=_sha(entry)
        ),
    }
    manifest.update(
        name=NAME,
        version=VERSION,
        status="partial-component",
        backend="cpu",
        kind=KIND,
        deployment_permitted=False,
        npu_candidate=False,
        template_sha256=_sha(template.encode()),
        source_contract=dict(
            live_module=gdn.norm.MODULE,
            live_object="Qwen3NextGatedDeltaNet",
            live_method="forward",
            source_sha256=gdn.norm.SOURCE,
            transformers_version=gdn.norm.VERSION,
            framework_version=gdn.TORCH,
            image_digest=None,
            cann_version=None,
            layers=[0, 2],
            dtype="float32",
            threads=1,
            guard_entry=gdn.ENTRIES["chunk"],
            guard_object="Qwen3NextForCausalLM.forward",
            guard_sha256=_sha(guard),
            decorator_module="transformers.utils.generic",
            decorator_sha256=DECORATOR,
        ),
        evidence=dict(
            commit=commit, evidence_sha256=evidence_sha256, experiment_id=None, branch=None
        ),
        payload={k: _sha(v) for k, v in files.items()},
    )
    treatment = manifest["treatment"]
    treatment.update(switch=SWITCH, entrypoint="patch:activate", scope="explicit-model-context")
    for role in ("launcher", "loader", "patch"):
        treatment[role + "_sha256"] = manifest["payload"][treatment[role + "_file"]]
    manifest["activation"].update(marker_prefix="MST_PREFILL_ACTIVE", required_roles=["cpu-worker"])
    manifest["rollback"].update(
        disable_command=SWITCH + "=0",
        uninstall_command="leave the context, remove the package path and restart a native worker",
    )
    files["MANIFEST.json"] = _json(manifest)
    return files


def build(folder, *, evidence_sha256, commit):
    """Write a new version directory only. Never replace an earlier delivery."""
    root = gdn._folder(folder)
    files = _render(evidence_sha256, commit)
    root.mkdir(parents=True, exist_ok=False)
    patch._write(root / NAME, files)
    with (root / (NAME + ".zip")).open("xb") as stream:
        stream.write(patch._zip(files))
    return verify(root, evidence_sha256=evidence_sha256, commit=commit)


def _checked(folder, evidence_sha256, commit):
    root = gdn._folder(folder)
    files = _render(evidence_sha256, commit)
    archive = NAME + ".zip"
    _check(
        root.is_dir() and {p.name for p in root.iterdir()} == {NAME, archive},
        "unexpected prefill delivery contents",
    )
    patch._compare(root / NAME, files)
    data = _read(root / archive)
    _check(data == patch._zip(files), "prefill archive differs from trusted rebuild")
    checks = patch._static(root / NAME)
    _check(
        set(checks) == {"skill", "repository"}
        and all(
            not check["static_identity_valid"] and "image_digest" in check["error"]
            for check in checks.values()
        ),
        "expected the official image gate to remain closed",
    )
    report = dict(
        schema="switch-prefill-delivery/v1",
        kind=KIND,
        status="partial-component",
        version=VERSION,
        package=NAME,
        archive=archive,
        archive_sha256=_sha(data),
        manifest_sha256=_sha(files["MANIFEST.json"]),
        patch_sha256=_sha(files["patch.py"]),
        kernel_sha256=_sha(files["kernel.py"]),
        source_sha256=gdn.norm.SOURCE,
        evidence_sha256=evidence_sha256,
        commit=commit,
        validators=checks,
        backend="cpu",
        npu_candidate=False,
        device_compiled=False,
        deployment_permitted=False,
    )
    return report, data, files


def verify(folder, *, evidence_sha256, commit):
    """Do not execute the submitted package, import a model or install a hook."""
    return _checked(folder, evidence_sha256, commit)[0]


@contextmanager
def applied(folder, model, *, evidence_sha256, commit):
    """Load only a private extraction of the independently rebuilt ZIP snapshot."""
    _, data, files = _checked(folder, evidence_sha256, commit)
    with tempfile.TemporaryDirectory() as work:
        root = Path(work) / NAME
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            archive.extractall(work)
        patch._compare(root, files)
        loader = root / "sitecustomize.py"
        scope = {"__name__": "mst_gdn_prefill_loader", "__file__": str(loader)}
        exec(compile(files[loader.name], str(loader), "exec", dont_inherit=True), scope)
        with scope["applied"](model) as stats:
            yield stats
