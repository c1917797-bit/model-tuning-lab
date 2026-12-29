"""Reversible CPU diagnostic control for the reviewed GDN chunk dispatch."""

from contextlib import contextmanager
import io
import json
from pathlib import Path
import tempfile
import zipfile

import switch_gdn_delivery as delivery
import switch_patch as patch
from switch_codegen import _check, _json, _read, _sha


KIND = "placebo"
NAME = "mst-switch-gdn-placebo-1.0.0"
SWITCH = delivery.SWITCH
# Pin the reviewed, LF-normalized runtime payload, independent of the new
# control's commit and evidence. A new source revision needs a fresh review.
CHUNK = {
    "kernel.py": "188080695bf461256383bbb2b17bcde29a2f4fe1640ad7d87f526794c4f81ecd",
    "patch.py": "8d2db0d87f58306cd817d7233b173de443a8d9a1ae72b20f47e232502c89388b",
    "sitecustomize.py": "a97053c438cd3fc6e2ab02e6bcf3a53b0b776e3eb0178f4713a10428be7f9d51",
    "run_with_patch.sh": "689608eec0c887f3aa4b277f4908fb38bc8a8b6b6f7e66f5c16885f3a46215e4",
}
CONTROL_SHA256 = "2798db8378a692b78209fb13b281883c2f39fcecbf572fcdf244a658cb24389f"


def _full_rows(source):
    line = b"    return range(start, n if (start, stop) == (1, CHUNK) else stop)\n"
    _check(
        _sha(source) == CHUNK["kernel.py"] and source.count(line) == 1,
        "unreviewed or ambiguous chunk kernel",
    )
    control = source.replace(line, b"    return range(start, stop)\n", 1)
    _check(_sha(control) == CONTROL_SHA256, "unexpected GDN control edit")
    return control


def _render(evidence_sha256, commit):
    # Work on an independent, newly rendered set. Never register another entry
    # with the candidate dispatcher or modify its module or template globals.
    files = delivery._render("chunk", evidence_sha256, commit)
    manifest = json.loads(files.pop("MANIFEST.json"))
    _check(
        {name: _sha(data) for name, data in files.items()} == CHUNK == manifest["payload"]
        and manifest["name"] == "mst-switch-gdn-chunk-1.0.0",
        "unexpected source package for GDN control",
    )
    files["kernel.py"] = _full_rows(files["kernel.py"])
    source = manifest["source_contract"]
    files["patch.py"] = patch._template(
        "patch.py",
        templates=delivery.TEMPLATES,
        KIND=KIND,
        ENTRY=source["live_method"],
        KERNEL_HASH=CONTROL_SHA256,
        MODULE=source["live_module"],
        SOURCE=source["source_sha256"],
        HF=source["transformers_version"],
        TORCH=source["framework_version"],
        SWITCH=SWITCH,
    )
    files["sitecustomize.py"] = patch._template(
        "sitecustomize.py",
        templates=delivery.TEMPLATES,
        KIND=KIND,
        PATCH_HASH=_sha(files["patch.py"]),
    )
    payload = {name: _sha(data) for name, data in files.items()}
    manifest.update(
        name=NAME,
        kind=KIND,
        payload=payload,
        diagnostic=dict(
            purpose="cpu-dispatch-control",
            source_kind="chunk",
            source_payload=CHUNK,
            change="_rows returns range(start, stop)",
        ),
    )
    manifest["treatment"].update(
        patch_sha256=payload["patch.py"], loader_sha256=payload["sitecustomize.py"]
    )
    files["MANIFEST.json"] = _json(manifest)
    return files


def build(folder, *, evidence_sha256, commit):
    """Rebuild the diagnostic control into a new directory, never over a candidate."""
    root = delivery._folder(folder)
    files = _render(evidence_sha256, commit)
    root.mkdir(parents=True, exist_ok=False)
    patch._write(root / NAME, files)
    with (root / (NAME + ".zip")).open("xb") as stream:
        stream.write(patch._zip(files))
    return verify(root, evidence_sha256=evidence_sha256, commit=commit)


def _checked(folder, evidence_sha256, commit):
    root = delivery._folder(folder)
    files = _render(evidence_sha256, commit)
    archive = NAME + ".zip"
    _check(
        root.is_dir() and {p.name for p in root.iterdir()} == {NAME, archive},
        "unexpected GDN control directory",
    )
    patch._compare(root / NAME, files)
    data = _read(root / archive)
    _check(data == patch._zip(files), "GDN control archive differs from trusted rebuild")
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
        schema="switch-gdn-delivery/v1",
        kind=KIND,
        status="partial-component",
        version=delivery.VERSION,
        package=NAME,
        archive=archive,
        archive_sha256=_sha(data),
        manifest_sha256=_sha(files["MANIFEST.json"]),
        patch_sha256=_sha(files["patch.py"]),
        kernel_sha256=CONTROL_SHA256,
        source_sha256=delivery.norm.SOURCE,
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
    """Static comparison only. Never import a model or execute a supplied member."""
    return _checked(folder, evidence_sha256, commit)[0]


@contextmanager
def applied(folder, model, *, evidence_sha256, commit):
    """Use the verified ZIP snapshot, with the original instance and rollback guards."""
    _, data, files = _checked(folder, evidence_sha256, commit)
    with tempfile.TemporaryDirectory() as work:
        root = Path(work) / NAME
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            archive.extractall(work)
        patch._compare(root, files)
        loader = root / "sitecustomize.py"
        scope = {"__name__": "mst_gdn_placebo_loader", "__file__": str(loader)}
        exec(compile(files[loader.name], str(loader), "exec", dont_inherit=True), scope)
        with scope["applied"](model) as stats:
            yield stats
