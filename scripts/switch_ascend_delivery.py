"""Build or verify the disabled worker-only instrumentation for trusted Ascend hosts."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

VERSION = "1.5.0"
NAME = "mst-ascend-observers-" + VERSION
ROOT = Path(__file__).resolve().parent
MODULES = (
    "switch_ascend_probe_worker.py",
    "switch_ascend_profile_worker.py",
    "switch_ascend_trace_worker.py",
    "switch_ascend_trace_merge.py",
    "switch_ascend_trace_reader.py",
    "switch_ascend_trace_rpc.py",
    "switch_ascend_trace_binding.py",
    "switch_profile_chunks.py",
)
README = b"""# Ascend worker instrumentation

This source package is disabled by default. Import never attaches a probe.
Review the archive hash and MANIFEST.json against the trusted controller checkout.
Use the isolated scripts directory for this approved engine only. Never copy
files into framework or system paths. Do not mix the profiling and timing probes.

Only the authorized controller can request worker RPC activation. The timing
probe attaches before measurement. The profiling probe installs on a separate
private runner and collects raw exports under the assigned rank directory.
The logical-state observer is installed on a separate authorized eager session
with its own input contract and a trusted logical cache reader. It must not be
attached to benchmark, screening, or quality workers.
The TP protocol requires the reviewed V1 0.30.0 sources, an isolated TP CPU
group, one uncached text request and one controller per exclusive allocation.
Stop the state observer before releasing any active upstream binding checks.
Quality runs use independent rank inspection. Any separately approved
candidate patch is restricted to the optimized arm and must be disabled
and verified before engine shutdown. This archive contains no candidate.
Verify per-rank activation, scheduler identity, matching samples and exit records.
Every worker must report the reviewed long-prefill threshold, or zero when disabled.
Check the full graph mode, KV bytes, Mamba cache policy and effective scheduler budget.
Multi-step capture requires a common schedule and actual verified per-slot offsets.
Release each probe, check that original methods and flags have been restored,
and shut down the private engine. On failure retain evidence, verify release
and restart without the archive. A new process alone does not prove rollback.

No model, runtime optimization, service approval or accelerator result is included.
The package does not start a host, modify an image, or authorize any execution.
"""


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _path(value):
    path = Path(value).absolute()
    _require(path.resolve() == path and not path.is_symlink(), "linked delivery path")
    return path


def _sources(scripts):
    folder = _path(scripts)
    files = {}
    for name in MODULES:
        path = _path(folder / name)
        _require(path.is_file() and 0 < path.stat().st_size <= 2**20, "invalid worker source")
        files["scripts/" + name] = path.read_bytes()
    return files


def _contents():
    files = _sources(ROOT)
    files["README.md"] = README
    images = json.loads((ROOT.parent / "configs/switch_ascend_images.json").read_bytes())
    manifest = dict(
        schema="switch-ascend-observers/v1",
        version=VERSION,
        name=NAME,
        enabled=False,
        deployment_permitted=False,
        evidence_scope="unvalidated_instrumentation",
        targets={
            k: dict(versions=row["versions"], sources=row["sources"]) for k, row in images.items()
        },
        controllers=dict(
            paged_state=dict(
                module="switch_ascend_trace_rpc",
                entry="dispatch",
                start="install",
                step="sample",
                stop="release",
                recovery="abort",
                release="0.30.0",
            ),
            upstream_binding=dict(
                module="switch_ascend_trace_binding",
                entry="dispatch",
                start="install",
                stop="release",
                recovery="abort",
                release="0.30.0",
            ),
            state=dict(
                module="switch_ascend_trace_worker",
                entry="Observer",
                start="install",
                stop="release",
                recovery="release",
            ),
            timing=dict(
                module="switch_ascend_probe_worker",
                entry="dispatch",
                start="attach",
                stop="release",
                recovery="abort",
            ),
            profiling=dict(
                module="switch_ascend_profile_worker",
                entry="dispatch",
                start="install",
                stop="release",
                recovery="cleanup",
            ),
            quality=dict(
                module="switch_ascend_probe_worker",
                entry="inspect_rank",
                start="enable",
                stop="disable",
            ),
        ),
        files={name: sha256(value).hexdigest() for name, value in files.items()},
    )
    files["MANIFEST.json"] = json.dumps(
        manifest, sort_keys=True, indent=2, allow_nan=False
    ).encode()
    return files


def build():
    """Deterministic bytes. The separately approved archive digest is always required on use."""
    from switch_patch import _zip

    return _zip(_contents())


def verify(archive, *, expected_sha256, scripts=None):
    """Match the external approval, trusted rebuild and optional unpacked worker sources."""
    from switch_patch import _zip

    files = _contents()
    known = _zip(files)
    if type(archive) is bytes:
        data = archive
    else:
        path = _path(archive)
        _require(path.is_file() and path.stat().st_size == len(known), "invalid archive size")
        data = path.read_bytes()
    actual = sha256(data).hexdigest()
    _require(
        actual == expected_sha256 and data == known,
        "archive differs from approved digest or exact checkout rebuild",
    )
    if scripts is not None:
        _require(all(files[k] == v for k, v in _sources(scripts).items()), "installed worker drift")
    raw = files["MANIFEST.json"]
    manifest = json.loads(raw)
    return dict(
        archive_sha256=actual,
        manifest_sha256=sha256(raw).hexdigest(),
        name=NAME,
        version=VERSION,
        files=manifest["files"],
        enabled=False,
        deployment_permitted=False,
        installed_checked=scripts is not None,
    )


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--verify", type=Path)
    cli.add_argument("--sha256")
    cli.add_argument("--scripts", type=Path)
    args = cli.parse_args(argv)
    if args.out:
        if args.sha256 or args.scripts:
            cli.error("use --verify for an independent digest or installed tree")
        out = _path(args.out)
        data = build()
        out.mkdir(mode=0o700, parents=True, exist_ok=False)
        dest = out / (NAME + ".zip")
        with dest.open("xb") as f:
            f.write(data)
        report = verify(dest, expected_sha256=sha256(data).hexdigest())
        report.update(action="built", archive=dest.name)
    else:
        if not args.sha256:
            cli.error("--verify requires an independent --sha256")
        report = verify(args.verify, expected_sha256=args.sha256, scripts=args.scripts)
        report.update(action="verified")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
