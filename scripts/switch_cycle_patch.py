"""Scoped, instance-only CPU execution patch. Importing the package has no side effects."""

from contextlib import contextmanager
import hashlib
import inspect
import json
from pathlib import Path


def _check(condition):
    if not condition:
        raise ValueError("CPU patch identity, activation or rollback mismatch")


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def _pin(value):
    return _hash(json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode())


def _source():
    if Path(__file__).is_file():
        return Path(__file__).read_bytes().replace(b"\r\n", b"\n")
    return __loader__.get_data(__file__).replace(b"\r\n", b"\n")


def manifest(model, config):
    return dict(
        name="switch_cpu_projection",
        schema="switch-cpu-monkeypatch/v1",
        enabled=False,
        npu_candidate=False,
        deployment_permitted=False,
        module=type(model).__module__,
        backend_sha256=_hash(
            Path(inspect.getfile(type(model))).read_bytes().replace(b"\r\n", b"\n")
        ),
        code_sha256=_hash(_source()),
        metadata_sha256=_pin(model.metadata),
        weights_sha256=model.metadata["weights_sha256"],
        config=config.copy(),
    )


@contextmanager
def apply(model, spec, *, expected=None, enabled=False):
    """Use only on an exclusively owned runner in a single CPU worker."""
    _check(type(enabled) is bool)
    proof = dict(enabled=enabled, calls=0, rollback=False, manifest_sha256=_pin(spec))
    if not enabled:
        yield proof
        return
    import torch

    cfg = spec["config"]
    _check(
        str(torch.__version__).endswith("+cpu")
        and expected == proof["manifest_sha256"] == _pin(manifest(model, cfg))
        and set(cfg) == {"optimized", "threads"}
        and type(cfg["optimized"]) is bool
        and type(cfg["threads"]) is int
        and cfg["threads"] > 0
        and "forward" not in vars(model)
    )
    original = model.forward
    threads = torch.get_num_threads()

    def wrapped(*args, **kwargs):
        _check(model.forward is wrapped and torch.get_num_threads() == cfg["threads"])
        kwargs["optimized"] = cfg["optimized"]
        result = original(*args, **kwargs)
        proof["calls"] += 1
        return result

    try:
        if cfg["threads"] != threads:
            torch.set_num_threads(cfg["threads"])
        model.forward = wrapped
        yield proof
        _check(
            model.forward is wrapped
            and proof["calls"] > 0
            and _pin(manifest(model, cfg)) == expected
        )
    finally:
        if vars(model).get("forward") is wrapped:
            del model.forward
        if torch.get_num_threads() != threads:
            torch.set_num_threads(threads)
        proof["rollback"] = model.forward == original and torch.get_num_threads() == threads
        _check(proof["rollback"])


def archive(spec):
    """Use the maintainer's deterministic ZIP format. No model or benchmark content."""
    from switch_patch import _zip

    _check(spec["code_sha256"] == _hash(_source()) and spec["name"] == "switch_cpu_projection")
    return _zip(
        {
            "__init__.py": _source(),
            "MANIFEST.json": json.dumps(spec, sort_keys=True, indent=2).encode(),
            "README.md": b"Disabled by default. CPU only. Verify the archive and external manifest digest. Use apply(model, spec, expected=pin, enabled=True) as a context manager. Exit and restart without the archive to roll back. Never install globally.\n",
        }
    )


def exercise(runner, row, suite):
    """Independently verify activation on labelled prompts and generation after removal."""
    import torch

    config = row["tuning"]["selected"]
    threads = row["context"]["threads"]
    torch.set_num_threads(threads)
    runner.optimized = False
    spec = manifest(runner.model, config)
    with apply(runner.model, spec, expected=_pin(spec), enabled=True) as proof:
        candidate, stops = runner.acquire("new_optimized", suite)
    baseline, restored = runner.acquire("new_native", suite)
    return dict(
        answer=candidate,
        stops=stops,
        baseline=baseline,
        restored=restored,
        manifest=spec,
        proof=proof,
        archive_sha256=_hash(archive(spec)),
    )


def check(row):
    """Compare the release oracle against the pre-change baseline without rerunning weights."""
    import switch_auto_quality as quality

    item = row["confirmation"]
    spec = item["manifest"]
    proof = item["proof"]
    metadata = {
        k: v
        for k, v in row["models"]["target"].items()
        if k not in ("generations", "prefill_calls", "decode_calls")
    }
    ctx = row["context"]
    script = "auto_native" if ctx["backend"] == "native" else "auto_stream"
    _check(
        spec["module"] == "switch_" + script
        and spec["backend_sha256"] == ctx["scripts"][script]
        and spec["metadata_sha256"] == _pin(metadata)
        and spec["weights_sha256"] == row["jobs"]["arms"]["new_optimized"]["model_sha256"]
        and _pin(spec["config"]) == _pin(row["tuning"]["selected"])
        and spec["enabled"] is False
        and spec["npu_candidate"] is False
        and spec["deployment_permitted"] is False
        and spec["schema"] == "switch-cpu-monkeypatch/v1"
        and proof["manifest_sha256"] == _pin(spec)
        and proof["enabled"] is True
        and type(proof["calls"]) is int
        and proof["calls"] > 0
        and proof["rollback"] is True
        and item["archive_sha256"] == _hash(archive(spec))
    )
    result = quality.compare(dict(row["answers"], new_optimized=item["answer"]))
    return (
        result["passed"]
        and _pin(item["baseline"]) == _pin(row["answers"]["new_native"])
        and all(_pin(item[k]) == _pin(row["stops"]["new_native"]) for k in ("stops", "restored"))
    )
