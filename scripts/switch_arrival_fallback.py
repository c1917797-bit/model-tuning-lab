"""Replay observed off-shape calls against the pinned, single-shape CPU delivery."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def _sizes(shapes):
    if not (
        type(shapes) is list
        and 1 <= len(shapes) <= 31
        and all(
            type(s) is list
            and len(s) == 2
            and all(type(d) is int for d in s)
            and 1 <= s[0] <= 4096
            and s[0] != 16
            and s[1] == 64
            for s in shapes
        )
        and len({s[0] for s in shapes}) == len(shapes)
    ):
        raise ValueError("need distinct off-shape CPU gates [n,64], 1 <= n <= 4096")
    return sorted(s[0] for s in shapes)


def _exercise(sizes):
    # sitecustomize in the regenerated example already imported and patched the fixture.
    patch = sys.modules["mst_switch_patch"]
    block = sys.modules["mst_gate_fixture"].GatedBlock
    torch = sys.modules["torch"]
    torch.set_num_threads(1)
    torch.random.default_generator.manual_seed(701)
    original = block.forward.__wrapped__
    native_calls = []

    def observe(frame, event, arg):
        # The launcher emits its fallback marker only once, regardless of call count.
        if event == "call" and frame.f_code is original.__code__:
            native_calls.append(list(frame.f_locals["x"].shape))

    with torch.inference_mode(), torch.device("cpu"):
        model = block().float().eval()
        inputs = [torch.randn(n, 8, dtype=torch.float32) for n in [16, *sizes, 16]]
        expected = [original(model, x) for x in inputs]
        previous = sys.getprofile()
        try:
            sys.setprofile(observe)
            outputs = [model(x) for x in inputs]
        finally:
            sys.setprofile(previous)
        if native_calls != [[n, 8] for n in sizes]:
            raise ValueError("off-shape call did not enter the original forward exactly once")
        for x, output, ref in zip(inputs, outputs, expected):
            if x.shape[0] == 16:
                torch.testing.assert_close(output, ref, rtol=2e-6, atol=2e-6)
            elif not torch.equal(output, ref):
                raise ValueError("native fallback mismatch")
        if not patch.rollback() or block.forward is not original or patch.rollback():
            raise ValueError("rollback did not restore the original forward")
        if not all(torch.equal(model(x), ref) for x, ref in zip(inputs, expected)):
            raise ValueError("post-rollback native mismatch")
    print(json.dumps(dict(pid=os.getpid(), native_calls=native_calls)))


def check(delivery: Path, shapes: list[list[int]]) -> dict:
    """Validate the delivered bytes, then run only a clean regeneration in a fresh process."""
    import switch_patch as patch

    sizes = _sizes(shapes)
    if str(delivery).startswith(("//", "\\\\")):
        raise ValueError("local delivery required")
    root = Path(os.path.abspath(delivery))
    files = patch._render(None)
    patch._compare(root / patch.NAME, files)
    archive = patch._zip(files)
    if patch._read(root / (patch.NAME + ".zip")) != archive:
        raise ValueError("archive differs from trusted templates")
    with tempfile.TemporaryDirectory() as work:
        package = Path(work) / patch.NAME
        patch._write(package, files)
        env = {k: v for k, v in os.environ.items() if not k.upper().startswith("PYTHON")}
        env.update(
            PYTHONPATH=os.pathsep.join((str(package), str(package / "example"))),
            TORCH_DEVICE_BACKEND_AUTOLOAD="0",
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            HF_HUB_DISABLE_TELEMETRY="1",
        )
        env[patch.SWITCH] = "1"
        result = subprocess.run(
            [sys.executable, "-s", "-B", str(Path(__file__).resolve()), json.dumps(sizes)],
            cwd=package / "example",
            env=env,
            capture_output=True,
            text=True,
            timeout=90,
        )
    if result.returncode:
        raise ValueError("CPU fallback or rollback check failed")
    record = json.loads(result.stdout)
    events = [json.loads(s) for s in result.stderr.splitlines() if s.startswith("{")]
    names = [e["event"] for e in events]
    if not (
        names == ["MST_GATE_ACTIVE", "MST_GATE_HOT", "MST_GATE_FALLBACK", "MST_GATE_ROLLBACK"]
        and all(
            e["pid"] == record["pid"]
            and e["role"] == "cpu-worker"
            and e["manifest_sha256"] == patch._sha(files["MANIFEST.json"])
            and e["patch_sha256"] == patch._sha(files["patch.py"])
            and e["source_sha256"] == patch.SOURCE
            for e in events
        )
        and events[-1]["stats"] == {"cpu": 2, "npu": 0, "fallback": 0}
        and record["native_calls"] == [[n, 8] for n in sizes]
    ):
        raise ValueError("CPU gate fallback evidence mismatch")
    return dict(
        scope="pinned_cpu_gated_block",
        archive_sha256=patch._sha(archive),
        selected_shape=[16, 64],
        fallback_shapes=[[n, 64] for n in sizes],
        hits=events[-1]["stats"]["cpu"],
        fallbacks=len(record["native_calls"]),
        activated=True,
        selected_close=True,
        fallback_native_equal=True,
        post_rollback_native_equal=True,
        rollback=True,
        events=names,
        performance_evidence=False,
        deployment_permitted=False,
        device_requested=False,
    )


if __name__ == "__main__":
    _exercise(json.loads(sys.argv[1]))
