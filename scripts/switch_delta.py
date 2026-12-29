"""Emit a bounded Triton Ascend delta step. Verify existing CPU recurrences via float64."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from switch_cpu import step, addcmul_step
from switch_trial import require, script_id

SEED, STEPS = 3129, 12
ATOL, RTOL = 2.0e-6, 1.0e-5


def _check_shapes(args, batch, width):
    vector = (batch, width)
    shapes = [(batch, width, width), vector, vector, vector, (batch, 1, 1), (batch, 1)]
    require(len(args) == 6, "six arguments required")
    for x, shape in zip(args, shapes):
        require(
            x.device.type == "cpu"
            and x.dtype == torch.float32
            and tuple(x.shape) == shape
            and x.layout == torch.strided
            and not x.is_neg()
            and x.is_contiguous()
            and not x.requires_grad,
            "wrong CPU tensor contract",
        )
        require(bool(torch.isfinite(x).all()), "nonfinite delta input")


def _oracle(state, args):
    """NumPy float64 recurrence. Per-axis sums, independent from torch.bmm/addcmul."""
    q, k, v, decay, beta = [x.numpy().astype(np.float64) for x in args]
    prior = state * decay
    projected = np.einsum("bi,bij->bj", k, prior)
    residual = beta * (v - projected)
    new = prior + np.einsum("bi,bj->bij", k, residual)
    return new, np.einsum("bi,bij->bj", q, new)


def _error(actual, expected):
    require(
        actual.device.type == "cpu"
        and actual.dtype == torch.float32
        and tuple(actual.shape) == expected.shape,
        "delta output contract drift",
    )
    value = actual.numpy()
    require(
        np.isfinite(value).all()
        and np.isfinite(expected).all()
        and np.allclose(value, expected, atol=ATOL, rtol=RTOL),
        "delta result mismatch",
    )
    return float(np.max(np.abs(value - expected)))


def _verify(batch, width):
    generator = torch.Generator(device="cpu").manual_seed(SEED)

    def rand(*shape):
        return torch.randn(*shape, generator=generator, device="cpu", dtype=torch.float32)

    compiled = {f.__name__: torch.jit.script(f) for f in (step, addcmul_step)}
    results = {name: dict(max_state_abs=0.0, max_output_abs=0.0, checks=0) for name in compiled}
    for initial in (
        torch.zeros((batch, width, width), dtype=torch.float32, device="cpu"),
        rand(batch, width, width) * 0.1,
    ):
        reference = initial.numpy().astype(np.float64)
        states = {name: initial.clone() for name in compiled}
        for i in range(STEPS):
            q = rand(batch, width) / width**0.5
            k = torch.nn.functional.normalize(rand(batch, width), dim=1)
            v = rand(batch, width)
            decay, beta = rand(batch, 1, 1).sigmoid(), rand(batch, 1).sigmoid()
            if i == 0:
                decay.fill_(1)
                beta.zero_()
            if i == 2:
                decay.zero_()
                beta.fill_(1)
            if i == 4:
                k.zero_()
            args = (q, k, v, decay, beta)
            reference, expected = _oracle(reference, args)
            for name, fn in compiled.items():
                previous = states[name]
                _check_shapes((previous, *args), batch, width)
                snapshot = previous.clone()
                states[name], output = fn(previous, *args)
                require(torch.equal(previous, snapshot), "input state mutated")
                row = results[name]
                state_diff = _error(states[name], reference)
                output_diff = _error(output, expected)
                row["max_state_abs"] = max(row["max_state_abs"], state_diff)
                row["max_output_abs"] = max(row["max_output_abs"], output_diff)
                row["checks"] += 1
    for actual, expected_value in [(states["step"], reference), (output, expected)]:
        wrong = actual.clone()
        wrong.flatten()[0] += 1
        try:
            _error(wrong, expected_value)
        except ValueError:
            continue
        raise ValueError("corruption accepted")
    return results


def generate_verify(out: Path, batch=16, width=8):
    """CPU checks compile two implementations. The NPU artifact is source only."""
    require(
        type(batch) is int and 1 <= batch <= 64 and type(width) is int and 1 <= width <= 64,
        "unsupported batch or delta width",
    )
    root = Path(out)
    root.mkdir(exist_ok=False)
    block = max(8, 1 << (width - 1).bit_length())
    template = Path(__file__).with_name("switch_gate_templates") / "delta.py.in"
    code = template.read_text(encoding="utf-8-sig")
    for marker, number in (("BATCH", batch), ("WIDTH", width), ("BLOCK", block)):
        code = code.replace("@" + marker + "@", str(number))
    compile(code, "delta_kernel.py", "exec", dont_inherit=True)
    with (root / "delta_kernel.py").open("xb") as file:
        file.write(code.encode())
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        results = _verify(batch, width)
    finally:
        torch.set_num_threads(previous)
    report = dict(
        schema="switch-delta/v1",
        scope="FP32 single gated delta update",
        batch=batch,
        width=width,
        block=block,
        steps=STEPS,
        seed=SEED,
        cpu_compiler="torch.jit.script",
        cpu_source_sha256=script_id("switch_cpu.py"),
        verifier_sha256=script_id("switch_delta.py"),
        torch=str(torch.__version__),
        numpy=str(np.__version__),
        initial_states=["zero", "nonzero"],
        oracle="numpy float64 recurrence",
        atol=ATOL,
        rtol=RTOL,
        results=results,
        kernel_sha256=hashlib.sha256(code.encode()).hexdigest(),
        intentional_corruption_rejected=True,
        device_compiled=False,
        device_requested=False,
        deployment_permitted=False,
    )
    with (root / "manifest.json").open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--batch", type=int, default=16)
    cli.add_argument("--width", type=int, default=8)
    print(json.dumps(generate_verify(**vars(cli.parse_args())), indent=2))
