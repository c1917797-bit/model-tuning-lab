"""Numerical CPU check of topology-specific tensor, request and layer slicing.

Logical partitions run serially in one process. No distributed backend, model
checkpoint, profiler or device discovery is involved.
"""

import hashlib
import json

import torch
import torch.nn.functional as F


_LENGTHS = (1, 3, 7, 8, 9, 13, 16, 17, 31)
_BLOCK = 8
_LAYERS = 8
_HIDDEN = 8
_INTERMEDIATE = 64
_TOL = 1e-11


def _fixture():
    # Distinct signed values by item, projection and layer. No process RNG.
    def values(rows, cols, offset, scale):
        x = torch.arange(rows * cols, device="cpu", dtype=torch.int64).view(rows, cols)
        return (((x + offset) * (x + 7) + offset) % 97 - 48).double() / scale

    requests = [values(n, _HIDDEN, 3 * i + 1, 48) for i, n in enumerate(_LENGTHS)]
    layers = [
        (
            values(_HIDDEN, _INTERMEDIATE, 7 * i + 1, 256),
            values(_HIDDEN, _INTERMEDIATE, 7 * i + 2, 256),
            values(_INTERMEDIATE, _HIDDEN, 7 * i + 3, 512),
        )
        for i in range(_LAYERS)
    ]
    return requests, layers


def _reference(requests, layers):
    """Unsharded and unchunked, all requests in original order."""
    x = torch.cat(requests)
    for gate, up, down in layers:
        x = x + (F.silu(x @ gate) * (x @ up)) @ down
    return x


def _row_sum(parts):
    return torch.stack(parts, dim=0).sum(dim=0)


def _partitioned(requests, layers, tp, dp, pp):
    # Column-parallel gate/up and the matching row-parallel down projection.
    shards = [
        list(zip(gate.chunk(tp, 1), up.chunk(tp, 1), down.chunk(tp, 0)))
        for gate, up, down in layers
    ]
    stride = len(layers) // pp
    stages = [shards[i : i + stride] for i in range(0, len(shards), stride)]
    restored = [None] * len(requests)
    per_replica = []
    chunks = tails = reductions = handoffs = 0
    for replica in range(dp):
        assigned = range(replica, len(requests), dp)
        per_replica.append(len(assigned))
        for request_id in assigned:
            parts = []
            for block in requests[request_id].split(_BLOCK):
                chunks += 1
                tails += int(len(block) < _BLOCK)
                x = block
                for stage_id, stage in enumerate(stages):
                    if stage_id:
                        x = x.clone()  # explicit, local stage boundary
                        handoffs += 1
                    for layer in stage:
                        local = [(F.silu(x @ gate) * (x @ up)) @ down for gate, up, down in layer]
                        x = x + _row_sum(local)
                        reductions += int(tp > 1)
                parts.append(x)
            restored[request_id] = torch.cat(parts)
    return torch.cat(restored), dict(
        requests_per_replica=per_replica,
        chunks=chunks,
        tail_chunks=tails,
        row_sums=reductions,
        stage_handoffs=handoffs,
        layers_per_stage=stride,
    )


@torch.no_grad()
def check(space: dict) -> dict:
    """Validate each distinct bounded (tp, dp, pp) in enumerate_space(...)."""
    configs = space.get("candidates")
    if not isinstance(configs, list) or len(configs) > 128:
        raise ValueError("expected at most 128 candidate configurations")
    layouts = set()
    for cfg in configs:
        if not isinstance(cfg, dict):
            raise ValueError("invalid candidate")
        dims = tuple(cfg.get(k) for k in ("tp", "dp", "pp"))
        if not all(type(d) is int and 1 <= d < 2**31 for d in dims):
            raise ValueError("invalid topology dimensions")
        layouts.add(dims)
    requests, layers = _fixture()
    reference = _reference(requests, layers)
    reference_sha = hashlib.sha256(
        json.dumps(reference.tolist(), allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()
    results, skipped = [], []
    for tp, dp, pp in sorted(layouts):
        spec = dict(tp=tp, dp=dp, pp=pp)
        if tp > 8 or dp > 8 or pp > _LAYERS or tp * dp * pp > 16:
            skipped.append(dict(spec, reason="cpu_fixture_budget"))
            continue
        if _INTERMEDIATE % tp or _LAYERS % pp:
            skipped.append(dict(spec, reason="cpu_fixture_indivisible"))
            continue
        actual, stats = _partitioned(requests, layers, tp, dp, pp)
        if (
            reference.shape != actual.shape
            or not torch.isfinite(actual).all()
            or not torch.allclose(actual, reference, rtol=_TOL, atol=_TOL)
        ):
            raise ValueError(f"CPU shard output mismatch for TP{tp}/DP{dp}/PP{pp}")
        results.append(dict(spec, **stats, max_abs=float((actual - reference).abs().max())))
    return dict(
        schema="switch-shards/v1",
        scope="cpu_partition_math_only",
        checked=len(results),
        skipped=skipped,
        layouts=results,
        dtype="float64",
        request_lengths=list(_LENGTHS),
        chunk_size=_BLOCK,
        layers=_LAYERS,
        hidden=_HIDDEN,
        intermediate=_INTERMEDIATE,
        rtol=_TOL,
        atol=_TOL,
        reference_sha256=reference_sha,
        max_abs=max((row["max_abs"] for row in results), default=None),
        device_requested=False,
        deployment_permitted=False,
    )
