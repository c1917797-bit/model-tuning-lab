"""Tensor boundary for the Qwen/Ascend GDN adapter, with no worker patch."""

import torch


def build_segment(keys, values, log_decays, beta):
    """Build FP32 summaries from normalized post-Conv K and expanded value heads.

    Shapes are [tokens, heads, Dk], [tokens, heads, Dv], and two [tokens, heads]
    tensors. Upstream must apply the deployed kernel's exact K normalization and
    head mapping before calling. The leading seam rows are excluded by caller.
    """
    if (keys.ndim != 3 or values.ndim != 3 or not keys.shape[0]
            or values.shape[:2] != keys.shape[:2]
            or log_decays.shape != keys.shape[:2] or beta.shape != keys.shape[:2]):
        raise ValueError("invalid post-convolution GDN segment geometry")
    keys, values, log_decays, beta = (tensor.float() for tensor in (keys, values, log_decays, beta))
    _, heads, key_width = keys.shape
    transition = torch.eye(key_width, device=keys.device).expand(heads, -1, -1)
    zero_end = keys.new_zeros((heads, key_width, values.shape[-1]))
    for key, value, log_decay, gate in zip(keys, values, log_decays, beta):
        column = key.unsqueeze(-1)
        row = column.transpose(-2, -1)
        decay = log_decay.exp()[:, None, None]
        gate = gate[:, None, None]
        transition = decay * (transition - gate * (column @ (row @ transition)))
        zero_end = decay * zero_end
        zero_end = zero_end + gate * (column @ (value.unsqueeze(-2) - row @ zero_end))
    return transition, zero_end


def compose_native_state(native_prefix, transition, zero_end):
    """Compose into a private [heads, Dv, Dk] result without mutating its slot."""
    incoming = native_prefix.transpose(-2, -1).float()
    if incoming.shape != zero_end.shape or transition.shape != (
        incoming.shape[0], incoming.shape[1], incoming.shape[1]
    ):
        raise ValueError("incompatible Ascend state and HYPIC summary geometry")
    return (transition @ incoming + zero_end).transpose(-2, -1).contiguous().to(native_prefix.dtype)


def tensor_canary(device):
    """Match the historical TP4 value-head shape and compare with FP64 replay."""
    generator = torch.Generator().manual_seed(7)
    keys = torch.nn.functional.normalize(torch.randn(9, 12, 128, generator=generator, dtype=torch.float64), dim=-1)
    values = torch.randn(9, 12, 128, generator=generator, dtype=torch.float64)
    log_decays = -0.02 * torch.rand(9, 12, generator=generator, dtype=torch.float64)
    beta = torch.rand(9, 12, generator=generator, dtype=torch.float64)
    native_prefix = torch.randn(12, 128, 128, generator=generator, dtype=torch.float64)
    expected = native_prefix.transpose(-2, -1)
    eye = torch.eye(128, dtype=torch.float64)
    for key, value, log_decay, gate in zip(keys, values, log_decays, beta):
        outer_kk = torch.einsum("hi,hj->hij", key, key)
        outer_kv = torch.einsum("hi,hj->hij", key, value)
        dense_factor = log_decay.exp()[:, None, None] * (eye - gate[:, None, None] * outer_kk)
        expected = dense_factor @ expected + gate[:, None, None] * outer_kv
    packet = tuple(t.to(device=device, dtype=torch.float32) for t in (keys, values, log_decays, beta))
    prefix = native_prefix.to(device=device, dtype=torch.float32)
    snapshot = prefix.clone()
    actual = compose_native_state(prefix, *build_segment(*packet))
    error = ((actual.cpu().double().transpose(-2, -1) - expected).norm() / expected.norm()).item()
    assert error < 2e-5 and torch.equal(snapshot, prefix)
    return {"shape": list(actual.shape), "fp64_relative_error": error}

