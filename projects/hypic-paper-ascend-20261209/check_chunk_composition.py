"""Check split warm summaries against independent tokenwise FP64 recurrence."""

import json

import torch

from vllm_hypic_gdn import GDNProvenance, build_gdn_capsule


def reference_chunk(**packet):
    keys, values = packet["k"].double(), packet["v"].double()
    keys = keys * torch.rsqrt(keys.square().sum(-1, keepdim=True) + 1e-6)
    keys = keys.repeat_interleave(values.shape[2] // keys.shape[2], dim=2)
    state = packet["initial_state"].double().clone()
    for i in range(keys.shape[1]):
        key = keys[:, i].unsqueeze(-1)
        state = packet["g"][:, i].double().exp()[..., None, None] * state
        delta = values[:, i].unsqueeze(-2) - key.transpose(-1, -2) @ state
        state = state + packet["beta"][:, i].double()[..., None, None] * (key @ delta)
    return torch.zeros_like(packet["v"]), state.float()


def main():
    torch.manual_seed(47)
    rows, key_heads, value_heads, width, split = 37, 2, 4, 8, 24
    q, k = (torch.randn(1, rows, key_heads, width).bfloat16() for _ in range(2))
    v = torch.randn(1, rows, value_heads, width).bfloat16()
    g = -torch.rand(1, rows, value_heads) * 0.1
    beta = torch.rand(1, rows, value_heads)
    packed = 2 * key_heads * width + value_heads * width
    raw = torch.randn(rows, packed).bfloat16()
    provenance = GDNProvenance("a" * 64, "b" * 64, "layer.0", 0, rows, 8)
    args = q, k, v, g, beta
    whole = build_gdn_capsule(reference_chunk, *args, raw[-3:], provenance)
    left = build_gdn_capsule(reference_chunk, *(t[:, :split] for t in args),
                             raw[split - 3:split], provenance)
    composed = build_gdn_capsule(reference_chunk, *(t[:, split:] for t in args), raw[-3:], provenance,
                                 segment_offset=split, previous=left)
    incoming = torch.randn(1, value_heads, width, width)
    actual = composed.transition @ incoming + composed.zero_end
    _, expected = reference_chunk(**dict(zip(("q", "k", "v", "g", "beta"),
                                              (t[:, 8:] for t in args))), initial_state=incoming)
    relative = float((actual - expected).norm() / expected.norm())
    assert relative < 2e-6
    assert torch.allclose(whole.transition, composed.transition, rtol=2e-5, atol=1e-7)
    assert torch.equal(composed.conv_tail, raw[-3:])
    print(json.dumps({"rows": rows, "split": split, "seam": 8,
                      "fp64_recurrence_relative_error": relative}))


if __name__ == "__main__":
    main()

