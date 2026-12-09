"""Verify long-span paged FIA causality and finite outputs on one admitted NPU."""

import json

import torch
import torch_npu

torch.npu.set_device(0)
torch_npu.npu.set_compile_mode(jit_compile=False)
import vllm_ascend.ops
from vllm_ascend.attention.attention_mask import AttentionMaskBuilder


gen = torch.Generator().manual_seed(7)
device = "npu:0"
length = 32768
qends = (1224, 14344)
kvends = (3272, 32768)
query = torch.randn(qends[-1], 6, 256, generator=gen).to(device, dtype=torch.bfloat16)
keys = torch.randn(256, 128, 1, 256, generator=gen).to(device, dtype=torch.bfloat16)
values = torch.randn(keys.shape, generator=gen).to(device, dtype=torch.bfloat16)
pages = torch.arange(256, dtype=torch.int32, device=device)[None].repeat(2, 1)
mask = AttentionMaskBuilder(torch.device(device)).get_splitfuse_attn_mask()


def attend(q, qs, kvs, table):
    return torch_npu.npu_fused_infer_attention_score(
        query=q.contiguous(), key=keys.flatten(2), value=values.flatten(2),
        atten_mask=mask, block_table=table.contiguous(), input_layout="TND",
        block_size=128, actual_seq_lengths=list(qs), actual_seq_lengths_kv=list(kvs),
        num_key_value_heads=1, num_heads=6, scale=256 ** -0.5, sparse_mode=3,
    )[0]


results = []
for name in ("packed", "separate"):
    if name == "packed":
        out = attend(query, qends, kvends, pages)
    else:
        rows = []
        cursor = 0
        for end, kv in zip(qends, kvends):
            rows.append(attend(query[cursor:end], (end - cursor,), (kv,), pages[:1]))
            cursor = end
        out = torch.cat(rows)
    torch.npu.synchronize()
    errors = []
    for row in (0, 1223, 1224, 14343):
        begin = 0 if row < 1224 else 1224
        logical = (3272 - 1224 + row) if row < 1224 else (32768 - 13120 + row - 1224)
        k = keys.flatten(0, 1)[:logical + 1, 0].float()
        v = values.flatten(0, 1)[:logical + 1, 0].float()
        score = query[row].float() @ k.T * (256 ** -0.5)
        reference = score.softmax(dim=-1) @ v
        errors.append(float((out[row].float() - reference).norm() / reference.norm()))
    results.append({"name": name, "nonfinite": int((~out.isfinite()).sum().item()), "relative_errors": errors})
print(json.dumps(results), flush=True)
assert all(row["nonfinite"] == 0 and max(row["relative_errors"]) < 0.02 for row in results)
