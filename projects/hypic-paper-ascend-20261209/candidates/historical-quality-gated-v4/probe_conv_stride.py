"""Reproduce the native Conv4 state-block stride contract with guard bytes."""

import json

import torch
import torch_npu

torch.npu.set_device(0)
torch_npu.npu.set_compile_mode(jit_compile=False)
import vllm_ascend.ops
from vllm_ascend.utils import enable_custom_op
from vllm_conv_cache import install_conv_stride_bridge


assert enable_custom_op()
device = "npu:0"
channels = 2560
stride = 524288
slot = 2
gen = torch.Generator().manual_seed(7)
raw = torch.randn(192, channels, generator=gen).to(device, dtype=torch.bfloat16)
weight = (0.1 * torch.randn(4, channels, generator=gen)).to(device, dtype=torch.bfloat16)
result = []
for bridge in (False, True):
    if bridge:
        install_conv_stride_bridge()
    backing = torch.full((4 * stride,), 17.0, device=device, dtype=torch.bfloat16)
    arena = backing.as_strided((4, 3, channels), (stride, channels, 1))
    arena.zero_()
    before = backing.clone()
    output = torch.empty_like(raw)
    torch.ops._C_ascend.npu_causal_conv1d_custom(
        output, raw, weight, conv_state=arena, bias_opt=None,
        query_start_loc_opt=torch.tensor([0, raw.shape[0]], device=device, dtype=torch.int32),
        cache_indices_opt=torch.tensor([slot], device=device, dtype=torch.int32),
        initial_state_mode_opt=torch.tensor([False], device=device, dtype=torch.bool),
        num_accepted_tokens_opt=None, activation_mode=1, pad_slot_id=-1, run_mode=0)
    torch.npu.synchronize()
    changed = (backing != before).nonzero().flatten()
    outside = (changed < slot * stride) | (changed >= slot * stride + 3 * channels)
    result.append({"bridge": bridge, "arena_stride": arena.stride(),
                   "changed_outside_slot": int(outside.sum().item()),
                   "slot_matches_tail": bool(torch.equal(arena[slot], raw[-3:])),
                   "first_change": int(changed[0].item()) if changed.numel() else None})
print(json.dumps(result), flush=True)
assert result[1]["changed_outside_slot"] == 0 and result[1]["slot_matches_tail"]
