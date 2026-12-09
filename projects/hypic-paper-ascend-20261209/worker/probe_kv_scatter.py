"""Bounded same-shape native KV scatter at 32K with arbitrary physical order."""

import json

import torch
import torch_npu

torch.npu.set_device(0)
torch_npu.npu.set_compile_mode(jit_compile=False)
import vllm_ascend.ops
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.utils import enable_custom_op


assert enable_custom_op()
generator = torch.Generator().manual_seed(7)
pages = torch.randperm(300, generator=generator).tolist()[:256]
positions = list(range(2048, 32768))
slots = torch.tensor([pages[p // 128] * 128 + p % 128 for p in positions], dtype=torch.int32, device="npu:0")
keys = torch.randn(len(positions), 1, 256, generator=generator).to("npu:0", dtype=torch.bfloat16)
values = -keys
kc = torch.zeros(300, 128, 1, 256, dtype=torch.bfloat16, device="npu:0")
vc = torch.zeros_like(kc)
DeviceOperator.reshape_and_cache(key=keys, value=values, key_cache=kc, value_cache=vc, slot_mapping=slots)
torch.npu.synchronize()
actual = kc[slots.long() // 128, slots.long() % 128]
actual_v = vc[slots.long() // 128, slots.long() % 128]
result = {"rows": len(positions), "key_exact": bool(torch.equal(actual, keys)),
          "value_exact": bool(torch.equal(actual_v, values)),
          "nonfinite": int((~actual.isfinite()).sum().item())}
print(json.dumps(result), flush=True)
assert result["key_exact"] and result["value_exact"]
