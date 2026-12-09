"""Check frame-scoped device admission and the mandatory fresh commit fence."""

import json
from types import SimpleNamespace as NS

import torch

from vllm_hypic_gdn import (GDNProvenance, PendingGDNSlot, _chunk_offsets, _conv_inputs,
                            commit_gdn_slot, prepare_gdn_slot)


def main():
    layer = NS(prefix="layer.0", kv_cache=[torch.zeros(3, 3, 16, dtype=torch.bfloat16),
                                          torch.zeros(3, 2, 4, 4, dtype=torch.float32)])
    indices = torch.tensor([1], dtype=torch.int32)
    flag = torch.tensor([False])
    meta = NS(num_prefills=1, num_decodes=0, num_actual_tokens=12, spec_sequence_masks=None,
              prefill_state_indices=indices, prefill_has_initial_state=flag,
              non_spec_prefill_metadata=NS(causal_conv1d=NS(cache_indices=indices.view(1, 1),
                                                          initial_state_mode=flag,
                                                          query_start_loc=torch.tensor([0, 12], dtype=torch.int32))))
    owner = NS(schedule=object())
    admission = prepare_gdn_slot(layer, meta, owner, 12, False)
    assert admission.resolve(layer, meta, 12, False)[0] == 1
    saved = owner.schedule
    owner.schedule = object()
    try:
        admission.resolve(layer, meta, 12, False)
    except RuntimeError:
        pass
    else:
        raise AssertionError("a different forward reused the prepared admission")
    owner.schedule = saved
    provenance = GDNProvenance("a" * 64, "b" * 64, layer.prefix, 0, 12, 3)
    pending = PendingGDNSlot(provenance, meta, 1, *layer.kv_cache,
                            torch.zeros(3, 16, dtype=torch.bfloat16), torch.zeros(1, 2, 4, 4), 9)
    # In-place change retains the tensor identity. Commit must reread the
    # actual values, and must not publish the stale admitted slot.
    indices[0] = 2
    try:
        commit_gdn_slot(layer, pending, meta, retained_prefix=False)
    except RuntimeError:
        pass
    else:
        raise AssertionError("fresh commit admission failed to reject a changed physical slot")
    assert not pending.committed and not bool(layer.kv_cache[1].any())
    first = _chunk_offsets((0, 5), torch.device("cpu"))
    assert first is _chunk_offsets((0, 5), torch.device("cpu")) and first.tolist() == [0, 5]
    args = (5, torch.device("cpu"), torch.int32, torch.int32, torch.bool)
    true = _conv_inputs(*args, True)
    false = _conv_inputs(*args, False)
    assert [value.tolist() for value in true] == [[0, 5], [0], [True]]
    assert [value.tolist() for value in false] == [[0, 5], [0], [False]]
    assert true is _conv_inputs(*args, True)
    print(json.dumps({"frame_owner_checked": True, "fresh_commit_slot_check": True,
                      "readonly_control_reuse": True}))


if __name__ == "__main__":
    main()

