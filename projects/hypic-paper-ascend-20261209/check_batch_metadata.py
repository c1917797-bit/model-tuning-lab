"""Check real observed row identities and parent metadata immutability."""

from types import SimpleNamespace as NS
import json

import torch

from vllm_batch_metadata import native_decode_view, native_prefill_view


def main():
    integer = lambda values: torch.tensor(values, dtype=torch.int32)
    original = NS(num_prefills=2, num_prefill_tokens=29184, num_decodes=1, num_decode_tokens=1,
                  num_spec_decodes=0, num_spec_decode_tokens=0, spec_sequence_masks=None,
                  num_actual_tokens=29185, non_spec_query_start_loc=integer([0, 1, 1537, 29185]),
                  non_spec_state_indices_tensor=integer([50, 75, 96]),
                  prefill_query_start_loc=integer([0, 1536, 29184]),
                  prefill_state_indices=integer([75, 96]),
                  prefill_has_initial_state=torch.tensor([True, True]),
                  has_initial_state=torch.tensor([True, True, True]))
    original.non_spec_decode_metadata = NS(causal_conv1d=NS(query_start_loc=integer([0, 1, 1537, 29185]),
                                                           cache_indices=integer([[50], [75], [96]])), actual_seq_lengths=integer([0, 1]))
    original.non_spec_prefill_metadata = NS(causal_conv1d=NS(query_start_loc=integer([0, 1, 1537, 29185]),
                                                           cache_indices=integer([[50], [75], [96]]),
                                                           initial_state_mode=torch.tensor([True, True, True])), chunk="parent")
    decode = native_decode_view(original)
    assert decode.num_actual_tokens == 1 and decode.num_prefills == 0
    assert decode.non_spec_state_indices_tensor.tolist() == [50]
    assert decode.non_spec_decode_metadata is not original.non_spec_decode_metadata
    assert decode.non_spec_decode_metadata.causal_conv1d.query_start_loc.tolist() == [0, 1]
    assert original.non_spec_decode_metadata.causal_conv1d.cache_indices.tolist() == [[50], [75], [96]]
    chunk = NS(cu_seqlens_host=(0, 27648))
    prefill = native_prefill_view(original, 1, 27648, chunk)
    assert prefill.num_actual_tokens == 27648 and prefill.num_decodes == 0
    assert prefill.prefill_state_indices.tolist() == [96]
    assert prefill.non_spec_prefill_metadata.causal_conv1d.cache_indices.tolist() == [[96]]
    assert original.num_actual_tokens == 29185
    assert original.non_spec_query_start_loc.tolist() == [0, 1, 1537, 29185]
    assert original.non_spec_prefill_metadata.chunk == "parent"
    assert original.non_spec_prefill_metadata.causal_conv1d.query_start_loc.tolist() == [0, 1, 1537, 29185]
    original.non_spec_prefill_metadata.causal_conv1d.cache_indices[2, 0] = 97
    try:
        native_prefill_view(original, 1, 27648, chunk)
    except ValueError:
        pass
    else:
        raise AssertionError("Conv/SSM destination mismatch was accepted")
    print(json.dumps({"native_decode_prefix": True, "native_prefill_slot": 96,
                      "parent_unchanged": True, "wrong_destination_rejected": True}))


if __name__ == "__main__":
    main()

