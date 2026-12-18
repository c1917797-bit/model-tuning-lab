"""Private native GDN metadata views; the prepared parent remains unchanged."""

from copy import copy
from functools import lru_cache

import torch


def _no_spec(original):
    if (original.spec_sequence_masks is not None or original.num_spec_decodes
            or original.num_spec_decode_tokens):
        raise ValueError("mixed HYPIC metadata views do not accept speculative tokens")


def native_decode_view(original):
    """Keep the complete already-prepared native decode prefix in one call."""
    _no_spec(original)
    count = original.num_decodes
    if count < 1 or original.num_decode_tokens != count or original.non_spec_decode_metadata is None:
        raise ValueError("expected a prepared one-token-per-request native decode prefix")
    view = copy(original)
    view.num_prefills = view.num_prefill_tokens = 0
    view.num_actual_tokens = count
    view.prefill_query_start_loc = view.prefill_state_indices = view.prefill_has_initial_state = None
    view.non_spec_prefill_metadata = None
    view.non_spec_query_start_loc = original.non_spec_query_start_loc[:count + 1]
    view.non_spec_state_indices_tensor = original.non_spec_state_indices_tensor[:count]
    if original.has_initial_state is not None:
        view.has_initial_state = original.has_initial_state[:count]
    # Ascend attaches Conv metadata for *all* non-spec sequences even in
    # decode_metadata. The decode-only view needs private sliced helpers.
    decode = copy(original.non_spec_decode_metadata)
    conv = copy(decode.causal_conv1d)
    conv.query_start_loc = conv.query_start_loc[:count + 1]
    conv.cache_indices = conv.cache_indices[:count]
    # 0.30's _normalize_causal_cache_indices uses the first non-spec
    # block-table column. Check it against the actual SSM destination.
    if conv.cache_indices.ndim == 2:
        conv.cache_indices = conv.cache_indices[:, 0].contiguous()
    decode.causal_conv1d = conv
    view.non_spec_decode_metadata = decode
    if (not torch.equal(conv.query_start_loc, view.non_spec_query_start_loc)
            or conv.cache_indices.numel() != count
            or not torch.equal(conv.cache_indices.reshape(-1), view.non_spec_state_indices_tensor.reshape(-1))):
        raise ValueError("native decode Conv/SSM row identities differ")
    return view


@lru_cache(maxsize=128)
def _query_offsets(rows, device, dtype):
    return torch.tensor([0, rows], device=device, dtype=dtype)


def native_prefill_view(original, index, rows, chunk_metadata):
    """Select a real prefill destination without renumbering its physical slot."""
    _no_spec(original)
    if (type(index) is not int or not 0 <= index < original.num_prefills
            or type(rows) is not int or rows < 1 or original.non_spec_prefill_metadata is None
            or chunk_metadata.cu_seqlens_host != (0, rows)):
        raise ValueError("a single nonempty native prefill and its original metadata are required")
    view = copy(original)
    query_offsets = _query_offsets(rows, original.non_spec_query_start_loc.device,
                                    original.non_spec_query_start_loc.dtype)
    source = original.non_spec_prefill_metadata
    prefill = copy(source)
    conv = copy(source.causal_conv1d)
    destination = original.prefill_state_indices[index:index + 1]
    sequence_index = original.num_decodes + index
    conv.cache_indices = source.causal_conv1d.cache_indices[sequence_index:sequence_index + 1]
    # v0.30 may expose a speculative block table even for a pure prompt.
    # The native prefill convolution reads only its first slot.
    if conv.cache_indices.ndim == 2:
        conv.cache_indices = conv.cache_indices[:, 0]
    conv.initial_state_mode = source.causal_conv1d.initial_state_mode[sequence_index:sequence_index + 1]
    conv.query_start_loc = query_offsets
    if (conv.cache_indices.numel() != 1 or not torch.equal(conv.cache_indices.reshape(-1), destination.reshape(-1))
            or not torch.equal(conv.initial_state_mode.bool(), original.prefill_has_initial_state[index:index + 1])):
        raise ValueError(f"native prefill Conv/SSM identity differs: index={index}, sequence_index={sequence_index}, "
                         f"num_decodes={original.num_decodes}, num_prefills={original.num_prefills}, "
                         f"conv_indices={conv.cache_indices.tolist()}, ssm_indices={destination.tolist()}, "
                         f"conv_initial={conv.initial_state_mode.tolist()}, "
                         f"ssm_initial={original.prefill_has_initial_state[index:index + 1].tolist()}, "
                         f"conv_index_shape={list(source.causal_conv1d.cache_indices.shape)}")
    prefill.causal_conv1d = conv
    prefill.chunk = chunk_metadata
    view.num_decodes = view.num_decode_tokens = 0
    view.num_prefills = 1
    view.num_actual_tokens = view.num_prefill_tokens = rows
    view.prefill_state_indices = view.non_spec_state_indices_tensor = destination
    view.prefill_has_initial_state = original.prefill_has_initial_state[index:index + 1]
    view.has_initial_state = view.prefill_has_initial_state
    view.prefill_query_start_loc = view.non_spec_query_start_loc = query_offsets
    view.non_spec_prefill_metadata = prefill
    view.non_spec_decode_metadata = None
    return view
