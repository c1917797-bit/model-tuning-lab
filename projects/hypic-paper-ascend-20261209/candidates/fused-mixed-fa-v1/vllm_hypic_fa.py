"""Qwen3.6 TP4 full-attention cache operations for a private Ascend prefill.

The worker supplies its layer cache, already-rotated fresh Q/K, and native
causal mask. The caller owns page lifetime, stream ordering and decode handoff.
"""

from dataclasses import dataclass
from typing import Mapping, Optional, Tuple

import torch

from ascend_prefill_plan import (
    CONV_HISTORY,
    PAGE_SIZE,
    CacheProvenance,
    PrefillPlan,
    ReuseBody,
    segment_digest,
)


_Q_HEADS = 6
_KV_HEADS = 1
_HEAD_SIZE = 256
_ROTARY_SIZE = 64
_ROPE_THETA = 10_000_000.0
_MASK_SIZE = 2048


@dataclass(frozen=True)
class CachedAttentionBody:
    provenance: CacheProvenance
    layer_index: int
    segment_sha256: str
    seam: int
    keys: torch.Tensor
    values: torch.Tensor


@dataclass(frozen=True)
class AttentionLayout:
    plan: PrefillPlan
    bodies: Tuple[ReuseBody, ...]
    write_slots: torch.Tensor
    block_table: torch.Tensor
    packed_query_ends: Tuple[int, ...]
    logical_kv_ends: Tuple[int, ...]


@dataclass(frozen=True)
class BatchAttentionLayout:
    layouts: Tuple[AttentionLayout, ...]
    counts: Tuple[int, ...]
    write_slot_ids: Tuple[int, ...]
    write_slots: torch.Tensor
    block_table: torch.Tensor
    packed_query_ends: Tuple[int, ...]
    logical_kv_ends: Tuple[int, ...]
    guard: tuple


def _tensor_guard(tensor):
    try:
        version = tensor._version
    except RuntimeError:
        version = None
    return (id(tensor), tensor.data_ptr(), tuple(tensor.shape), tuple(tensor.stride()),
            str(tensor.device), tensor.dtype, version)


def _batch_guard(batch):
    return (tuple(id(layout.plan) for layout in batch.layouts), batch.counts, batch.write_slot_ids,
            batch.packed_query_ends, batch.logical_kv_ends,
            _tensor_guard(batch.write_slots), _tensor_guard(batch.block_table))


def prepare_attention_batch(layouts) -> BatchAttentionLayout:
    """Merge real query spans without changing their absolute causal endpoints."""
    from dataclasses import replace

    layouts = tuple(layouts)
    if not layouts or any(not isinstance(layout, AttentionLayout) for layout in layouts):
        raise ValueError("a fused attention frame needs nonempty validated layouts")
    device = layouts[0].write_slots.device
    provenance = layouts[0].plan.provenance
    width = max(len(layout.plan.page_table) for layout in layouts)
    query_ends, kv_ends, pages, counts, dense_slots, body_slots = [], [], [], [], [], []
    offset = 0
    for layout in layouts:
        plan = layout.plan
        count = len(plan.input_ids)
        metadata = plan.fia_metadata()
        if (count < 1 or plan.provenance != provenance or layout.write_slots.device != device
                or layout.block_table.device != device or not plan.page_table
                or metadata["actual_seq_lengths"] != layout.packed_query_ends
                or metadata["actual_seq_lengths_kv"] != layout.logical_kv_ends
                or not layout.packed_query_ends or layout.packed_query_ends[-1] != count
                or len(layout.packed_query_ends) != len(layout.logical_kv_ends)
                or len(plan.slot_mapping) != count):
            raise ValueError("attention frame differs from its real per-request plan")
        previous = 0
        for end, kv_end in zip(layout.packed_query_ends, layout.logical_kv_ends):
            if (not previous < end <= count or not 0 < kv_end <= plan.sequence_length
                    or tuple(plan.positions[previous:end]) != tuple(range(kv_end - end + previous, kv_end))):
                raise ValueError("each fused query span must retain its real right-aligned causal end")
            query_ends.append(offset + end)
            kv_ends.append(kv_end)
            pages.append(plan.page_table + (plan.page_table[-1],) * (width - len(plan.page_table)))
            previous = end
        counts.append(count)
        dense_slots.extend(plan.slot_mapping)
        body_slots.extend(slot for body in layout.bodies for slot in body.destination_slots)
        offset += count
    slots = tuple(dense_slots + body_slots)
    if len(set(slots)) != len(slots):
        raise ValueError("different fused requests overlap private cache writes")
    batch = BatchAttentionLayout(layouts, tuple(counts), slots,
                                 torch.tensor(slots, device=device, dtype=torch.int32),
                                 torch.tensor(pages, device=device, dtype=torch.int32),
                                 tuple(query_ends), tuple(kv_ends), ())
    return replace(batch, guard=_batch_guard(batch))


def _validate_layer_cache(kv_cache):
    key_cache, value_cache = kv_cache
    if (key_cache.ndim != 4 or key_cache.shape[1:] != (PAGE_SIZE, _KV_HEADS, _HEAD_SIZE)
            or key_cache.shape != value_cache.shape
            or key_cache.device != value_cache.device
            or key_cache.dtype != torch.bfloat16 or value_cache.dtype != key_cache.dtype
            or not key_cache.is_contiguous() or not value_cache.is_contiguous()
            or key_cache.data_ptr() == value_cache.data_ptr()):
        raise ValueError("expected separate contiguous BF16 Qwen3.6 TP4 FA page tensors")
    return key_cache, value_cache


def _read_slots(cache, slots):
    indices = slots.long()
    return cache[indices // PAGE_SIZE, indices % PAGE_SIZE]


def read_attention_slots(kv_cache, slots):
    """Gather K/V copies for a receipt from the worker's validated slot tensor."""
    keys, values = _validate_layer_cache(kv_cache)
    if slots.ndim != 1 or slots.device != keys.device or slots.dtype != torch.int32:
        raise ValueError("readback needs one-dimensional native int32 slot indices on the layer device")
    if bool(((slots < 0) | (slots >= keys.shape[0] * PAGE_SIZE)).any()):
        raise ValueError("readback slot outside the layer cache")
    return _read_slots(keys, slots), _read_slots(values, slots)


def capture_attention_body(kv_cache, source_page_table, isolated_ids, seam, provenance, layer_index):
    """Capture a layer's KV after an isolated position-zero native prefill.

    The source page row belongs to the actual warmup request. Call after its
    cache writes complete and before those pages can be freed or reassigned.
    Indexing gathers independent public storage, with no reference to the old
    physical slot map or to the seam's K/V.
    """
    keys, values = _validate_layer_cache(kv_cache)
    tokens = tuple(isolated_ids)
    if (not isinstance(provenance, CacheProvenance) or type(layer_index) is not int or layer_index < 0
            or type(seam) is not int or not CONV_HISTORY <= seam < len(tokens)):
        raise ValueError("invalid warmup layer, provenance or Conv4 seam")
    count = (len(tokens) + PAGE_SIZE - 1) // PAGE_SIZE
    pages = tuple(source_page_table[:count])
    if (len(pages) != count or any(type(page) is not int or not 0 <= page < keys.shape[0] for page in pages)
            or len(set(pages)) != count):
        raise ValueError("isolated warmup pages do not cover the cached segment")
    digest = segment_digest(tokens)
    slots = torch.tensor([pages[pos // PAGE_SIZE] * PAGE_SIZE + pos % PAGE_SIZE
                          for pos in range(seam, len(tokens))], device=keys.device, dtype=torch.int32)
    return CachedAttentionBody(provenance, layer_index, digest, seam,
                               _read_slots(keys, slots), _read_slots(values, slots))


def prepare_attention_layout(plan: PrefillPlan, device) -> AttentionLayout:
    """Prepare native slot and block-table tensors once per request and rank."""
    bodies = tuple(step for step in plan.steps if isinstance(step, ReuseBody))
    slots = plan.slot_mapping + tuple(slot for body in bodies for slot in body.destination_slots)
    if len(set(slots)) != len(slots):
        raise ValueError("prefill stage has overlapping private writes")
    metadata = plan.fia_metadata()
    return AttentionLayout(plan, bodies, torch.tensor(slots, device=device, dtype=torch.int32),
                           torch.tensor(metadata["block_table"], device=device, dtype=torch.int32),
                           metadata["actual_seq_lengths"], metadata["actual_seq_lengths_kv"])


def relocate_text_keys(keys, delta, inverse_frequencies: Optional[torch.Tensor] = None):
    """Move local-position keys with the text-only Qwen3.6 NeoX rotation."""
    if type(delta) is not int or keys.shape[-1] != _HEAD_SIZE:
        raise ValueError("invalid Qwen3.6 full-attention head size or position delta")
    if inverse_frequencies is None:
        inverse_frequencies = _ROPE_THETA ** (
            -torch.arange(0, _ROTARY_SIZE, 2, dtype=torch.float32, device=keys.device) / _ROTARY_SIZE
        )
    if (inverse_frequencies.shape != (_ROTARY_SIZE // 2,)
            or inverse_frequencies.device != keys.device or inverse_frequencies.dtype != torch.float32):
        raise ValueError("expected device FP32 inverse frequencies for the 64 rotary dimensions")
    angles = inverse_frequencies * delta
    cos, sin = angles.cos(), angles.sin()
    left, right = keys[..., :_ROTARY_SIZE].float().chunk(2, dim=-1)
    rotated = torch.cat((left * cos - right * sin, right * cos + left * sin), dim=-1)
    return torch.cat((rotated.to(keys.dtype), keys[..., _ROTARY_SIZE:]), dim=-1)


def _native_ops():
    import torch_npu
    from vllm_ascend.device.device_op import DeviceOperator

    return DeviceOperator.reshape_and_cache, torch_npu.npu_fused_infer_attention_score


def batched_hybrid_attention_prefill(
    batch: BatchAttentionLayout, kv_cache, query, key, value, bodies_by_stage, layer_index, attn_mask,
    *, inverse_frequencies=None, verify_writes=False,
):
    """One cache write and one native FIA call for all requests in this frame."""
    key_cache, value_cache = _validate_layer_cache(kv_cache)
    if not isinstance(batch, BatchAttentionLayout) or batch.guard != _batch_guard(batch):
        raise ValueError("fused attention metadata changed after frame preparation")
    count = sum(batch.counts)
    shape = query.shape
    if query.shape == (count, _Q_HEADS * _HEAD_SIZE):
        query = query.view(count, _Q_HEADS, _HEAD_SIZE)
    if key.shape == (count, _KV_HEADS * _HEAD_SIZE):
        key = key.view(count, _KV_HEADS, _HEAD_SIZE)
    if value.shape == (count, _KV_HEADS * _HEAD_SIZE):
        value = value.view(count, _KV_HEADS, _HEAD_SIZE)
    if (query.shape != (count, _Q_HEADS, _HEAD_SIZE) or key.shape != (count, _KV_HEADS, _HEAD_SIZE)
            or value.shape != key.shape or len(bodies_by_stage) != len(batch.layouts)
            or any(t.dtype != key_cache.dtype or t.device != key_cache.device for t in (query, key, value))
            or batch.write_slots.device != key_cache.device or batch.block_table.device != key_cache.device
            or max(batch.write_slot_ids) >= key_cache.shape[0] * PAGE_SIZE
            or min(batch.write_slot_ids) < 0
            or attn_mask.shape != (_MASK_SIZE, _MASK_SIZE) or attn_mask.dtype != torch.int8
            or attn_mask.device != key_cache.device):
        raise ValueError("fused rows, slots, cache geometry or native mask differ from this layer")
    if any(max(layout.plan.page_table) >= key_cache.shape[0] for layout in batch.layouts):
        raise ValueError("fused attention page outside the native cache")
    keys, values = [key], [value]
    for layout, bodies in zip(batch.layouts, bodies_by_stage):
        for reuse in layout.bodies:
            hit = reuse.hit
            body = bodies.get(hit.segment_sha256)
            expected = (len(reuse.destination_slots), _KV_HEADS, _HEAD_SIZE)
            if (body is None or body.provenance != layout.plan.provenance or body.layer_index != layer_index
                    or body.segment_sha256 != hit.segment_sha256 or body.seam != hit.seam
                    or body.keys.shape != expected or body.values.shape != expected
                    or any(t.dtype != key_cache.dtype or t.device != key_cache.device for t in (body.keys, body.values))):
                raise ValueError("fused frame lacks the exact rank/layer public body")
            keys.append(relocate_text_keys(body.keys, reuse.rotation_delta, inverse_frequencies))
            values.append(body.values)
    write_keys = torch.cat(keys, dim=0) if len(keys) > 1 else key.contiguous()
    write_values = torch.cat(values, dim=0) if len(values) > 1 else value.contiguous()
    if write_keys.shape[0] != len(batch.write_slot_ids):
        raise RuntimeError("fused cache rows do not cover the prepared private slots")
    cache_writer, attention = _native_ops()
    cache_writer(key=write_keys, value=write_values, key_cache=key_cache, value_cache=value_cache,
                 slot_mapping=batch.write_slots)
    if verify_writes:
        if not (torch.equal(_read_slots(key_cache, batch.write_slots), write_keys)
                and torch.equal(_read_slots(value_cache, batch.write_slots), write_values)):
            raise RuntimeError("fused private FA cache readback differs from staged K/V")
    output, _ = attention(query=query.contiguous(), key=key_cache.flatten(2), value=value_cache.flatten(2),
                          atten_mask=attn_mask, block_table=batch.block_table, input_layout="TND",
                          block_size=PAGE_SIZE, actual_seq_lengths=list(batch.packed_query_ends),
                          actual_seq_lengths_kv=list(batch.logical_kv_ends), num_key_value_heads=_KV_HEADS,
                          num_heads=_Q_HEADS, scale=_HEAD_SIZE ** -0.5, sparse_mode=3)
    if verify_writes and not bool(output.isfinite().all()):
        raise RuntimeError("nonfinite fused mixed FIA output")
    return output.reshape(shape)


def hybrid_attention_prefill(
    layout: AttentionLayout,
    kv_cache,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    bodies: Mapping[str, CachedAttentionBody],
    layer_index: int,
    attn_mask: torch.Tensor,
    *,
    inverse_frequencies: Optional[torch.Tensor] = None,
    verify_writes: bool = False,
) -> torch.Tensor:
    """Stage private K/V and return native right-aligned causal FIA output.

    Q/K for compact rows must already use the plan's global text positions.
    Q/K/V may be flattened as at the inner vLLM Attention.forward boundary.
    The returned output has the incoming query shape.
    The native int8 mask is the worker's splitfuse template. Operations are
    enqueued on the invoking stream. On a failure, discard the private stage;
    no slot written here can be handed to decode before all layers/ranks pass.
    A kept native prefix, if present, must already be readable in this page row.
    """
    key_cache, value_cache = _validate_layer_cache(kv_cache)
    count = len(layout.plan.input_ids)
    output_shape = query.shape
    if query.shape == (count, _Q_HEADS * _HEAD_SIZE):
        query = query.view(count, _Q_HEADS, _HEAD_SIZE)
    if key.shape == (count, _KV_HEADS * _HEAD_SIZE):
        key = key.view(count, _KV_HEADS, _HEAD_SIZE)
    if value.shape == (count, _KV_HEADS * _HEAD_SIZE):
        value = value.view(count, _KV_HEADS, _HEAD_SIZE)
    if (query.shape != (count, _Q_HEADS, _HEAD_SIZE)
            or key.shape != (count, _KV_HEADS, _HEAD_SIZE) or value.shape != key.shape
            or any(tensor.dtype != key_cache.dtype or tensor.device != key_cache.device
                   for tensor in (query, key, value))
            or layout.write_slots.device != key_cache.device or layout.block_table.device != key_cache.device
            or max(layout.plan.page_table) >= key_cache.shape[0]
            or attn_mask.shape != (_MASK_SIZE, _MASK_SIZE)
            or attn_mask.device != key_cache.device or attn_mask.dtype != torch.int8):
        raise ValueError("compact rows, native mask or kernel pages do not match the Qwen3.6 FA layer")
    key_parts, value_parts = [key], [value]
    for reuse in layout.bodies:
        hit = reuse.hit
        body = bodies.get(hit.segment_sha256)
        expected = (len(reuse.destination_slots), _KV_HEADS, _HEAD_SIZE)
        if (body is None or body.provenance != layout.plan.provenance
                or body.layer_index != layer_index or body.segment_sha256 != hit.segment_sha256
                or body.seam != hit.seam or body.keys.shape != expected or body.values.shape != expected
                or any(tensor.device != key_cache.device or tensor.dtype != key_cache.dtype
                       for tensor in (body.keys, body.values))):
            raise ValueError("missing or incompatible attention cache body for this rank and layer")
        key_parts.append(relocate_text_keys(body.keys, reuse.rotation_delta, inverse_frequencies))
        value_parts.append(body.values)

    cache_writer, attention = _native_ops()
    write_keys = torch.cat(key_parts, dim=0) if layout.bodies else key.contiguous()
    write_values = torch.cat(value_parts, dim=0) if layout.bodies else value.contiguous()
    cache_writer(key=write_keys, value=write_values, key_cache=key_cache, value_cache=value_cache,
                 slot_mapping=layout.write_slots)
    if verify_writes:
        for label, cache, staged in (("K", key_cache, write_keys), ("V", value_cache, write_values)):
            actual = _read_slots(cache, layout.write_slots)
            if not torch.equal(actual, staged):
                different = actual.view(torch.int16) != staged.contiguous().view(torch.int16)
                where = different.nonzero()
                detail = {
                    "layer": layer_index, "kind": label, "rows": staged.shape[0],
                    "nonfinite_staged": int((~staged.isfinite()).sum().item()),
                    "nonfinite_readback": int((~actual.isfinite()).sum().item()),
                    "different_bits": int(different.sum().item()),
                    "first_different": where[0].tolist() if where.shape[0] else None,
                    "first_slots": layout.write_slots[:8].tolist(),
                }
                raise RuntimeError(f"private Ascend FA cache readback failed: {detail}")
    output, _ = attention(
        query=query.contiguous(),
        key=key_cache.flatten(2),
        value=value_cache.flatten(2),
        atten_mask=attn_mask,
        block_table=layout.block_table,
        input_layout="TND",
        block_size=PAGE_SIZE,
        actual_seq_lengths=list(layout.packed_query_ends),
        actual_seq_lengths_kv=list(layout.logical_kv_ends),
        num_key_value_heads=_KV_HEADS,
        num_heads=_Q_HEADS,
        scale=_HEAD_SIZE ** -0.5,
        sparse_mode=3,
    )
    if verify_writes and not bool(output.isfinite().all()):
        logical_slots = torch.tensor(
            [layout.plan.page_table[pos // PAGE_SIZE] * PAGE_SIZE + pos % PAGE_SIZE
             for pos in range(layout.plan.sequence_length)],
            dtype=torch.int32, device=query.device)
        logical_keys = _read_slots(key_cache, logical_slots)
        logical_values = _read_slots(value_cache, logical_slots)
        prefix_rows = layout.plan.positions[0]
        raise RuntimeError(f"nonfinite Ascend FIA output at layer {layer_index}, "
                           f"query_rows={count}, spans={layout.packed_query_ends}, "
                           f"key_ends={layout.logical_kv_ends}, "
                           f"nonfinite_query={int((~query.isfinite()).sum().item())}, "
                           f"nonfinite_output={int((~output.isfinite()).sum().item())}, "
                           f"nonfinite_key_cache={int((~logical_keys.isfinite()).sum().item())}, "
                           f"nonfinite_value_cache={int((~logical_values.isfinite()).sum().item())}, "
                           f"prefix_rows={prefix_rows}, "
                           f"nonfinite_prefix_keys={int((~logical_keys[:prefix_rows].isfinite()).sum().item())}, "
                           f"first_nonfinite_key={((~logical_keys.isfinite()).nonzero()[0].tolist())}, "
                           f"first_pages={layout.plan.page_table[:20]}, "
                           f"nonfinite_prefix_values={int((~logical_values[:prefix_rows].isfinite()).sum().item())}, "
                           f"query_absmax={float(query.abs().max().item())}, "
                           f"key_absmax={float(logical_keys.abs().max().item())}, "
                           f"value_absmax={float(logical_values.abs().max().item())}")
    return output.reshape(output_shape)
