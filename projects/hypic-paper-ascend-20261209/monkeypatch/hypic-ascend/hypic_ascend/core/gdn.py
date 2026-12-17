"""C1 Ascend GDN state bridge for independently derived HYPIC composition.

The worker supplies its installed vLLM-Ascend chunk, gate and Conv operators.
Hot prefill stages private state and publishes once to the original ledgers.
"""

from dataclasses import dataclass
from functools import lru_cache
import re
from types import SimpleNamespace
from typing import Callable

import torch


_CONV_TAIL = 3
_PAD_SLOT_ID = -1


@dataclass(frozen=True)
class GDNProvenance:
    model_sha256: str
    segment_sha256: str
    layer_prefix: str
    tp_rank: int
    segment_length: int
    seam_width: int

    def __post_init__(self):
        if (not re.fullmatch(r"[a-f0-9]{64}", self.model_sha256)
                or not re.fullmatch(r"[a-f0-9]{64}", self.segment_sha256)
                or not self.layer_prefix
                or type(self.tp_rank) is not int or self.tp_rank < 0
                or type(self.segment_length) is not int or type(self.seam_width) is not int
                or not _CONV_TAIL <= self.seam_width < self.segment_length):
            raise ValueError("invalid GDN segment provenance or Conv4 seam")


@dataclass(frozen=True)
class GDNCapsule:
    provenance: GDNProvenance
    transition: torch.Tensor       # [1, Hv, K, K], FP32
    zero_end: torch.Tensor         # [1, Hv, K, V], FP32
    conv_tail: torch.Tensor        # [3, projected channels], BF16


@dataclass
class PendingGDNSlot:
    provenance: GDNProvenance
    metadata: object
    slot: int
    conv_arena: torch.Tensor
    ssm_arena: torch.Tensor
    conv_tail: torch.Tensor
    state: torch.Tensor            # [1, Hv, K, V], FP32 until native handoff
    skipped_rows: int
    committed: bool = False
    backend: object = None


def _validate_packet(q, k, v, g, beta):
    if (q.ndim != 4 or q.shape[0] != 1 or q.shape != k.shape
            or min(q.shape) == 0 or v.ndim != 4 or v.shape[:2] != q.shape[:2]
            or min(v.shape) == 0 or v.shape[2] % q.shape[2]
            or g.shape != v.shape[:3] or beta.shape != g.shape
            or any(t.device != q.device for t in (k, v, g, beta))
            or not q.dtype == k.dtype == v.dtype == torch.bfloat16
            or g.dtype not in (torch.float32, torch.bfloat16)
            or beta.dtype not in (torch.float32, torch.bfloat16)):
        raise ValueError("expected native BF16 Q/K/V with grouped heads and matched gates")


def make_native_chunk_meta_factory(vllm_config):
    """Bind the pinned builder to the real worker's model and TP config."""
    from vllm_ascend.ops.gdn_attn_builder import _build_non_spec_chunked_prefill_metadata

    from vllm_ascend.ops import gdn as native_gdn

    builder = SimpleNamespace(vllm_config=vllm_config)
    backend = None
    if hasattr(native_gdn, "_get_packed_conv_weights"):
        from ..adapters.gdn030 import Prefill030

        backend = Prefill030(native_gdn)

    @lru_cache(maxsize=32)
    def factory(boundaries, device):
        cpu_offsets = torch.tensor(boundaries, device="cpu", dtype=torch.int64)
        return _build_non_spec_chunked_prefill_metadata(builder, cpu_offsets, device)

    factory.backend = backend
    return factory


def _chunk(chunk: Callable, q, k, v, g, beta, initial, boundaries, chunk_meta_factory):
    _validate_packet(q, k, v, g, beta)
    if (len(boundaries) < 2 or boundaries[0] != 0 or boundaries[-1] != q.shape[1]
            or any(a >= b for a, b in zip(boundaries, boundaries[1:]))
            or initial.shape != (len(boundaries) - 1, v.shape[2], q.shape[-1], v.shape[-1])
            or initial.dtype != torch.float32 or initial.device != q.device):
        raise ValueError("native chunk requires one FP32 state for each nonempty sequence")
    cu = _chunk_offsets(tuple(boundaries), q.device)
    if chunk_meta_factory is None and q.device.type != "cpu":
        raise RuntimeError("pinned Ascend chunk requires the worker's prebuilt sequence metadata")
    meta = None if chunk_meta_factory is None else chunk_meta_factory(boundaries, q.device)
    if meta is not None and (meta.cu_seqlens_host != boundaries or not hasattr(meta, "keep_meta")):
        raise RuntimeError("stock chunk builder returned invalid metadata for the active span")
    backend = getattr(chunk_meta_factory, "backend", None)
    if backend is not None and backend.fla is not None:
        chunk = backend.chunk
    # Without the FLA FP32 path retain the Triton chunk. The stock CANN
    # fused alternative casts its initial state to BF16, changing both seeds.
    out, state = chunk(
        q=q.contiguous(), k=k.contiguous(), v=v.contiguous(), g=g.contiguous(),
        beta=beta.contiguous(), initial_state=initial.contiguous(),
        output_final_state=True, cu_seqlens=cu, prebuilt_meta=meta,
        head_first=False, use_qk_l2norm_in_kernel=True,
    )
    if (out.shape != v.shape or out.dtype != v.dtype or out.device != q.device
            or state.shape != initial.shape or state.dtype != torch.float32 or state.device != q.device):
        raise RuntimeError("native GDN chunk returned incompatible output or state")
    return out, state


@lru_cache(maxsize=128)
def _chunk_offsets(boundaries, device):
    return torch.tensor(boundaries, device=device, dtype=torch.int64)


@lru_cache(maxsize=256)
def _conv_inputs(rows, device, query_dtype, index_dtype, mode_dtype, initialized):
    return (torch.tensor([0, rows], device=device, dtype=query_dtype),
            torch.tensor([0], device=device, dtype=index_dtype),
            torch.tensor([initialized], device=device, dtype=mode_dtype))


def prepare_gdn_span_inputs(metadata, rows, initialized, chunk_meta_factory):
    """Construct readonly control tensors before dense model kernels begin."""
    meta = metadata.non_spec_prefill_metadata.causal_conv1d
    _conv_inputs(rows, meta.query_start_loc.device, meta.query_start_loc.dtype,
                 meta.cache_indices.dtype, meta.initial_state_mode.dtype, initialized)
    _chunk_offsets((0, rows), meta.query_start_loc.device)
    chunk_meta_factory((0, rows), meta.query_start_loc.device)


def _control_fingerprint(metadata):
    conv = metadata.non_spec_prefill_metadata.causal_conv1d
    values = (metadata.prefill_state_indices, metadata.prefill_has_initial_state,
              conv.cache_indices, conv.initial_state_mode, conv.query_start_loc)
    parts = []
    for value in values:
        try:
            version = value._version
        except RuntimeError:  # inference tensors have no version counter
            version = None
        parts.append((id(value), value.data_ptr(), tuple(value.shape), tuple(value.stride()),
                      value.dtype, value.device, version))
    return (metadata.num_prefills, metadata.num_decodes, metadata.num_actual_tokens, tuple(parts))


@dataclass(frozen=True)
class PreparedGDNSlot:
    owner: object
    schedule: object
    layer: object
    metadata: object
    slot: int
    conv: torch.Tensor
    ssm: torch.Tensor
    rows: int
    retained: bool
    fingerprint: tuple
    arenas: tuple

    def resolve(self, layer, metadata, rows, retained):
        if (self.owner.schedule is not self.schedule or self.schedule is None
                or layer is not self.layer or metadata is not self.metadata
                or rows != self.rows or retained != self.retained
                or layer.kv_cache[0] is not self.conv or layer.kv_cache[1] is not self.ssm
                or _control_fingerprint(metadata) != self.fingerprint
                or _arena_fingerprint(layer) != self.arenas):
            raise RuntimeError("prepared GDN admission changed within the owning forward")
        return self.slot, self.conv, self.ssm


def prepare_gdn_slot(layer, metadata, owner, rows, retained):
    """Read and validate the actual device slot for this forward once.

    Hot arithmetic consumes this frame-owned admission. Commit still repeats
    the original device-value checks before publishing to the native arena.
    """
    slot, conv, ssm = _c1_slot(layer, metadata, rows, retained)
    return PreparedGDNSlot(owner, owner.schedule, layer, metadata, slot, conv, ssm, rows, retained,
                           _control_fingerprint(metadata), _arena_fingerprint(layer))


def _arena_fingerprint(layer):
    # State contents change as intended; identity/layout/storage must not.
    return tuple((id(value), value.data_ptr(), tuple(value.shape), tuple(value.stride()), value.dtype, value.device)
                 for value in layer.kv_cache)


@torch.inference_mode()
def build_gdn_capsule(chunk: Callable, q, k, v, g, beta, raw_conv_tail, provenance,
                      *, chunk_meta_factory=None, segment_offset=0, previous=None):
    """Build T and U from the same post-Conv rows via native identity/zero seeds.

    Internal Ascend chunk operations round W/U and intermediate V to BF16.
    This construction still requires same-packet numerical qualification.
    """
    _validate_packet(q, k, v, g, beta)
    heads, dk, dv = v.shape[2], q.shape[-1], v.shape[-1]
    packed_channels = 2 * q.shape[2] * dk + heads * dv
    if (not 0 <= segment_offset < provenance.segment_length
            or q.shape[1] > provenance.segment_length - segment_offset or dk != dv
            or (segment_offset == 0) != (previous is None)
            or (previous is not None and previous.provenance != provenance)
            or raw_conv_tail.shape != (_CONV_TAIL, packed_channels)
            or raw_conv_tail.device != q.device or raw_conv_tail.dtype != q.dtype):
        raise ValueError("isolated segment rows, Conv tail or K/V widths differ from the capture contract")
    skip = provenance.seam_width if segment_offset == 0 else 0
    body = slice(skip, None)
    body_length = q.shape[1] - skip
    if body_length <= 0:
        raise ValueError("a warm chunk must contain reusable body rows")
    identity = torch.eye(dk, dtype=torch.float32, device=q.device).expand(1, heads, dk, dk)
    query = q[:, body]
    keys, values = k[:, body], v[:, body]
    decay, gates = g[:, body], beta[:, body]
    span = (0, body_length)
    # The unbuilt metadata path allocates h_out by ceil(total_rows / 64).
    # One call per seed keeps that allocation valid for non-64-aligned bodies.
    _, transition = _chunk(chunk, query, keys, torch.zeros_like(values), decay, gates, identity, span,
                           chunk_meta_factory)
    _, zero_end = _chunk(chunk, query, keys, values, decay, gates, torch.zeros_like(identity), span,
                         chunk_meta_factory)
    if previous is not None:
        zero_end = transition @ previous.zero_end + zero_end
        transition = transition @ previous.transition
    return GDNCapsule(provenance, transition.contiguous(), zero_end.contiguous(),
                      raw_conv_tail.contiguous().clone())


def conv_history(slot):
    """Current Conv4 history of an SD-layout slot before native draft decode."""
    if slot.ndim != 2 or slot.shape[0] not in (_CONV_TAIL, _CONV_TAIL + 1):
        raise ValueError("expected Conv4 state with zero or one extra draft row")
    return slot[:_CONV_TAIL]


def _c1_slot(layer, metadata, logical_rows=None, retained_prefix=False):
    if (metadata.num_prefills != 1 or metadata.num_decodes != 0
            or metadata.spec_sequence_masks is not None
            or getattr(metadata, "num_spec_decodes", 0) or getattr(metadata, "num_spec_decode_tokens", 0)
            or (logical_rows is not None and metadata.num_actual_tokens != logical_rows)
            or metadata.prefill_state_indices is None or metadata.prefill_state_indices.numel() != 1
            or metadata.prefill_has_initial_state is None
            or metadata.prefill_has_initial_state.numel() != 1
            or bool(metadata.prefill_has_initial_state.item()) != retained_prefix):
        raise ValueError("HYPIC GDN requires native C1 prefill and matching initial-state admission")
    if not metadata.prefill_state_indices.dtype in (torch.int32, torch.int64):
        raise ValueError("expected integral native prefill state slots")
    slot = int(metadata.prefill_state_indices.item())
    conv_meta = metadata.non_spec_prefill_metadata.causal_conv1d
    # The 0.30 builder can expose the whole block table for convolution.
    # No draft rows are scheduled, so its native prefill selects column 0.
    indices = conv_meta.cache_indices
    if indices.ndim == 2 and indices.shape[1]:
        indices = indices[:, 0]
    if (indices.ndim != 1 or indices.numel() != 1 or int(indices.item()) != slot
            or conv_meta.initial_state_mode is None or conv_meta.initial_state_mode.numel() != 1
            or bool(conv_meta.initial_state_mode.item()) != retained_prefix):
        raise ValueError("native Conv and SSM metadata do not authorize the same slot and prefix mode")
    conv, ssm = layer.kv_cache
    drafts = getattr(layer, "num_spec", 0)
    if (drafts not in (0, 1) or conv.ndim != 3 or conv.shape[1] != _CONV_TAIL + drafts
            or ssm.ndim != 4
            or not 0 <= slot < min(conv.shape[0], ssm.shape[0])
            or conv.dtype != torch.bfloat16 or ssm.dtype not in (torch.bfloat16, torch.float32)
            or conv.device != ssm.device or conv.device != metadata.prefill_state_indices.device):
        raise ValueError("native Conv4 or SSM arena layout does not match the candidate")
    return slot, conv, ssm


def _native_conv(layer, raw, tail, metadata, conv, backend):
    sequence_rows, channels = raw.shape
    meta = metadata.non_spec_prefill_metadata.causal_conv1d
    if tail is not None and (tail.shape != (_CONV_TAIL, channels) or tail.dtype != raw.dtype
                             or tail.device != raw.device):
        raise ValueError("Conv4 continuation requires three real raw projection rows")
    query, index, mode = _conv_inputs(sequence_rows, raw.device, meta.query_start_loc.dtype,
                                      meta.cache_indices.dtype, meta.initial_state_mode.dtype, tail is not None)
    if backend is not None:
        return backend.conv_qkv(layer, raw, tail, query, index, mode)
    if conv is None:
        conv = torch.ops._C_ascend.npu_causal_conv1d_custom
    scratch = (raw.new_zeros((1, _CONV_TAIL, channels)) if tail is None
               else tail.unsqueeze(0).contiguous().clone())
    weight = layer.conv1d.weight.view(channels, _CONV_TAIL + 1).transpose(0, 1)
    output = torch.empty_like(raw)
    conv(output, raw, weight, conv_state=scratch, bias_opt=layer.conv1d.bias,
         query_start_loc_opt=query, cache_indices_opt=index, initial_state_mode_opt=mode,
         num_accepted_tokens_opt=None, activation_mode=int(bool(layer.activation)),
         pad_slot_id=_PAD_SLOT_ID, run_mode=0)
    return layer.rearrange_mixed_qkv(output), scratch[0]


@torch.inference_mode()
def run_gdn_span(layer, raw, b, a, initial, conv_tail, metadata, chunk, fused_gdn_gating, conv=None,
                 *, chunk_meta_factory=None):
    """Execute a contiguous span in scratch, seeded by the previous FP32 state."""
    backend = getattr(chunk_meta_factory, "backend", None)
    if raw.ndim != 2 or raw.shape[0] < 1 or raw.dtype != torch.bfloat16:
        raise ValueError("expected a nonempty native BF16 projected span")
    raw = raw.contiguous()
    (q, k, v), tail = _native_conv(layer, raw, conv_tail, metadata, conv, backend)
    g, beta = fused_gdn_gating(layer.A_log, a.contiguous(), b.contiguous(), layer.dt_bias)
    output, state = _chunk(chunk, q, k, v, g, beta, initial, (0, raw.shape[0]), chunk_meta_factory)
    return output[0], state, tail


@torch.inference_mode()
def gdn_hot_core(layer, mixed_qkv, b, a, core_attn_out, *, left_rows, capsule, provenance,
                 metadata, chunk, fused_gdn_gating, conv=None, chunk_meta_factory=None, retained_prefix=False,
                 prepared_slot=None):
    """Materialize prefix/seam and query outputs without mutating persistent state."""
    total = mixed_qkv.shape[0]
    skipped = provenance.segment_length - provenance.seam_width
    slot, conv_arena, ssm_arena = (_c1_slot(layer, metadata, total + skipped, retained_prefix)
                                  if prepared_slot is None else
                                  prepared_slot.resolve(layer, metadata, total + skipped, retained_prefix))
    native_hvk = ssm_arena.shape[1:]
    h, v, k = native_hvk
    if (capsule.provenance != provenance or provenance.layer_prefix != layer.prefix
            or type(left_rows) is not int or not provenance.seam_width <= left_rows < total
            or layer.conv_kernel_size != _CONV_TAIL + 1
            or mixed_qkv.ndim != 2 or mixed_qkv.shape[1] != conv_arena.shape[2]
            or b.shape != (total, h) or a.shape != b.shape
            or core_attn_out.shape != (total, h, v)
            or core_attn_out.dtype != mixed_qkv.dtype
            or any(t.device != conv_arena.device for t in (mixed_qkv, b, a, core_attn_out))
            or capsule.transition.shape != (1, h, k, k)
            or capsule.zero_end.shape != (1, h, k, v)
            or any(t.dtype != torch.float32 or t.device != conv_arena.device
                   for t in (capsule.transition, capsule.zero_end))):
        raise ValueError("GDN compact prefill, capsule or persistent slot geometry mismatch")
    backend = getattr(chunk_meta_factory, "backend", None)
    if backend is not None:
        if slot == 0:
            raise ValueError("0.30 reserves slot 0 as the null block")
        backend.before_layer(layer.prefix)
    seed = (ssm_arena[slot].transpose(-1, -2).unsqueeze(0).float().contiguous() if retained_prefix
            else capsule.zero_end.new_zeros(capsule.zero_end.shape))
    incoming_tail = conv_history(conv_arena[slot]) if retained_prefix else None
    left, left_state, _ = run_gdn_span(
        layer, mixed_qkv[:left_rows], b[:left_rows], a[:left_rows], seed,
        incoming_tail, metadata, chunk, fused_gdn_gating, conv, chunk_meta_factory=chunk_meta_factory)
    start_right = capsule.transition @ left_state + capsule.zero_end
    right, final, tail = run_gdn_span(
        layer, mixed_qkv[left_rows:], b[left_rows:], a[left_rows:], start_right,
        capsule.conv_tail, metadata, chunk, fused_gdn_gating, conv,
        chunk_meta_factory=chunk_meta_factory)
    if prepared_slot is not None and prepared_slot.owner.qualify:
        values = dict(raw=mixed_qkv, left=left, left_state=left_state, transition=capsule.transition,
                      zero_end=capsule.zero_end, incoming=start_right, right=right, final=final, tail=tail)
        valid = torch.stack([x.isfinite().all() for x in values.values()]).tolist()
        if not all(valid):
            bad = [name for name, ok in zip(values, valid) if not ok]
            raise RuntimeError(f"nonfinite GDN {layer.prefix} spans {left_rows}/{total-left_rows}: {bad}")
    core_attn_out[:left_rows].copy_(left)
    core_attn_out[left_rows:].copy_(right)
    return PendingGDNSlot(
        provenance, metadata, slot, conv_arena, ssm_arena, tail, final,
        skipped, backend=backend,
    )


@torch.inference_mode()
def commit_gdn_slot(layer, pending, metadata, *, verify=False, retained_prefix=False):
    """Commit this transaction to the allocator's original physical slot once."""
    slot, conv, ssm = _c1_slot(layer, metadata, retained_prefix=retained_prefix)
    if (pending.committed or metadata is not pending.metadata or pending.provenance.layer_prefix != layer.prefix
            or slot != pending.slot or conv is not pending.conv_arena or ssm is not pending.ssm_arena
            or pending.state.shape != (1, ssm.shape[1], ssm.shape[3], ssm.shape[2])
            or pending.state.dtype != torch.float32 or pending.state.device != ssm.device
            or pending.conv_tail.shape != (_CONV_TAIL, conv.shape[2]) or pending.conv_tail.dtype != conv.dtype
            or pending.conv_tail.device != conv.device):
        raise RuntimeError("GDN physical slot ownership or commit layout changed")
    published = pending.state[0].transpose(-1, -2).contiguous().to(ssm.dtype)
    history = conv_history(conv[slot])
    history.copy_(pending.conv_tail)
    ssm[slot].copy_(published)
    pending.committed = True
    if pending.backend is not None:
        pending.backend.after_commit()
    readback = None
    if verify:
        readback = bool(torch.equal(history, pending.conv_tail) and torch.equal(ssm[slot], published))
        if not readback:
            raise RuntimeError("GDN physical slot readback disagrees with commit")
    return {"layer": layer.prefix, "tp_rank": pending.provenance.tp_rank, "state_slot": slot,
            "skipped_rows": pending.skipped_rows, "working_dtype": str(pending.state.dtype),
            "published_dtype": str(ssm.dtype), "readback_verified": readback}
