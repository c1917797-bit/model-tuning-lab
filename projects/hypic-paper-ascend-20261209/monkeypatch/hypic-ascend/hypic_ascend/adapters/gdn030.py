"""vLLM-Ascend 0.30 non-speculative prefill bridge.

A draft token extends the convolution cache, not the Conv4 kernel history.
The native runner owns all speculative rows and their acceptance/copy logic.
"""

from contextlib import contextmanager, ExitStack
from functools import wraps
from threading import get_ident


@contextmanager
def _watch(owner, name, packets):
    """Temporarily tap one pinned kernel, retaining its original descriptor."""
    original = getattr(owner, name)
    namespace = vars(owner)
    had_local = name in namespace
    saved = namespace.get(name)
    thread = get_ident()

    @wraps(original)
    def observed(*args, **kwargs):
        if get_ident() == thread:
            # The three supported call sites pass named tensors before the
            # device adapter normalizes q/k and transposes to its own layout.
            packets.append({key: kwargs[key] for key in ("q", "k", "v", "g", "beta")})
        return original(*args, **kwargs)

    setattr(owner, name, staticmethod(observed) if isinstance(owner, type) else observed)
    try:
        yield
    finally:
        if had_local:
            setattr(owner, name, saved)
        else:
            delattr(owner, name)


@contextmanager
def observe_warm_inputs(native, capture):
    """Run the actual native prefill once and observe its selected path.

    Uninstall the taps before computing the two capsule seeds. Otherwise the
    capsule's own kernel calls would be mistaken for additional warm rows.
    The owner serializes forwards per TP worker and admits one warm request.
    """
    packets = []
    with ExitStack() as stack:
        stack.enter_context(_watch(native, "chunk_gated_delta_rule", packets))
        if hasattr(native, "_get_packed_conv_weights"):
            stack.enter_context(_watch(native.DeviceOperator, "fla_gdn_prefill", packets))
            stack.enter_context(_watch(native.AscendGatedDeltaNetAttention,
                                       "_chunk_gated_delta_rule_fused", packets))
        yield
    if len(packets) != 1:
        raise RuntimeError(f"expected exactly one native GDN warm prefill, saw {len(packets)}")
    capture(**packets[0])


class Prefill030:
    """Bind the device-specific prefill ops once, outside the layer loop."""

    def __init__(self, native):
        self.native = native
        profile = native.get_current_hardware_profile()
        self.fla = (native._get_fla_gdn_prefill_op()
                    if profile.supports(native.HardwareCapability.FLA_GDN_PREFILL) else None)

    def before_layer(self, prefix):
        self.native.wait_for_kv_layer_from_connector(prefix)
        self.native.record_attention_compute_start()

    def after_commit(self):
        self.native.maybe_save_kv_layer_to_connector("", [])

    def conv_qkv(self, layer, raw, tail, query, index, mode):
        # Use the same nonzero slot and Conv4 state width as native prefill.
        scratch = raw.new_zeros((2, 3 + layer.num_spec, raw.shape[1]))
        if tail is not None:
            scratch[1, :3].copy_(tail)
        if layer.head_k_dim != layer.head_v_dim or layer.head_k_dim % 16:
            raise ValueError("Qwen prefill needs equal, 16-aligned GDN head widths")
        nk, nv = layer.num_k_heads // layer.tp_size, layer.num_v_heads // layer.tp_size
        packed = self.native._get_packed_conv_weights(layer)
        out = self.native.causal_conv1d_fn(
            raw, packed, layer.conv1d.bias, conv_states=scratch,
            query_start_loc=query, cache_indices=index + 1, has_initial_state=mode,
            activation="silu" if layer.activation else None, pad_slot_id=self.native.PAD_SLOT_ID,
            null_block_id=0, head_num=2 * nk + nv,
        )
        return self.native._split_head_first_conv_output(out, nk, nv), scratch[1, :3]

    def chunk(self, *, q, k, v, g, beta, initial_state, prebuilt_meta, **unused):
        # The FLA facade accepts the native state layout [B,H,V,K].
        # HYPIC composes transitions in [B,H,K,V]. Keep both seeds FP32.
        out, state = self.native.DeviceOperator.fla_gdn_prefill(
            q=q, k=k, v=v, g=g, beta=beta,
            initial_state=initial_state.transpose(-1, -2).contiguous(),
            scale=k.shape[-1] ** -0.5, prebuilt_meta=prebuilt_meta, fused_fwd=self.fla,
        )
        return out, state.transpose(-1, -2).contiguous()
