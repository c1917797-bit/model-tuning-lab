"""Diagnostic only: use one paged TND FIA, writing into the existing output."""
from functools import wraps
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path


BACKEND_SHA = "bea4e410f797557e29cedbb495024147606e74b0e056d725194760ca69296eba"
ADAPTOR_SHA = "f4392f346816c85f138d7e033a924c6b628ae684cd4fcd7a6d8818518351b5c9"


def require(ok, label):
    if not ok:
        raise RuntimeError("attention prefill: " + label)


def file_sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def args_for_fia(layer, query, key, value, meta, output, cache, torch):
    """Same A2 score arguments as the 0.30 BaseDeviceAdaptor, no KV writes."""
    n = meta.actual_seq_lengths_q[-1]
    if (n != meta.num_actual_tokens or n <= 0 or output is None or
            query.shape[0] < n or output.shape[0] < n or
            tuple(query.shape[1:]) != (6, 256) or tuple(output.shape[1:]) != (6, 256) or
            not output.is_contiguous() or output.dtype != torch.bfloat16 or
            query.device != output.device or query.dtype != output.dtype):
        return None
    k, v, page, table, kv_lens = layer._get_fia_params(key, value, meta, cache)
    if (page not in (128, 896) or k.shape != v.shape or k.shape[-2] != page or
            table is None or meta.attn_mask is None or
            len(kv_lens) != len(meta.actual_seq_lengths_q) or
            k.dtype != query.dtype or v.dtype != query.dtype):
        return None
    dest_storage = output.untyped_storage().data_ptr()
    if any(t.untyped_storage().data_ptr() == dest_storage for t in (query, k, v, table, meta.attn_mask)):
        return None
    return dict(query=query[:n], key=k, value=v, atten_mask=meta.attn_mask,
                block_table=table, input_layout="TND", block_size=page,
                actual_seq_lengths=meta.actual_seq_lengths_q, actual_seq_lengths_kv=kv_lens,
                num_key_value_heads=layer.num_kv_heads, num_heads=layer.num_heads,
                scale=layer.scale, sparse_mode=3)


def direct(args, dest, torch, ops):
    # Match the backend's full_graph_fia out ABI. No persistent workspace,
    # global torch_npu hook, copied cache, or separate decode reduction.
    workspace = ops._npu_fused_infer_attention_score_get_max_workspace(**args)
    lse = torch.empty(1, dtype=dest.dtype, device=dest.device)
    address = dest.data_ptr()
    result, _ = ops.npu_fused_infer_attention_score.out(
        **args, workspace=workspace, out=[dest, lse])
    require(result.data_ptr() == address == dest.data_ptr() and
            result.shape == dest.shape and result.dtype == dest.dtype, "out buffer changed")
    return workspace.numel() * workspace.element_size() if torch.is_tensor(workspace) else None


class Probe:
    def __init__(self, mode, torch, ops, emit):
        self.mode, self.torch, self.ops, self.emit = mode, torch, ops, emit
        self.checked = set()

    def invoke(self, layer, query, key, value, meta, output, cache, original):
        phase = "mixed" if meta.num_decodes else "prefill"
        if self.mode == "verify" and phase != "mixed":
            return original()
        if self.mode == "shadow" and phase in self.checked:
            return original()
        args = args_for_fia(layer, query, key, value, meta, output, cache, self.torch)
        if args is None:
            if "skip" not in self.checked:
                self.emit(dict(event="skip", phase=phase, state=str(meta.attn_state),
                               q=list(query.shape), out=list(output.shape) if output is not None else None,
                               tokens=meta.num_actual_tokens, cumulative=meta.actual_seq_lengths_q[-1]))
                self.checked.add("skip")
            require(self.mode != "verify", "unverified mixed call")
            return original()
        n = meta.num_actual_tokens
        ref = original() if self.mode == "shadow" else None
        if self.mode == "verify":
            scratch = self.torch.empty_like(output)
            ref = original(scratch)
            require(ref is scratch and scratch.data_ptr() != output.data_ptr(), "reference alias")
        dest = self.torch.empty_like(output[:n]) if self.mode == "shadow" else output[:n]
        workspace = direct(args, dest, self.torch, self.ops)
        exact = None
        if self.mode in ("shadow", "verify"):
            require(self.mode == "verify" or ref is output, "unexpected return buffer")
            exact = self.torch.equal(ref[:n].view(self.torch.int16), dest.view(self.torch.int16))
            self.checked.add(phase)
        self.emit(dict(event=self.mode, phase=phase, prefills=int(meta.num_prefills),
                       decodes=int(meta.num_decodes), rows=int(n), kv_max=int(max(args["actual_seq_lengths_kv"])),
                       bf16_words=dest.numel(), page=int(args["block_size"]),
                       workspace_bytes=workspace, exact=exact))
        require(exact is not False, "native and out BF16 bits differ")
        return output


def register():
    path = os.environ.get("Q38_ATTN_TRACE")
    if not path:
        return
    mode = os.environ.get("Q38_ATTN_MODE", "shadow")
    directory = Path(path)
    require(mode in ("shadow", "verify", "direct") and directory.is_absolute() and directory.is_dir(), "configuration")
    require(all(version(p).split("+")[0] == "0.30.0" for p in ("vllm", "vllm-ascend")) and
            version("torch-npu") == "2.10.0.post7", "versions")
    import torch
    import torch_npu
    from vllm.distributed import get_tp_group
    from vllm_ascend.attention import attention_v1 as backend
    from vllm_ascend.device import device_op
    require(file_sha(backend.__file__) == BACKEND_SHA and file_sha(device_op.__file__) == ADAPTOR_SHA,
            "upstream source drift")
    impl = backend.AscendAttentionBackendImpl
    native = impl.forward_fused_infer_attention
    if getattr(native, "_q38_attention_prefill", False):
        return
    require(backend.DeviceOperator is device_op.BaseDeviceAdaptor and
            not backend.envs_vllm.VLLM_BATCH_INVARIANT and
            not backend.get_current_hardware_profile().supports(
                backend.HardwareCapability.CHUNKED_PREFILL_PHASE_SPLIT), "unsupported FIA dispatch")
    probe = None

    @wraps(native)
    def apply(self, query, key, value, attn_metadata, output, kv_cache=None):
        nonlocal probe
        def original(target=output):
            return native(self, query, key, value, attn_metadata, target, kv_cache)
        m = attn_metadata
        state = backend.AscendAttentionState
        if (type(self) is not impl or backend._EXTRA_CTX.capturing or backend._EXTRA_CTX.is_draft_model
                or not m.num_prefills or m.attn_state not in (state.ChunkedPrefill, state.PrefillCacheHit)
                or not m.causal or self.sinks is not None or self.sliding_window is not None
                or self.enable_c8_quant or self.pcp_enabled
                or self.kv_sharing_target_layer_name is not None
                or (self.num_heads, self.num_kv_heads, self.head_size) != (6, 1, 256)
                or query.device.type != "npu"):
            if (mode == "verify" and not backend._EXTRA_CTX.capturing and
                    not backend._EXTRA_CTX.is_draft_model and m.num_prefills and m.num_decodes):
                raise RuntimeError("attention prefill: unsupported mixed dispatch")
            return original()
        if probe is None:
            group = get_tp_group()
            rank = group.rank_in_group
            require(group.world_size == 4 and 0 <= rank < 4, "TP4")
            stream = (directory / f"rank-{rank}.jsonl").open("x", encoding="utf-8", buffering=65536)
            count = 0
            def emit(row):
                nonlocal count
                if row["event"] in ("verify", "direct"):
                    count += 1
                flush = count % 16 == 0 or row.get("exact") is False or row["event"] == "skip"
                print(json.dumps(dict(rank=rank, **row), allow_nan=False), file=stream, flush=flush)
            emit(dict(event="init", mode=mode, pid=os.getpid(), plugin_sha=file_sha(__file__),
                      backend_sha=BACKEND_SHA, adaptor_sha=ADAPTOR_SHA))
            probe = Probe(mode, torch, torch_npu, emit)
        return probe.invoke(self, query, key, value, m, output, kv_cache, original)

    apply._q38_attention_prefill = True
    impl.forward_fused_infer_attention = apply
