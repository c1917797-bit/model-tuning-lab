"""Honor padded hybrid-cache block strides at the native Conv4 operator ABI."""

import torch


def install_conv_stride_bridge():
    namespace = torch.ops._C_ascend
    original = namespace.npu_causal_conv1d_custom
    if getattr(original, "_hypic_stride_bridge", False):
        return

    def call(*args, **kwargs):
        arena = kwargs.get("conv_state")
        indices = kwargs.get("cache_indices_opt")
        if arena is None or indices is None or (arena.is_contiguous() and arena.storage_offset() == 0):
            return original(*args, **kwargs)
        if arena.ndim != 3 or arena.stride(-1) != 1 or arena.stride(-2) != arena.shape[-1]:
            raise RuntimeError("unsupported Conv state inner layout")
        valid = indices >= 0
        selected = indices[valid].long().unique(sorted=True)
        if selected.numel() == 0:
            return original(*args, **kwargs)
        if bool((selected >= arena.shape[0]).any().item()):
            raise RuntimeError("native Conv cache index exceeds the active arena")
        remapped = indices.clone()
        remapped[valid] = torch.searchsorted(selected, indices[valid].long()).to(indices.dtype)
        scratch = arena.index_select(0, selected).contiguous()
        result = original(*args, **{**kwargs, "conv_state": scratch, "cache_indices_opt": remapped})
        arena.index_copy_(0, selected, scratch)
        return result

    call._hypic_stride_bridge = True
    namespace.npu_causal_conv1d_custom = call
