"""Instrument CPU wall time, including device waits; no kernel-time claim."""

import functools
import json
import os
from pathlib import Path
import time


_active = None


def measured(fn, category, layer=None):
    @functools.wraps(fn)
    def call(*args, **kwargs):
        frame = _active
        if frame is None:
            return fn(*args, **kwargs)
        start = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            frame["events"].append({"category": category, "layer": layer,
                                    "cpu_wall_seconds": time.perf_counter() - start})
    return call


def register():
    root = os.environ.get("HYPIC_PHASE_PROFILE_ROOT")
    if not root:
        return
    from vllm_hypic_batch import BatchHYPIC
    from vllm_ascend.worker.worker import NPUWorker

    old_forward = BatchHYPIC.forward

    @functools.wraps(old_forward)
    def forward(self, *args, **kwargs):
        global _active
        w = self.worker
        if w.schedule is None:
            return old_forward(self, *args, **kwargs)
        if _active is not None:
            raise RuntimeError("nested profiling frame")
        frame = {"scope": "instrumented_cpu_wall_including_device_waits", "rank": w.rank,
                 "serving_pid": os.getpid(), "source_sha256": w.provenance.producer_sha256,
                 "scheduled_tokens": dict(w.schedule.num_scheduled_tokens), "events": []}
        _active = frame
        start = time.perf_counter()
        try:
            return old_forward(self, *args, **kwargs)
        finally:
            frame["forward_cpu_seconds"] = time.perf_counter() - start
            _active = None
            path = Path(root)
            path.mkdir(parents=True, exist_ok=True)
            with (path / f"phase-{w.rank}.jsonl").open("a", encoding="utf-8") as file:
                file.write(json.dumps(frame) + "\n")

    BatchHYPIC.forward = forward
    BatchHYPIC.prepare = measured(BatchHYPIC.prepare, "prepare")
    for name in ("gdn_hook", "fa_hook"):
        original = getattr(BatchHYPIC, name)

        def factory(self, index, *args, _original=original, _category=name, **kwargs):
            wrap = _original(self, index, *args, **kwargs)
            return lambda previous: measured(wrap(previous), _category, index)

        setattr(BatchHYPIC, name, factory)

    previous_load = NPUWorker.load_model

    @functools.wraps(previous_load)
    def load(worker, *args, **kwargs):
        result = previous_load(worker, *args, **kwargs)
        import torch
        import torch_npu
        from vllm_ascend.ops import gdn as native_gdn
        import vllm_hypic_gdn as hot_gdn
        import vllm_hypic_batch as batch

        for owner, name, category in (
            (native_gdn.AscendGatedDeltaNetAttention, "_forward_core", "native_gdn"),
            (native_gdn, "chunk_gated_delta_rule", "native_chunk"),
            (hot_gdn, "_c1_slot", "slot_read"),
            (hot_gdn, "_native_conv", "hot_conv"),
            (hot_gdn, "commit_gdn_slot", "commit"),
            (batch, "native_decode_view", "decode_metadata"),
            (batch, "native_prefill_view", "prefill_metadata"),
            (torch.ops._C_ascend, "npu_causal_conv1d_custom", "conv_operator"),
            (torch_npu, "npu_fused_infer_attention_score", "fia_operator"),
        ):
            setattr(owner, name, measured(getattr(owner, name), category))
        return result

    NPUWorker.load_model = load
