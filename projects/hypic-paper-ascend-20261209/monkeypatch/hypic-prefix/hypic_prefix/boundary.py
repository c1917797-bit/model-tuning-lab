"""State at a zero-offset document boundary, specialized for Qwen3.8 TP4.

For an empty incoming state the affine recurrence reduces to its additive
term. The attention positions are unchanged. Cache one device-local copy
per layer and write it into native request pages *before* suffix evaluation.
"""
import ctypes
from functools import wraps
from hashlib import sha256
import json
import os
from pathlib import Path
import struct


LENGTH = 16384


def require(cond, msg):
    if not cond:
        raise RuntimeError("HYPIC prefix: "+msg)


def ticket(rid):
    return sha256(rid.encode()).hexdigest()


class Boundary:
    def __init__(self, runner):
        import torch
        from vllm.distributed import get_tp_group
        self.torch = torch
        self.runner = runner
        tp = get_tp_group()
        self.rank = tp.rank_in_group
        self.base = Path(os.environ["X_PREFIX_DIR"])
        self.key = os.environ["X_PREFIX_SHA"]
        self.payload = None
        self.active = None
        self.first = True
        dev = ctypes.c_int32(-1)
        rc = ctypes.CDLL("libascendcl.so").aclrtGetPhyDevIdByLogicDevId(
            torch.npu.current_device(), ctypes.byref(dev))
        require(rc == 0 and dev.value == self.rank+2 and tp.world_size == 4, "physical device")
        require(runner.speculative_config is None and not runner.cache_config.enable_prefix_caching
                and runner.cache_config.mamba_cache_mode == "none", "MTP/APC must be off")
        p = runner.vllm_config.parallel_config
        require(p.pipeline_parallel_size == p.data_parallel_size == 1, "unsupported distributed layout")
        model = getattr(runner.model, "language_model", runner.model)
        layers = tuple(model.model.layers)
        self.fa = [x.self_attn.attn for x in layers if x.layer_type == "full_attention"]
        self.gdn = [x.linear_attn for x in layers if x.layer_type == "linear_attention"]
        require((len(layers), len(self.fa), len(self.gdn)) == (64, 16, 48), "layer counts")
        self.log = (self.base/f"worker-{self.rank}.jsonl").open("x", buffering=1)
        self.emit("init", physical=dev.value, pid=os.getpid(), graph=str(runner.compilation_config.cudagraph_mode),
                  code=sha256(Path(__file__).read_bytes()).hexdigest())

    def emit(self, event, **info):
        self.log.write(json.dumps(dict(event=event, rank=self.rank, **info))+"\n")

    def execute(self, run, schedule, *args, **kwargs):
        if not schedule.scheduled_new_reqs:
            return run(schedule, *args, **kwargs)
        hot, cold = [], []
        for new in schedule.scheduled_new_reqs:
            rid = new.req_id
            path = self.base/"tickets"/ticket(rid)
            tokens = new.prompt_token_ids
            scheduled = schedule.num_scheduled_tokens[rid]
            if new.num_computed_tokens:
                require(new.num_computed_tokens == LENGTH and path.read_text().strip() == self.key,
                        "unexpected precomputed prefix")
                require(self.payload is not None and scheduled > 1, "no cache or single-token hot slice")
                hot.append(rid)
            elif (self.payload is None and scheduled == LENGTH and tokens is not None
                  and len(tokens) == LENGTH*2 and getattr(new, "lora_request", None) is None
                  and not getattr(new, "mm_features", None) and getattr(new, "prompt_embeds", None) is None
                  and sha256(struct.pack("<16384I", *tokens[:LENGTH])).hexdigest() == self.key):
                cold.append(rid)
            else:
                require(not path.exists(), "orphan ticket")
                continue
            require(len(tokens) == LENGTH*2 and
                    sha256(struct.pack("<16384I", *tokens[:LENGTH])).hexdigest() == self.key, "unapproved input")
        if not hot and not cold:
            return run(schedule, *args, **kwargs)
        require(not (hot and cold) and self.active is None, "parallel construction")
        self.active = (hot, cold[:1])
        try:
            result = run(schedule, *args, **kwargs)
            require(self.active is None, "no boundary forward")
            return result
        finally:
            self.active = None

    def destinations(self, ids, restoring):
        from vllm.forward_context import get_forward_context
        meta = get_forward_context().attn_metadata
        batch = self.runner.input_batch
        rows = [batch.req_id_to_index[rid] for rid in ids]
        require(len(set(rows)) == len(rows) and all(int(batch.num_computed_tokens_cpu[r]) ==
                (LENGTH if restoring else 0) for r in rows), "logical row map")
        mapping = {}
        cache = {}
        for module in self.gdn:
            g = meta[module.prefix]
            require(not g.num_spec_decodes and g.prefill_state_indices is not None, "GDN absent")
            ix = [r-g.num_decodes for r in rows]
            require(all(0 <= i < g.num_prefills for i in ix), "non-prefill row")
            if id(g) not in cache:
                slots = g.prefill_state_indices.reshape(-1).tolist()
                initial = g.prefill_has_initial_state.reshape(-1).tolist()
                require(all(bool(initial[i]) == restoring for i in ix), "GDN initial state")
                dst = [int(slots[i]) for i in ix]
                require(len(set(dst)) == len(dst) and min(dst) >= 0, "aliased GDN")
                cache[id(g)] = dst
            require(len(module.kv_cache) == 2 and
                    all(max(cache[id(g)]) < tensor.shape[0] for tensor in module.kv_cache),
                    "GDN slot exceeds state pool")
            mapping[module] = cache[id(g)]
        for module in self.fa:
            k, v = module.kv_cache
            require(k.shape == v.shape and k.ndim == 4 and k.shape[-1] == 256
                    and 1 in k.shape[1:3], f"unexpected KV layout {k.shape}")
            size = k[0].numel()//256
            require(size > 0 and LENGTH % size == 0, "unaligned KV page")
            table = meta[module.layer_name].block_tables
            key = (table.data_ptr(), size, k.shape[0], tuple(table.stride()), tuple(table.shape))
            if key not in cache:
                pages = table[:max(rows)+1, :LENGTH//size]
                cpu = pages.tolist()
                all_pages = [int(b) for r in rows for b in cpu[r]]
                require(len(all_pages) == len(ids)*(LENGTH//size) == len(set(all_pages))
                        and 0 <= min(all_pages) <= max(all_pages) < k.shape[0], "invalid FA page table")
                cache[key] = [pages[r].long().contiguous() for r in rows]
            mapping[module] = cache[key]
        return mapping

    def publish(self, rid, dest):
        saved = {}
        for layer in self.fa:
            saved[layer] = tuple(t.index_select(0, dest[layer][0]) for t in layer.kv_cache)
        for layer in self.gdn:
            saved[layer] = tuple(t[dest[layer][0]].clone() for t in layer.kv_cache)
        size = sum(t.numel()*t.element_size() for group in saved.values() for t in group)
        require(len(saved) == 64 and 0 < size < 768*1024**2, "cache capacity")
        self.torch.npu.synchronize()
        self.payload = saved
        self.emit("publish", request=ticket(rid), prefix=self.key, nbytes=size,
                  shapes=[[list(t.shape) for t in saved[x]] for x in (self.fa[0], self.gdn[0])])
        temp = self.base/f"rank-{self.rank}.building"
        with temp.open("x") as f:
            f.write(self.key)
        temp.rename(self.base/f"rank-{self.rank}.ready")

    def restore_attention(self, dest):
        # Use the same paged KV writer as the model. The same destination
        # table is shared by many layers, so expand its pages only once.
        from vllm_ascend.device.device_op import DeviceOperator

        offsets = self.torch.arange(128, dtype=self.torch.int32, device=self.runner.device)
        slots = {}
        for layer in self.fa:
            k, v = layer.kv_cache
            require(k.shape[1:] == v.shape[1:] == (128, 1, 256)
                    and k.dtype == v.dtype == self.torch.bfloat16, "native KV geometry")
            source_k, source_v = self.payload[layer]
            key = source_k.view(LENGTH, 1, 256)
            value = source_v.view(LENGTH, 1, 256)
            for pages in dest[layer]:
                if id(pages) not in slots:
                    slots[id(pages)] = (pages.int()[:, None]*128 + offsets).reshape(-1)
                DeviceOperator.reshape_and_cache(key=key, value=value, key_cache=k,
                                                 value_cache=v, slot_mapping=slots[id(pages)])

    def restore(self, ids, dest):
        device = self.fa[0].kv_cache[0].device.type
        if device == "npu":
            self.restore_attention(dest)
        else:
            # Offline CPU test oracle.
            require(device == "cpu", "unsupported KV device")
            for layer in self.fa:
                for t, saved in zip(layer.kv_cache, self.payload[layer], strict=True):
                    for pages in dest[layer]:
                        t.index_copy_(0, pages, saved)
        for layer in self.gdn:
            for t, saved in zip(layer.kv_cache, self.payload[layer], strict=True):
                for slot in dest[layer]:
                    t[slot].copy_(saved)
        # One real restore per rank is read back before the suffix can mutate it.
        if self.first:
            checks = []
            for layer in self.fa+self.gdn:
                d = dest[layer][0]
                for t, saved in zip(layer.kv_cache, self.payload[layer], strict=True):
                    value = t.index_select(0, d) if layer in self.fa else t[d]
                    checks.append((value == saved).all())
            require(len(checks) == 128 and self.torch.stack(checks).all().item(), "readback")
            self.first = False
            self.emit("readback", request=ticket(ids[0]), checked=len(checks))
        self.emit("restore", requests=list(map(ticket, ids)), prefix=self.key, tokens=LENGTH,
                  kv_writer="reshape_and_cache" if device == "npu" else "test_oracle",
                  kv=len(self.fa), recurrent=len(self.gdn), conv=len(self.gdn))

    def forward(self, call, *args, **kwargs):
        if self.active is None:
            return call(*args, **kwargs)
        hot, cold = self.active
        self.active = None
        dest = self.destinations(hot or cold, bool(hot))
        if hot:
            self.restore(hot, dest)
        result = call(*args, **kwargs)
        if cold:
            self.publish(cold[0], dest)
        return result


def attach(runner):
    if hasattr(runner, "_hypic_prefix"):
        return
    bridge = Boundary(runner)
    execute, forward = runner.execute_model, runner._model_forward

    @wraps(execute)
    def run(scheduler_output, *args, **kwargs):
        return bridge.execute(execute, scheduler_output, *args, **kwargs)

    @wraps(forward)
    def call(*args, **kwargs):
        return bridge.forward(forward, *args, **kwargs)

    runner._hypic_prefix = bridge
    runner.execute_model, runner._model_forward = run, call
