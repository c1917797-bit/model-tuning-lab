"""Restore same-position shared prefixes for the Ascend V1 hybrid runner.

Each TP rank owns a bounded set of immutable snapshots. A scheduler ticket
identifies the exact slot generation for a new request. Only the recurrent
state at an actual prefill boundary can be published.
"""
import ctypes
from dataclasses import dataclass
from functools import wraps
from hashlib import sha256
import json
import os
from pathlib import Path
import struct


MAX_TOKENS = 16384
SLOTS = 2
SLOT_BYTES = 512 * 1024**2


def require(cond, msg):
    if not cond:
        raise RuntimeError("HYPIC prefix: "+msg)


def ticket(rid):
    return sha256(rid.encode()).hexdigest()


@dataclass(frozen=True)
class Prefix:
    slot: int
    epoch: int
    prefix: str
    tokens: int


@dataclass
class Snapshot:
    key: Prefix
    tensors: dict
    checked: bool = False


@dataclass
class Action:
    key: Prefix
    hot: bool
    ids: list[str]


class Boundary:
    def __init__(self, runner):
        import torch
        from vllm.distributed import get_tp_group
        self.torch = torch
        self.runner = runner
        tp = get_tp_group()
        self.rank = tp.rank_in_group
        self.base = Path(os.environ["X_PREFIX_DIR"])
        self.tickets = self.base/"tickets"/str(self.rank)
        self.trace = os.environ.get("HYPIC_TRACE") == "1"
        self.entries = {}
        self.active = None
        dev = ctypes.c_int32(-1)
        logical = torch.npu.current_device()
        rc = ctypes.CDLL("libascendcl.so").aclrtGetPhyDevIdByLogicDevId(
            logical, ctypes.byref(dev))
        require(rc == 0 and dev.value >= 0 and 0 <= self.rank < tp.world_size, "device mapping")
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
        self.emit("init", physical=dev.value, logical=logical, world_size=tp.world_size, pid=os.getpid(),
                  graph=str(runner.compilation_config.cudagraph_mode),
                  code=sha256(Path(__file__).read_bytes()).hexdigest())

    def emit(self, event, **info):
        if self.trace or event == "init":
            self.log.write(json.dumps(dict(event=event, rank=self.rank, **info))+"\n")

    def consume(self, new, scheduled):
        path = self.tickets/ticket(new.req_id)
        try:
            raw = path.read_bytes()
        except FileNotFoundError:
            require(new.num_computed_tokens == 0, "missing prefix ticket")
            return None
        path.unlink()
        data = json.loads(raw)
        key = Prefix(data["slot"], data["epoch"], data["prefix"], data["tokens"])
        n = key.tokens
        require(type(key.slot) is int and 0 <= key.slot < SLOTS and
                type(key.epoch) is int and key.epoch > 0 and
                type(n) is int and 0 < n <= MAX_TOKENS and n % 128 == 0, "ticket geometry")
        ids = new.prompt_token_ids
        require(ids is not None and len(ids) >= n+2 and getattr(new, "lora_request", None) is None
                and not getattr(new, "mm_features", None) and getattr(new, "prompt_embeds", None) is None
                and sha256(struct.pack(f"<{n}I", *ids[:n])).hexdigest() == key.prefix,
                "unapproved input")
        entry = self.entries.get(key.slot)
        if data["mode"] == "hot":
            require(new.num_computed_tokens == n and 1 < scheduled <= len(ids)-n,
                    "invalid hot boundary")
            require(entry is not None and entry.key == key, "no cache for this slot generation")
            return Action(key, True, [new.req_id])
        require(data["mode"] == "cold" and new.num_computed_tokens == 0 and scheduled == n,
                "invalid cold boundary")
        require(entry is None or entry.key.epoch < key.epoch, "stale slot generation")
        return Action(key, False, [new.req_id])

    def execute(self, run, schedule, *args, **kwargs):
        if not schedule.scheduled_new_reqs:
            return run(schedule, *args, **kwargs)
        groups = {}
        for new in schedule.scheduled_new_reqs:
            action = self.consume(new, schedule.num_scheduled_tokens[new.req_id])
            if action is None:
                continue
            slot = action.key.slot
            if slot in groups:
                other = groups[slot]
                require(other.hot and action.hot and other.key == action.key, "conflicting slot")
                other.ids.append(new.req_id)
            else:
                groups[slot] = action
        if not groups:
            return run(schedule, *args, **kwargs)
        require(self.active is None, "parallel construction")
        self.active = list(groups.values())
        try:
            result = run(schedule, *args, **kwargs)
            require(self.active is None, "no boundary forward")
            return result
        finally:
            self.active = None

    def destinations(self, actions):
        from vllm.forward_context import get_forward_context
        meta = get_forward_context().attn_metadata
        batch = self.runner.input_batch
        rows = [batch.req_id_to_index[rid] for action in actions for rid in action.ids]
        lengths = [action.key.tokens for action in actions for _ in action.ids]
        hot = [action.hot for action in actions for _ in action.ids]
        require(len(set(rows)) == len(rows) and all(0 <= r < len(batch.num_computed_tokens_cpu) and
                int(batch.num_computed_tokens_cpu[r]) == (lengths[j] if hot[j] else 0)
                for j, r in enumerate(rows)), "logical row map")
        # Validate the union, even if rows refer to different prefix lengths
        # or a cold publication shares a forward pass with a hot restore.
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
                require([bool(initial[i]) for i in ix] == hot, "GDN initial state")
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
            require(size > 0 and all(n % size == 0 for n in lengths), "unaligned KV page")
            table = meta[module.layer_name].block_tables
            key = (table.data_ptr(), size, k.shape[0], tuple(table.stride()), tuple(table.shape))
            if key not in cache:
                counts = [n//size for n in lengths]
                pages = table[:max(rows)+1, :max(counts)]
                cpu = pages.tolist()
                all_pages = [int(b) for j, r in enumerate(rows) for b in cpu[r][:counts[j]]]
                require(len(all_pages) == sum(counts) == len(set(all_pages))
                        and 0 <= min(all_pages) <= max(all_pages) < k.shape[0], "invalid FA page table")
                cache[key] = [pages[r, :counts[j]].long().contiguous() for j, r in enumerate(rows)]
            mapping[module] = cache[key]
        return mapping

    def publish(self, key, rid, dest):
        size = sum(t[0].numel()*t.element_size()*len(dest[layer][0])
                   for layer in self.fa for t in layer.kv_cache)
        size += sum(t[0].numel()*t.element_size() for layer in self.gdn for t in layer.kv_cache)
        require(0 < size <= SLOT_BYTES, "cache capacity")
        saved = {}
        for layer in self.fa:
            saved[layer] = tuple(t.index_select(0, dest[layer][0]) for t in layer.kv_cache)
        for layer in self.gdn:
            saved[layer] = tuple(t[dest[layer][0]].clone() for t in layer.kv_cache)
        require(len(saved) == 64, "cache coverage")
        self.torch.npu.synchronize()
        self.entries[key.slot] = Snapshot(key, saved)
        self.emit("publish", request=ticket(rid), nbytes=size, **vars(key),
                  shapes=[[list(t.shape) for t in saved[x]] for x in (self.fa[0], self.gdn[0])])
        ready = self.base/f"slot-{key.slot}-rank-{self.rank}.ready"
        temp = ready.with_suffix(".building")
        with temp.open("x", encoding="ascii") as f:
            f.write(str(key.epoch))
        temp.replace(ready)

    def restore_attention(self, saved, length, dest):
        # Use the same paged KV writer as the model. The same destination
        # table is shared by many layers, so expand its pages only once.
        from vllm_ascend.device.device_op import DeviceOperator

        offsets = self.torch.arange(128, dtype=self.torch.int32, device=self.runner.device)
        slots = {}
        for layer in self.fa:
            k, v = layer.kv_cache
            require(k.shape[1:] == v.shape[1:] == (128, 1, 256)
                    and k.dtype == v.dtype == self.torch.bfloat16, "native KV geometry")
            source_k, source_v = saved[layer]
            key = source_k.view(length, 1, 256)
            value = source_v.view(length, 1, 256)
            for pages in dest[layer]:
                if id(pages) not in slots:
                    slots[id(pages)] = (pages.int()[:, None]*128 + offsets).reshape(-1)
                DeviceOperator.reshape_and_cache(key=key, value=value, key_cache=k,
                                                 value_cache=v, slot_mapping=slots[id(pages)])

    def restore(self, key, ids, dest):
        entry = self.entries[key.slot]
        require(entry.key == key, "changed slot")
        saved = entry.tensors
        device = self.fa[0].kv_cache[0].device.type
        if device == "npu":
            self.restore_attention(saved, key.tokens, dest)
        else:
            # Offline CPU test oracle.
            require(device == "cpu", "unsupported KV device")
            for layer in self.fa:
                for t, src in zip(layer.kv_cache, saved[layer], strict=True):
                    for pages in dest[layer]:
                        t.index_copy_(0, pages, src)
        for layer in self.gdn:
            for t, src in zip(layer.kv_cache, saved[layer], strict=True):
                for slot in dest[layer]:
                    t[slot].copy_(src)
        # Read back the first restore of *each generation*, before suffix mutation.
        if not entry.checked:
            checks = []
            for layer in self.fa+self.gdn:
                d = dest[layer][0]
                for t, src in zip(layer.kv_cache, saved[layer], strict=True):
                    value = t.index_select(0, d) if layer in self.fa else t[d]
                    checks.append((value == src).all())
            require(len(checks) == 128 and self.torch.stack(checks).all().item(), "readback")
            entry.checked = True
            self.emit("readback", request=ticket(ids[0]), checked=len(checks), **vars(key))
        if self.trace:
            self.emit("restore", requests=list(map(ticket, ids)), **vars(key),
                      kv_writer="reshape_and_cache" if device == "npu" else "test_oracle",
                      kv=len(self.fa), recurrent=len(self.gdn), conv=len(self.gdn))

    def forward(self, call, *args, **kwargs):
        if self.active is None:
            return call(*args, **kwargs)
        actions = self.active
        self.active = None
        mapping = self.destinations(actions)
        offset = 0
        pending = []
        for action in actions:
            end = offset + len(action.ids)
            dest = {layer: rows[offset:end] for layer, rows in mapping.items()}
            offset = end
            if action.hot:
                self.restore(action.key, action.ids, dest)
            else:
                # The scheduler will not reuse the previous generation once
                # a cold ticket was sent. Free it before allocating new state.
                self.entries.pop(action.key.slot, None)
                pending.append((action.key, action.ids[0], dest))
        result = call(*args, **kwargs)
        for key, rid, dest in pending:
            self.publish(key, rid, dest)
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
