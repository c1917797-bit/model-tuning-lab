"""Runtime bridge shared by reviewed vLLM-Ascend adapters."""

from contextlib import contextmanager
import ctypes
from dataclasses import dataclass, field
import hashlib
import inspect
from ..plugin import source_hash
from ..adapters.v023 import GRAPH as NATIVE_GRAPH_SHA256
import json
import os
from pathlib import Path
from types import MethodType

from .plan import CacheProvenance, ReuseBody, SegmentHit, build_prefill_plan, segment_digest
from .cache import CapsuleStore, capsule_storage_bytes


@dataclass(frozen=True)
class Request:
    request_id: str
    probe_id: str
    ids: tuple
    mode: str
    start: int
    length: int
    cached_prefix: int
    stage_end: int


def select_request(schedule, worker):
    rows = schedule.scheduled_new_reqs
    if len(rows) != 1 or len(schedule.num_scheduled_tokens) != 1:
        return None
    row = rows[0]
    params = row.sampling_params
    extra = getattr(params, "extra_args", None) or {}
    probe = extra.get("hypic_probe_id")
    if params is None or extra.get("hypic_mode") == "off":
        return None
    ids = tuple(row.prompt_token_ids or ())
    mode = extra.get("hypic_mode", "hit" if "hypic_segment_start" in extra else "auto")
    if mode == "auto" and not worker.capsules.entries and not worker.public:
        return None
    if mode == "auto" and worker.public and 8 < len(ids) <= worker.limit and segment_digest(ids) in worker.public:
        mode = "warm"
    if mode == "warm" and (len(ids) <= 8 or len(ids) > worker.limit or
                           not worker.trusted and segment_digest(ids) not in worker.public):
        return None
    if probe is None:
        probe = hashlib.sha256(row.req_id.encode()).hexdigest()
    start = extra.get("hypic_segment_start", 0)
    length = extra.get("hypic_segment_length", len(ids))
    prefix = row.num_computed_tokens
    if ((prefix and (not worker.allow_native_prefix or mode == "warm" or prefix % 128))
            or not 0 < schedule.num_scheduled_tokens.get(row.req_id, 0) <= len(ids) - prefix
            or schedule.scheduled_encoder_inputs
            or row.mm_features or row.prompt_embeds is not None or row.lora_request is not None
            or getattr(params, "prompt_logprobs", None) is not None
            or getattr(params, "logprobs", None) is not None
            or not isinstance(probe, str) or not probe or len(probe) > 160
            or type(start) is not int or type(length) is not int or length <= 8
            or getattr(row, "cache_salt", None) is not None
            or mode not in ("warm", "hit", "auto")):
        return None
    if mode == "warm" and (start != 0 or length != len(ids)):
        return None
    if mode == "hit" and not 0 < start < start + length < len(ids):
        return None
    if mode == "auto":
        start = prefix
    if prefix > start:
        return None
    return Request(row.req_id, probe, ids, mode, start, length, prefix,
                   prefix + schedule.num_scheduled_tokens[row.req_id])


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def route_signature(probe, entry_digest):
    raw = hashlib.sha256((probe + "\0" + entry_digest).encode()).digest()
    return [int.from_bytes(raw[i:i + 4], "little", signed=True) for i in range(0, 16, 4)]


def cache_digest(*tensors):
    import torch

    digest = hashlib.sha256()
    for tensor in tensors:
        value = tensor.detach().contiguous().cpu()
        digest.update(str((tuple(value.shape), value.dtype)).encode("ascii") + b"\0")
        digest.update(value.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


@dataclass
class Capsule:
    digest: str
    ids: tuple
    fa: dict = field(default_factory=dict)
    gdn: dict = field(default_factory=dict)
    hidden: list = field(default_factory=list)


def fa_cache(attn):
    cache = attn.kv_cache
    return cache[0], cache[1]


def indices(meta):
    values = meta.prefill_state_indices
    if values is None or values.numel() != 1:
        raise ValueError("one native GDN prefill slot is required")
    return int(values.flatten()[0].item())


def kernel_page_row(meta, length):
    block_count = (length + 127) // 128
    return tuple(int(page) for page in meta.block_tables[0, :block_count].tolist())


class WorkerHYPIC:
    def __init__(self, runner, config):
        import torch
        from vllm.distributed import get_tp_group
        from vllm.forward_context import get_forward_context
        from vllm_ascend.attention.attention_mask import AttentionMaskBuilder
        from .gdn import make_native_chunk_meta_factory

        self.modern = config["adapter"] == "0.30.0"
        self.mtp = config["mtp"]
        self.public = config["public"]
        self.trusted = config["trusted"]
        self.torch = torch
        self.runner = runner
        self.group = get_tp_group()
        self.rank = self.group.rank_in_group
        physical = ctypes.c_int32(-1)
        aclrt = ctypes.CDLL("libascendcl.so")
        if aclrt.aclrtGetPhyDevIdByLogicDevId(torch.npu.current_device(), ctypes.byref(physical)) != 0:
            raise RuntimeError("HYPIC could not bind the actual Ascend device")
        self.physical = physical.value
        if self.physical < 0 or (config["physical_npus"] is not None
                                 and self.physical != config["physical_npus"][self.rank]):
            raise RuntimeError("HYPIC TP4 rank-to-device mapping differs from MAIN")
        self.forward_context = get_forward_context
        self.AttentionMaskBuilder = AttentionMaskBuilder
        self.chunk_metadata = make_native_chunk_meta_factory(runner.vllm_config)
        self.provenance = CacheProvenance(config["model_revision"], config["tokenizer_sha256"],
                                          config["image_sha256"], source_hash(), self.rank)
        self.model_config_sha256 = config["model_config_sha256"]
        self.output = Path(config["receipt_root"])
        self.limit = config["max_segment_tokens"]
        self.qualify = config["qualify"]
        self.native_decode_graphs = bool(config.get("native_decode_graphs", False))
        self.graph_receipts = set()
        self.graph_sha256 = None
        if self.native_decode_graphs:
            from vllm_ascend.compilation.acl_graph import ACLGraphWrapper

            compilation = runner.compilation_config
            if self.modern:
                from ..adapters.v030 import GRAPH
                self.graph_sha256 = GRAPH
            else:
                self.graph_sha256 = NATIVE_GRAPH_SHA256
            if (runner.model_config.enforce_eager or compilation.mode != (3 if self.modern else 0)
                    or config["mode"] != "v2p2" or self.mtp
                    or type(runner.model) is not ACLGraphWrapper
                    or str(compilation.cudagraph_mode) != "FULL_DECODE_ONLY"
                    or file_hash(inspect.getsourcefile(ACLGraphWrapper)) != self.graph_sha256):
                raise RuntimeError("HYPIC v2p2 requires the pinned native decode-only graph wrapper without MTP")
            self.GraphWrapper = ACLGraphWrapper
        self.allow_native_prefix = config.get("allow_native_prefix", False)
        if self.allow_native_prefix and runner.cache_config.mamba_cache_mode != "align":
            raise RuntimeError("retained-prefix HYPIC uses the native align-mode prefill destination")
        self.request = None
        self.schedule = None
        cache_bytes = config.get("capsule_cache_bytes", 1536 * 1024**2)
        if type(cache_bytes) is not int or not 0 < cache_bytes <= 1536 * 1024**2:
            raise RuntimeError("public cache must stay within the bounded 1536 MiB worker budget")
        self.capsules = CapsuleStore(config.get("max_capsules", 1), cache_bytes)
        if self.capsules.max_entries > 1 and not config.get("enable_batch", False):
            raise RuntimeError("multiple public capsules require the actual batch worker")
        self.tracked = {}
        self.warming = {}
        text = getattr(runner.model, "language_model", runner.model).model
        self.layers = tuple(text.layers)
        flags = runner.vllm_config.parallel_config
        if (len(self.layers) != 64 or self.group.world_size != 4 or flags.pipeline_parallel_size != 1
                or flags.data_parallel_size != 1 or getattr(flags, "prefill_context_parallel_size", 1) != 1 or getattr(flags, "decode_context_parallel_size", 1) != 1
                or any(getattr(layer, "use_attn_reduce_scatter_for_moe", False) for layer in self.layers)
                or not (runner.model_config.enforce_eager or self.native_decode_graphs)
                or sum(layer.layer_type == "linear_attention" for layer in self.layers) != 48):
            raise RuntimeError("HYPIC requires the reviewed 64-layer TP4 text model, eager prefill and a single pipeline")
        self.fa_layers = {i: layer.self_attn.attn for i, layer in enumerate(self.layers)
                          if layer.layer_type == "full_attention"}
        self.gdn_layers = {i: layer.linear_attn for i, layer in enumerate(self.layers)
                           if layer.layer_type == "linear_attention"}
        self.batch = None
        if config.get("enable_batch", False):
            from .batch import BatchHYPIC

            self.batch = BatchHYPIC(self)
        self.projection = None
        if config["mode"] == "projection":
            from .projection import ProjectionReuse
            self.projection = ProjectionReuse(self)
        self.output.mkdir(mode=0o700, parents=True, exist_ok=True)
        with (self.output / f"worker-{self.rank}.json").open("x", encoding="utf-8") as file:
            json.dump({"rank": self.rank, "adapter": config["adapter"], "mtp": self.mtp, "mode": config["mode"],
                       "native_decode_graphs": self.native_decode_graphs, "native_graph_sha256": self.graph_sha256,
                       "model_config_sha256": self.model_config_sha256, "upstream": config["upstream"], "source_sha256": self.provenance.producer_sha256,
                       "physical_npu": self.physical, "serving_pid": os.getpid(),
                       "gdn_layers": list(self.gdn_layers), "fa_layers": list(self.fa_layers)}, file)

    def agree(self, request, ready, digest):
        values = [int(ready), *route_signature(request.probe_id, digest)]
        local = self.torch.tensor(values, dtype=self.torch.int64, device=self.runner.device).reshape(1, -1)
        gathered = self.group.all_gather(local, dim=0).cpu().tolist()
        return len(gathered) == 4 and all(rank_values == [1, *values[1:]] for rank_values in gathered)

    def metadata(self):
        meta = self.forward_context().attn_metadata
        if not isinstance(meta, dict):
            raise ValueError("the worker did not expose per-layer attention metadata")
        return meta

    def fa_meta(self, index, meta):
        return meta[self.fa_layers[index].layer_name]

    def gdn_meta(self, index, meta):
        return meta[self.gdn_layers[index].prefix]

    def wrap_execute(self, original, schedule, *args, **kwargs):
        if self.schedule is not None:
            raise RuntimeError("HYPIC does not support concurrent forwards in one worker")
        for req_id in schedule.finished_req_ids:
            self.tracked.pop(req_id, None)
            self.warming.pop(req_id, None)
        if self.batch is not None:
            self.batch.track(schedule)
        new = schedule.scheduled_new_reqs
        self.request = (self.batch.known.get(new[0].req_id)
                        if len(new) == len(schedule.num_scheduled_tokens) == 1 else None)
        if self.request is not None:
            self.tracked[self.request.request_id] = self.request
        elif len(schedule.num_scheduled_tokens) == 1:
            req_id, rows = next(iter(schedule.num_scheduled_tokens.items()))
            prior = self.tracked.get(req_id)
            cached = schedule.scheduled_cached_reqs
            if prior is not None and req_id in cached.req_ids:
                # The runner has not consumed this schedule yet. Its resident
                # RequestState still describes the preceding iteration.
                offset = cached.num_computed_tokens[cached.req_ids.index(req_id)]
                if 0 < offset < len(prior.ids) and offset + rows <= len(prior.ids):
                    self.request = Request(req_id, prior.probe_id, prior.ids, prior.mode, prior.start,
                                           prior.length, offset, offset + rows)
        self.schedule = schedule
        try:
            return original(schedule, *args, **kwargs)
        finally:
            self.request = None
            self.schedule = None

    def wrap_forward(self, original, count, ids, positions, intermediate, embedded, **kwargs):
        admission = self.graph_admission(count) if getattr(self, "native_decode_graphs", False) else None
        result = self._wrap_forward_impl(original, count, ids, positions, intermediate, embedded, **kwargs)
        if admission is not None:
            self.finish_graph_replay(admission, result)
        return result

    def graph_admission(self, padded_rows):
        if self.schedule is None:
            return None  # native dummy/profile/capture, never a served request
        context = self.forward_context()
        mode = str(context.cudagraph_runtime_mode)
        if mode == "NONE":
            return None
        if mode != "FULL" or getattr(context, "capturing", False):
            raise RuntimeError("HYPIC served graph path must replay a full native decode graph")
        model = self.runner.model
        descriptor = context.batch_descriptor
        entry = (model.concrete_aclgraph_entries.get(descriptor)
                 if type(model) is self.GraphWrapper else None)
        actual = sum(self.schedule.num_scheduled_tokens.values())
        order = self.runner.input_batch.req_id_to_index
        if (entry is None or entry.aclgraph is None or not self.torch.is_tensor(entry.output)
                or any(n != 1 for n in self.schedule.num_scheduled_tokens.values())
                or not 0 < actual <= padded_rows <= 16
                or any(rid not in order for rid in self.schedule.num_scheduled_tokens)
                or sorted(order[rid] for rid in self.schedule.num_scheduled_tokens) != list(range(actual))):
            raise RuntimeError("served decode lacks the expected captured native entry or active rows")
        return model, descriptor, entry, entry.aclgraph, actual, padded_rows, entry.output.data_ptr()

    def finish_graph_replay(self, admission, result):
        model, descriptor, entry, graph, actual, padded, output_ptr = admission
        if (self.runner.model is not model or model.concrete_aclgraph_entries.get(descriptor) is not entry
                or entry.aclgraph is not graph or not self.torch.is_tensor(result)
                or output_ptr == 0 or entry.output.data_ptr() != output_ptr or result.data_ptr() != output_ptr):
            raise RuntimeError("native decode did not return the admitted graph's output storage")
        role = ("hypic" if self.batch is not None and any(
            rid in self.batch.reused
            for rid in self.schedule.num_scheduled_tokens) else "native")
        key = role, actual, padded
        if key in self.graph_receipts:
            return
        row = {"event": "native_aclgraph_replay", "request_role": role, "rank": self.rank,
               "serving_pid": os.getpid(), "physical_npu": self.physical,
               "source_sha256": self.provenance.producer_sha256,
               "native_graph_sha256": self.graph_sha256, "runtime_mode": "FULL",
               "actual_rows": actual, "padded_rows": padded, "graph_id": id(graph),
               "entry_output_ptr": output_ptr, "returned_output_ptr": result.data_ptr(),
               "request_ids": sorted(self.schedule.num_scheduled_tokens,
                                     key=self.runner.input_batch.req_id_to_index.__getitem__)}
        with (self.output / f"graph-replays-{self.rank}.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(row) + "\n")
        self.graph_receipts.add(key)

    def _wrap_forward_impl(self, original, count, ids, positions, intermediate, embedded, **kwargs):
        if self.projection is not None:
            return self.projection.forward(original, count, ids, positions, intermediate, embedded, **kwargs)
        request = self.request
        if request is None or request.mode != "warm":
            return self.batch.forward(original, count, ids, positions, intermediate, embedded, **kwargs)
        if self.schedule.scheduled_spec_decode_tokens or self.schedule.scheduled_encoder_inputs:
            return original(count, ids, positions, intermediate, embedded, **kwargs)
        if (request.cached_prefix and request.request_id not in self.warming
                or count <= 8 or request.length > self.limit):
            self.warming.pop(request.request_id, None)
            return original(count, ids, positions, intermediate, embedded, **kwargs)
        digest = segment_digest(request.ids[request.start:request.start + request.length])
        token_rows = ids if ids is not None else self.runner.input_ids.gpu[:count]
        ready = (
            count == request.stage_end - request.cached_prefix and token_rows.numel() == count
            and ((ids is None) != (embedded is None))
            and (embedded is None or embedded.shape[0] == count)
            and intermediate is None and positions is not None and positions.shape[-1] == count
            and 8 < request.length <= self.limit
        )
        if ready:
            ready = tuple(token_rows.tolist()) == request.ids[request.cached_prefix:request.stage_end] and all(
                tuple(row.tolist()) == tuple(range(request.cached_prefix, request.stage_end))
                for row in positions.reshape(-1, count))
        if not self.agree(request, ready, digest):
            return original(count, ids, positions, intermediate, embedded, **kwargs)
        meta = self.metadata()
        eligible = all(self.gdn_meta(index, meta).num_prefills == 1
                       and self.gdn_meta(index, meta).num_decodes == 0
                       and bool(self.gdn_meta(index, meta).prefill_has_initial_state.any().item())
                           == bool(request.cached_prefix)
                       for index in self.gdn_layers)
        if not self.agree(request, eligible, digest):
            return original(count, ids, positions, intermediate, embedded, **kwargs)
        return self.warm(original, count, ids, positions, intermediate, embedded, meta, digest, **kwargs)

    @contextmanager
    def layer_methods(self, attribute, replacements):
        with_saved = []
        # A compiled prefill would bypass the transient Python layer methods.
        # Enter the upstream eager path only while those methods are installed.
        context = None
        if self.modern and self.native_decode_graphs:
            context = self.forward_context()
            if str(context.cudagraph_runtime_mode) != "NONE":
                raise RuntimeError("HYPIC layer overrides may only run on eager prefill")
            saved_skip = context.skip_compiled
            context.skip_compiled = True
        try:
            for layer, replacement in replacements:
                exists = attribute in layer.__dict__
                previous = getattr(layer, attribute)
                with_saved.append((layer, exists, previous))
                setattr(layer, attribute, MethodType(replacement(previous), layer))
            yield
        finally:
            if context is not None:
                context.skip_compiled = saved_skip
            for layer, exists, previous in reversed(with_saved):
                if exists:
                    setattr(layer, attribute, previous)
                else:
                    delattr(layer, attribute)

    def warm(self, original, count, ids, positions, intermediate, embedded, meta, digest, **kwargs):
        from vllm_ascend.ops import gdn as native_gdn
        from .fa import capture_attention_body
        from .gdn import GDNProvenance, build_gdn_capsule

        request = self.request
        entry = self.warming.get(request.request_id)
        if request.cached_prefix == 0:
            entry = Capsule(digest, request.ids)
        elif entry is None or entry.digest != digest:
            raise RuntimeError("isolated warm continuation has no matching preceding capsule")
        seen_layers = set()
        chunk = native_gdn.chunk_gated_delta_rule

        def capture(index):
            def wrap(previous):
                def forward(layer, mixed_qkv, b, a, core_attn_out):
                    provenance = GDNProvenance(self.model_config_sha256, digest, layer.prefix,
                                               self.rank, request.length, 8)
                    if self.qualify and index < 3:
                        conv_arena, ssm_arena = layer.kv_cache
                        with (self.output / f"native-layout-{self.rank}.jsonl").open("a", encoding="utf-8") as file:
                            file.write(json.dumps({"layer": index, "slot": indices(self.gdn_meta(index, meta)),
                                                   "conv_shape": list(conv_arena.shape),
                                                   "conv_stride": list(conv_arena.stride()),
                                                   "conv_offset": conv_arena.storage_offset(),
                                                   "conv_ptr": conv_arena.data_ptr(),
                                                   "conv_storage_ptr": conv_arena.untyped_storage().data_ptr(),
                                                   "ssm_ptr": ssm_arena.data_ptr(),
                                                   "ssm_stride": list(ssm_arena.stride())}) + "\n")

                    def observe(**kernel_inputs):
                        if index in seen_layers:
                            raise RuntimeError("multiple native prefill chunks for isolated HYPIC warmup")
                        seen_layers.add(index)
                        entry.gdn[index] = build_gdn_capsule(
                            chunk, *(kernel_inputs[key] for key in ("q", "k", "v", "g", "beta")),
                            mixed_qkv[count - 3:count], provenance, chunk_meta_factory=self.chunk_metadata,
                            segment_offset=request.cached_prefix, previous=entry.gdn.get(index))
                        if self.qualify and any(not bool(tensor.isfinite().all()) for tensor in (
                            entry.gdn[index].transition, entry.gdn[index].zero_end
                        )):
                            raise RuntimeError(f"nonfinite isolated GDN capsule at layer {index}")

                    from ..adapters.gdn030 import observe_warm_inputs
                    with observe_warm_inputs(native_gdn, observe):
                        return previous(mixed_qkv, b, a, core_attn_out)
                return forward
            return wrap

        closures = [(layer, capture(index)) for index, layer in self.gdn_layers.items()]
        with self.layer_methods("_forward_core", closures):
            result = original(count, ids, positions, intermediate, embedded, **kwargs)
        if seen_layers != set(self.gdn_layers):
            raise RuntimeError("isolated warm stage did not traverse every GDN layer")
        if self.mtp:
            if not isinstance(result, self.torch.Tensor) or result.shape[0] != count:
                raise RuntimeError("MTP1 requires full prefill hidden rows")
            entry.hidden.append(result.detach().clone())
        if request.stage_end < len(request.ids):
            self.warming[request.request_id] = entry
            return result
        self.warming.pop(request.request_id, None)
        if len(entry.hidden) > 1:
            entry.hidden = [self.torch.cat(entry.hidden)]
        for index, layer in self.fa_layers.items():
            row = kernel_page_row(self.fa_meta(index, meta), len(entry.ids))
            entry.fa[index] = capture_attention_body(fa_cache(layer), row, entry.ids, 8, self.provenance, index)
        if set(entry.gdn) != set(self.gdn_layers):
            raise RuntimeError("native GDN warm path did not publish every layer")
        publication = self.capsules.plan(entry, capsule_storage_bytes(entry))
        admitted = self.agree(request, publication.admitted, publication.signature)
        if admitted:
            self.capsules.commit(publication)
        with (self.output / f"warm-{self.rank}.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps({"request_id": self.request.probe_id, "segment_sha256": digest,
                                   "gdn_layers": len(entry.gdn), "fa_layers": len(entry.fa),
                                   "admitted": admitted, "capsule_bytes": publication.size,
                                   "cache_bytes": self.capsules.resident_bytes,
                                   "cache_max_bytes": self.capsules.max_bytes,
                                   "cache_max_entries": self.capsules.max_entries,
                                   "cached_digests": list(self.capsules.entries),
                                   "evicted_digests": list(publication.victims) if admitted else [],
                                   "rank": self.rank, "serving_pid": os.getpid(),
                                   "physical_npu": self.physical,
                                   "source_sha256": self.provenance.producer_sha256}) + "\n")
        return result

    def snapshot(self, plan, state_slots):
        body = next(step for step in plan.steps if isinstance(step, ReuseBody))
        from .gdn import conv_history
        from .fa import read_attention_slots
        snapshots = {}
        for index, layer in self.gdn_layers.items():
            slot = state_slots[index]
            conv, state = layer.kv_cache
            snapshots[index] = cache_digest(conv_history(conv[slot]), state[slot])
        for index, layer in self.fa_layers.items():
            kv = fa_cache(layer)
            slots = self.torch.tensor(body.destination_slots, dtype=self.torch.long, device=kv[0].device)
            snapshots[index] = cache_digest(*read_attention_slots(kv, slots.to(self.torch.int32)))
        return snapshots
