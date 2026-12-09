"""Opt-in Qwen3.6 BF16 / vLLM-Ascend 0.23 TP4 prefill integration."""

from contextlib import contextmanager
import ctypes
from dataclasses import dataclass, field
import hashlib
import inspect
import json
import os
from pathlib import Path
from types import MethodType

from ascend_prefill_plan import CacheProvenance, ReuseBody, SegmentHit, build_prefill_plan, segment_digest
from vllm_capsule_store import CapsuleStore, capsule_storage_bytes


NATIVE_GRAPH_SHA256 = "27f3b838f223dec86113649625f65b158969a30ce0265271d6a3ce1403db2491"
NATIVE_GDN_BUILDER_SHA256 = "42cc0284b57193112b8a8ad19704aa3401f02294f0c36333c307d748f462fe16"
NATIVE_FA_BUILDER_SHA256 = "80005aba42bcf61247cc0d91502a0f1338194a4b38dd82bc521f6d3c84958390"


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


def select_request(schedule, allow_native_prefix=False):
    rows = schedule.scheduled_new_reqs
    if len(rows) != 1 or len(schedule.num_scheduled_tokens) != 1:
        return None
    row = rows[0]
    params = row.sampling_params
    extra = getattr(params, "extra_args", None) or {}
    probe = extra.get("hypic_probe_id")
    if probe is None:
        return None
    ids = tuple(row.prompt_token_ids or ())
    mode = extra.get("hypic_mode", "hit")
    start = extra.get("hypic_segment_start", 0)
    length = extra.get("hypic_segment_length", len(ids))
    prefix = row.num_computed_tokens
    if ((prefix and (not allow_native_prefix or mode != "hit" or prefix % 128))
            or not 0 < schedule.num_scheduled_tokens.get(row.req_id, 0) <= len(ids) - prefix
            or schedule.scheduled_spec_decode_tokens or schedule.scheduled_encoder_inputs
            or row.mm_features or row.prompt_embeds is not None or row.lora_request is not None
            or getattr(params, "prompt_logprobs", None) is not None
            or getattr(params, "logprobs", None) is not None
            or not isinstance(probe, str) or not probe or len(probe) > 160
            or type(start) is not int or type(length) is not int or length <= 8
            or mode not in ("warm", "hit")):
        return None
    if mode == "warm" and (start != 0 or length != len(ids)):
        return None
    if mode == "hit" and not 0 < start < start + length < len(ids):
        return None
    if prefix > start:
        return None
    return Request(row.req_id, probe, ids, mode, start, length, prefix,
                   prefix + schedule.num_scheduled_tokens[row.req_id])


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_hash():
    root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for name in ("ascend_prefill_plan.py", "vllm_capsule_store.py", "vllm_hypic_fa.py", "vllm_hypic_gdn.py",
                 "vllm_batch_plan.py", "vllm_batch_metadata.py", "vllm_hypic_batch.py",
                 "vllm_conv_cache.py", "vllm_graph_frame.py", "vllm_hypic_plugin.py"):
        digest.update(name.encode("ascii") + b"\0" + bytes.fromhex(file_hash(root / name)))
    return digest.hexdigest()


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
        from vllm_hypic_gdn import make_native_chunk_meta_factory

        self.torch = torch
        self.runner = runner
        self.group = get_tp_group()
        self.rank = self.group.rank_in_group
        physical = ctypes.c_int32(-1)
        aclrt = ctypes.CDLL("libascendcl.so")
        if aclrt.aclrtGetPhyDevIdByLogicDevId(torch.npu.current_device(), ctypes.byref(physical)) != 0:
            raise RuntimeError("HYPIC could not bind the actual Ascend device")
        self.physical = physical.value
        if self.physical != config["physical_npus"][self.rank]:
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
        self.fuse_mixed_fa = bool(config.get("fuse_mixed_fa", False))
        if self.fuse_mixed_fa and not config.get("enable_batch", False):
            raise RuntimeError("fused mixed FA requires the actual batch worker")
        self.graph_receipts = set()
        self.graph_frame_admission = None
        if self.native_decode_graphs:
            from vllm_ascend.compilation.acl_graph import ACLGraphWrapper
            from vllm_ascend.attention import attention_v1
            from vllm_ascend.ops import gdn_attn_builder

            compilation = runner.compilation_config
            if (runner.model_config.enforce_eager or compilation.mode != 0
                    or str(compilation.cudagraph_mode) != "FULL_DECODE_ONLY"
                    or file_hash(inspect.getsourcefile(ACLGraphWrapper)) != NATIVE_GRAPH_SHA256
                    or file_hash(gdn_attn_builder.__file__) != NATIVE_GDN_BUILDER_SHA256
                    or file_hash(attention_v1.__file__) != NATIVE_FA_BUILDER_SHA256
                    or runner.vllm_config.scheduler_config.async_scheduling):
                raise RuntimeError("HYPIC graph mode requires the pinned native decode-only wrapper and no torch.compile")
            self.GraphWrapper = ACLGraphWrapper
        self.allow_native_prefix = config.get("allow_native_prefix", False)
        if self.allow_native_prefix and runner.cache_config.mamba_cache_mode != "align":
            raise RuntimeError("retained-prefix HYPIC uses the native align-mode prefill destination")
        self.request = None
        self.schedule = None
        self.capsule = None
        cache_bytes = config.get("capsule_cache_bytes", 1536 * 1024**2)
        if type(cache_bytes) is not int or not 0 < cache_bytes <= 1536 * 1024**2:
            raise RuntimeError("public cache must stay within the bounded 1536 MiB worker budget")
        self.capsules = CapsuleStore(config.get("max_capsules", 1), cache_bytes)
        if self.capsules.max_entries > 1 and not config.get("enable_batch", False):
            raise RuntimeError("multiple public capsules require the actual batch worker")
        self.pending_decode = None
        self.observed_prefix = None
        self.tracked = {}
        self.warming = {}
        text = getattr(runner.model, "language_model", runner.model).model
        self.layers = tuple(text.layers)
        flags = runner.vllm_config.parallel_config
        if (len(self.layers) != 64 or self.group.world_size != 4 or flags.pipeline_parallel_size != 1
                or flags.data_parallel_size != 1 or runner.pcp_size != 1 or runner.dcp_size != 1
                or runner.speculative_config is not None
                or not (runner.model_config.enforce_eager or self.native_decode_graphs)
                or sum(layer.layer_type == "linear_attention" for layer in self.layers) != 48):
            raise RuntimeError("HYPIC requires Qwen3.6 TP4, eager prefill, single pipeline and no speculative decode")
        self.fa_layers = {i: layer.self_attn.attn for i, layer in enumerate(self.layers)
                          if layer.layer_type == "full_attention"}
        self.gdn_layers = {i: layer.linear_attn for i, layer in enumerate(self.layers)
                           if layer.layer_type == "linear_attention"}
        self.batch = None
        if config.get("enable_batch", False):
            from vllm_hypic_batch import BatchHYPIC

            self.batch = BatchHYPIC(self)
        self.output.mkdir(mode=0o700, parents=True, exist_ok=True)
        with (self.output / f"worker-{self.rank}.json").open("x", encoding="utf-8") as file:
            json.dump({"rank": self.rank, "source_sha256": self.provenance.producer_sha256,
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
        if self.pending_decode and self.pending_decode[0].request_id in schedule.finished_req_ids:
            self.pending_decode = None
        for req_id in schedule.finished_req_ids:
            self.tracked.pop(req_id, None)
            self.warming.pop(req_id, None)
        if self.batch is not None:
            self.batch.track(schedule)
        self.request = select_request(schedule, self.allow_native_prefix)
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
        if not getattr(self, "native_decode_graphs", False):
            return self._wrap_forward_impl(original, count, ids, positions, intermediate, embedded, **kwargs)
        admission = self.graph_admission(count)
        previous = self.graph_frame_admission
        self.graph_frame_admission = admission
        try:
            result = self._wrap_forward_impl(original, count, ids, positions, intermediate, embedded, **kwargs)
            if admission is not None:
                self.finish_graph_replay(admission, result)
            return result
        finally:
            self.graph_frame_admission = previous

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
            rid in self.batch.known and self.batch.known[rid].mode == "hit"
            for rid in self.schedule.num_scheduled_tokens) else "native")
        key = role, actual, padded
        if key in self.graph_receipts:
            return
        row = {"event": "native_aclgraph_replay", "request_role": role, "rank": self.rank,
               "serving_pid": os.getpid(), "physical_npu": self.physical,
               "source_sha256": self.provenance.producer_sha256,
               "native_graph_sha256": NATIVE_GRAPH_SHA256, "runtime_mode": "FULL",
               "actual_rows": actual, "padded_rows": padded, "graph_id": id(graph),
               "entry_output_ptr": output_ptr, "returned_output_ptr": result.data_ptr(),
               "request_ids": sorted(self.schedule.num_scheduled_tokens,
                                     key=self.runner.input_batch.req_id_to_index.__getitem__)}
        with (self.output / f"graph-replays-{self.rank}.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(row) + "\n")
        self.graph_receipts.add(key)

    def _wrap_forward_impl(self, original, count, ids, positions, intermediate, embedded, **kwargs):
        request = self.request
        if self.batch is not None and (request is None or request.mode != "warm"):
            return self.batch.forward(original, count, ids, positions, intermediate, embedded, **kwargs)
        if request is None:
            return self.forward_native(original, count, ids, positions, intermediate, embedded, **kwargs)
        digest = segment_digest(request.ids[request.start:request.start + request.length])
        token_rows = ids if ids is not None else self.runner.input_ids.gpu[:count]
        ready = (
            count == request.stage_end - request.cached_prefix and token_rows.numel() == count
            and ((ids is None) != (embedded is None))
            and (embedded is None or embedded.shape[0] == count)
            and intermediate is None and positions is not None and positions.shape[-1] == count
            and self.pending_decode is None and 8 < request.length <= self.limit
        )
        if ready:
            ready = tuple(token_rows.tolist()) == request.ids[request.cached_prefix:request.stage_end] and all(
                tuple(row.tolist()) == tuple(range(request.cached_prefix, request.stage_end))
                for row in positions.reshape(-1, count))
        if request.mode == "hit":
            ready = (ready and self.capsule is not None and digest == self.capsule.digest
                     and request.cached_prefix <= request.start
                     and request.start + request.length < request.stage_end)
        if not self.agree(request, ready, digest):
            return self.forward_native(original, count, ids, positions, intermediate, embedded, **kwargs)
        meta = self.metadata()
        eligible = all(self.gdn_meta(index, meta).num_prefills == 1
                       and self.gdn_meta(index, meta).num_decodes == 0
                       and bool(self.gdn_meta(index, meta).prefill_has_initial_state.any().item())
                           == bool(request.cached_prefix)
                       for index in self.gdn_layers)
        if not self.agree(request, eligible, digest):
            return self.forward_native(original, count, ids, positions, intermediate, embedded, **kwargs)
        if request.mode == "warm":
            return self.warm(original, count, ids, positions, intermediate, embedded, meta, digest, **kwargs)
        return self.hit(original, count, ids, positions, intermediate, embedded, meta, **kwargs)

    @contextmanager
    def layer_methods(self, attribute, replacements):
        with_saved = []
        try:
            for layer, replacement in replacements:
                exists = attribute in layer.__dict__
                previous = getattr(layer, attribute)
                with_saved.append((layer, exists, previous))
                setattr(layer, attribute, MethodType(replacement(previous), layer))
            yield
        finally:
            for layer, exists, previous in reversed(with_saved):
                if exists:
                    setattr(layer, attribute, previous)
                else:
                    delattr(layer, attribute)

    def warm(self, original, count, ids, positions, intermediate, embedded, meta, digest, **kwargs):
        from vllm_ascend.ops import gdn as native_gdn
        from vllm_hypic_fa import capture_attention_body
        from vllm_hypic_gdn import GDNProvenance, build_gdn_capsule

        request = self.request
        entry = self.warming.get(request.request_id)
        if request.cached_prefix == 0:
            entry = Capsule(digest, request.ids)
        elif entry is None or entry.digest != digest:
            raise RuntimeError("isolated warm continuation has no matching preceding capsule")
        seen_layers = set()
        chunk = native_gdn.chunk_gated_delta_rule

        def prefix_unchanged(phase, index):
            if self.observed_prefix is None:
                return
            from vllm_hypic_fa import read_attention_slots

            attn_index, slots, expected = self.observed_prefix
            actual, _ = read_attention_slots(fa_cache(self.fa_layers[attn_index]), slots)
            if not self.torch.equal(actual, expected):
                raise RuntimeError(f"native prefix K changed during isolated warmup: "
                                   f"phase={phase}, gdn_layer={index}, "
                                   f"nonfinite_actual={int((~actual.isfinite()).sum().item())}")

        prefix_unchanged("before_forward", -1)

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
                        prefix_unchanged("before_native_chunk", index)
                        native_output = chunk(**kernel_inputs)
                        prefix_unchanged("after_native_chunk", index)
                        entry.gdn[index] = build_gdn_capsule(
                            chunk, *(kernel_inputs[key] for key in ("q", "k", "v", "g", "beta")),
                            mixed_qkv[count - 3:count], provenance, chunk_meta_factory=self.chunk_metadata,
                            segment_offset=request.cached_prefix, previous=entry.gdn.get(index))
                        prefix_unchanged("after_capsule_chunk", index)
                        if self.qualify and any(not bool(tensor.isfinite().all()) for tensor in (
                            entry.gdn[index].transition, entry.gdn[index].zero_end
                        )):
                            raise RuntimeError(f"nonfinite isolated GDN capsule at layer {index}")
                        return native_output

                    native_gdn.chunk_gated_delta_rule = observe
                    try:
                        result = previous(mixed_qkv, b, a, core_attn_out)
                        prefix_unchanged("after_state_write", index)
                        return result
                    finally:
                        native_gdn.chunk_gated_delta_rule = chunk
                return forward
            return wrap

        closures = [(layer, capture(index)) for index, layer in self.gdn_layers.items()]
        with self.layer_methods("_forward_core", closures):
            result = original(count, ids, positions, intermediate, embedded, **kwargs)
        if seen_layers != set(self.gdn_layers):
            raise RuntimeError("isolated warm stage did not traverse every GDN layer")
        if request.stage_end < len(request.ids):
            self.warming[request.request_id] = entry
            return result
        self.warming.pop(request.request_id, None)
        for index, layer in self.fa_layers.items():
            row = kernel_page_row(self.fa_meta(index, meta), len(entry.ids))
            entry.fa[index] = capture_attention_body(fa_cache(layer), row, entry.ids, 8, self.provenance, index)
        if set(entry.gdn) != set(self.gdn_layers):
            raise RuntimeError("native GDN warm path did not publish every layer")
        publication = self.capsules.plan(entry, capsule_storage_bytes(entry))
        admitted = self.agree(request, publication.admitted, publication.signature)
        if admitted:
            self.capsules.commit(publication)
            self.capsule = entry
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

    def hit(self, original, count, ids, positions, intermediate, embedded, meta, **kwargs):
        from vllm_ascend.ops import gdn as native_gdn
        from vllm_ascend.ops.rotary_embedding import update_cos_sin
        from vllm_hypic_fa import hybrid_attention_prefill, prepare_attention_layout
        from vllm_hypic_gdn import commit_gdn_slot, gdn_hot_core

        entry = self.capsule
        req = self.request
        native_meta = self.fa_meta(next(iter(self.fa_layers)), meta)
        first_cache = fa_cache(next(iter(self.fa_layers.values())))
        stage_ids = req.ids[:req.stage_end]
        page_row = kernel_page_row(native_meta, req.stage_end)
        hit = SegmentHit(req.start, req.start + req.length, 8, entry.digest, self.provenance)
        plan = build_prefill_plan(stage_ids, (hit,), page_row, num_kernel_pages=first_cache[0].shape[0],
                                  provenance=self.provenance, cached_prefix_end=req.cached_prefix)
        device = positions.device
        indices_tensor = self.torch.tensor([position - req.cached_prefix for position in plan.positions],
                                           dtype=self.torch.long, device=device)
        for index in self.fa_layers:
            actual = self.fa_meta(index, meta)
            if kernel_page_row(actual, req.stage_end) != page_row:
                raise RuntimeError("full attention layers do not share the expected page row")
            observed = actual.slot_mapping.index_select(0, indices_tensor)
            if tuple(observed.tolist()) != plan.slot_mapping:
                raise RuntimeError("the compact plan disagrees with native FA slot ownership")
        layout = prepare_attention_layout(plan, device)
        gdn_slots = {i: indices(self.gdn_meta(i, meta)) for i in self.gdn_layers}
        pending = {}
        touched_fa = set()

        def recurrent(index):
            def wrap(_previous):
                def forward(layer, mixed_qkv, b, a, core_attn_out):
                    capsule = entry.gdn[index]
                    pending[index] = gdn_hot_core(
                        layer, mixed_qkv, b, a, core_attn_out, left_rows=plan.fia_spans[0].packed_end,
                        capsule=capsule, provenance=capsule.provenance, metadata=self.gdn_meta(index, meta),
                        chunk=native_gdn.chunk_gated_delta_rule,
                        fused_gdn_gating=native_gdn.DeviceOperator.fused_gdn_gating,
                        chunk_meta_factory=self.chunk_metadata, retained_prefix=bool(req.cached_prefix))
                    if self.qualify and (not bool(core_attn_out.isfinite().all())
                                         or not bool(pending[index].state.isfinite().all())):
                        raise RuntimeError(f"nonfinite candidate GDN at layer {index}, "
                                           f"nonfinite_input={int((~mixed_qkv.isfinite()).sum().item())}, "
                                           f"nonfinite_output={int((~core_attn_out.isfinite()).sum().item())}, "
                                           f"nonfinite_state={int((~pending[index].state.isfinite()).sum().item())}")
                return forward
            return wrap

        gdn_hooks = [(layer, recurrent(index)) for index, layer in self.gdn_layers.items()]
        mask = self.AttentionMaskBuilder(device).get_splitfuse_attn_mask()

        def attention(index):
            def wrap(_previous):
                def forward(layer, query, key, value, output_shape=None):
                    if output_shape is not None:
                        raise RuntimeError("HYPIC FA expects the text model's flat attention output")
                    if index in touched_fa:
                        raise RuntimeError("a compact prefill revisited one FA layer")
                    touched_fa.add(index)
                    return hybrid_attention_prefill(layout, fa_cache(layer), query, key, value,
                                                    {entry.digest: entry.fa[index]}, index, mask,
                                                    verify_writes=self.qualify)
                return forward
            return wrap

        # All original scheduler/request accounting refers to full logical rows.
        # Only the last row is sampled in this non-logprob, single-prefill path.
        compact_positions = positions.index_select(-1, indices_tensor)
        update_cos_sin(compact_positions)
        try:
            with (self.layer_methods("_forward_core", gdn_hooks),
                  self.layer_methods("forward", [(layer, attention(i)) for i, layer in self.fa_layers.items()])):
                compact = original(len(plan.input_ids), None if ids is None else ids.index_select(0, indices_tensor),
                                   compact_positions, intermediate,
                                   None if embedded is None else embedded.index_select(0, indices_tensor), **kwargs)
        finally:
            update_cos_sin(positions)
        if not isinstance(compact, self.torch.Tensor) or compact.shape[0] != len(plan.input_ids):
            raise RuntimeError("HYPIC candidate did not produce compact hidden rows")
        if set(pending) != set(self.gdn_layers) or touched_fa != set(self.fa_layers):
            raise RuntimeError("not all original layers participated in the compact forward")
        for index, layer in self.gdn_layers.items():
            committed = commit_gdn_slot(layer, pending[index], self.gdn_meta(index, meta), verify=self.qualify,
                                        retained_prefix=bool(req.cached_prefix))
            if self.qualify and committed["readback_verified"] is not True:
                raise RuntimeError("HYPIC GDN commit lacks actual device readback")
        if self.qualify:
            snap = self.snapshot(plan, gdn_slots)
            self.pending_decode = req, plan, gdn_slots, snap, snap, []
        with (self.output / f"hit-{self.rank}.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps({"request_id": req.probe_id, "rank": self.rank,
                                   "physical_npu": self.physical, "serving_pid": os.getpid(),
                                   "source_sha256": self.provenance.producer_sha256,
                                   "segment_sha256": entry.digest, "segment_start": req.start,
                                   "segment_length": req.length, "native_prefix_tokens": req.cached_prefix,
                                   "stage_end": req.stage_end, "skipped_rows": req.length - 8,
                                   "gdn_layers": sorted(pending), "fa_layers": sorted(touched_fa),
                                   "readback_enabled": self.qualify}) + "\n")
        sampled = compact.new_zeros((count, compact.shape[-1]))
        sampled[-1].copy_(compact[-1])
        return sampled

    def snapshot(self, plan, state_slots):
        body = next(step for step in plan.steps if isinstance(step, ReuseBody))
        snapshots = {}
        for index, layer in self.gdn_layers.items():
            slot = state_slots[index]
            conv, state = layer.kv_cache
            snapshots[index] = cache_digest(conv[slot], state[slot])
        for index, layer in self.fa_layers.items():
            kv = fa_cache(layer)
            slots = self.torch.tensor(body.destination_slots, dtype=self.torch.long, device=kv[0].device)
            page = slots // 128
            offset = slots % 128
            snapshots[index] = cache_digest(*(tensor[page, offset] for tensor in kv))
        return snapshots

    def forward_native(self, original, count, ids, positions, intermediate, embedded, **kwargs):
        pending = self.pending_decode
        schedule = self.schedule
        if pending is None or schedule is None:
            result = original(count, ids, positions, intermediate, embedded, **kwargs)
            if self.qualify and schedule is not None and count > 1000:
                from vllm_hypic_fa import read_attention_slots

                meta = self.metadata()
                index = next(iter(self.fa_layers))
                attn = self.fa_meta(index, meta)
                slots = attn.slot_mapping[:count].to(self.torch.int32)
                keys, values = read_attention_slots(fa_cache(self.fa_layers[index]), slots)
                if (positions[..., 0] == 0).all().item() and any(
                    "screen-prefix-candidate" in req_id for req_id in schedule.num_scheduled_tokens
                ):
                    self.observed_prefix = index, slots.clone(), keys.clone()
                inner = self.fa_layers[index].impl
                with (self.output / f"native-prefill-{self.rank}.jsonl").open("a", encoding="utf-8") as file:
                    file.write(json.dumps({"requests": schedule.num_scheduled_tokens, "rows": count,
                                           "positions_first": positions[..., :4].tolist(),
                                           "nonfinite_keys": int((~keys.isfinite()).sum().item()),
                                           "nonfinite_values": int((~values.isfinite()).sum().item()),
                                           "layer_cache_ptr": [t.data_ptr() for t in fa_cache(self.fa_layers[index])],
                                           "backend_cache_ptr": [inner.key_cache.data_ptr(), inner.value_cache.data_ptr()],
                                           "first_slots": slots[:4].tolist()}) + "\n")
            return result
        req, plan, written_slots, written_snap, pre, continuations = pending
        if schedule.num_scheduled_tokens != {req.request_id: count}:
            return original(count, ids, positions, intermediate, embedded, **kwargs)
        meta = self.metadata()
        current = {}
        endpoint = plan.sequence_length + sum(stage["rows"] for stage in continuations)
        if (positions is None or positions.shape[-1] != count
                or any(tuple(row.tolist()) != tuple(range(endpoint, endpoint + count))
                       for row in positions.reshape(-1, count))):
            raise RuntimeError("HYPIC native continuation did not use the expected logical positions")
        is_tail = endpoint < len(req.ids)
        if is_tail and endpoint + count > len(req.ids):
            raise RuntimeError("native continuation mixes prompt rows and decode")
        if not is_tail and (count != 1 or endpoint != len(req.ids)):
            raise RuntimeError("HYPIC handoff requires the first native decode")
        for index in self.fa_layers:
            if kernel_page_row(self.fa_meta(index, meta), plan.sequence_length) != plan.page_table:
                raise RuntimeError("HYPIC first decode used a different FA page table")
        for index in self.gdn_layers:
            layer = self.gdn_meta(index, meta)
            if is_tail:
                if layer.num_prefills != 1 or layer.num_decodes or not bool(layer.prefill_has_initial_state.all()):
                    raise RuntimeError("HYPIC tail lacks native retained recurrent state")
                current[index] = indices(layer)
            else:
                if layer.num_prefills or layer.num_decodes != 1:
                    raise RuntimeError("HYPIC pending prefill was not handed to native decode")
                current[index] = int(layer.non_spec_state_indices_tensor.flatten()[0].item())
        readback = self.snapshot(plan, current)
        if pre != readback:
            raise RuntimeError(f"native cache continuation differs from preceding commit: "
                               f"position={endpoint}, slots={current}, prior_slots={written_slots}")
        result = original(count, ids, positions, intermediate, embedded, **kwargs)
        if is_tail:
            after = self.snapshot(plan, current)
            for index, layer in self.gdn_layers.items():
                conv, state = layer.kv_cache
                if not bool(state[current[index]].isfinite().all() and conv[current[index]].isfinite().all()):
                    raise RuntimeError("nonfinite native tail recurrent state")
            continuations.append({"start": endpoint, "rows": count, "slots": current,
                                  "before": readback, "after": after})
            self.pending_decode = req, plan, written_slots, written_snap, after, continuations
            return result
        self.pending_decode = None
        body = next(step for step in plan.steps if isinstance(step, ReuseBody))
        with (self.output / f"rank-{self.rank}.jsonl").open("a", encoding="utf-8") as file:
            for index, written in sorted(written_snap.items()):
                record = {
                    "request_id": req.probe_id, "rank": self.rank, "layer": index,
                    "physical_npu": self.physical, "serving_pid": os.getpid(),
                    "source_sha256": self.provenance.producer_sha256,
                    "segment_sha256": body.hit.segment_sha256, "kind": "gdn" if index in current else "fa",
                    "local_body_start": body.hit.seam, "global_body_start": body.hit.start + body.hit.seam,
                    "body_tokens": len(body.destination_slots),
                    "logical_positions": list(range(body.hit.start + body.hit.seam, body.hit.end)),
                    "cache_write_sha256": written, "cache_write_readback_sha256": written,
                    "decode_handoff_sha256": pre[index], "decode_readback_sha256": readback[index],
                    "hit": True, "written": True, "decode_handoff": True,
                    "hypic_prefill_end": plan.sequence_length, "native_decode_position": endpoint,
                }
                source_slot = written_slots.get(index)
                stages = []
                for stage in continuations:
                    target_slot = stage["slots"].get(index)
                    stages.append({"logical_start": stage["start"], "rows": stage["rows"],
                                   "source_state_slot": source_slot, "target_state_slot": target_slot,
                                   "before_sha256": stage["before"][index], "after_sha256": stage["after"][index]})
                    source_slot = target_slot
                record["native_prefill_handoffs"] = stages
                record.update({"state_slot": written_slots[index], "decode_state_slot": current[index]}
                              if index in current else {"physical_slots": list(body.destination_slots),
                                                         "decode_physical_slots": list(body.destination_slots)})
                file.write(json.dumps(record, separators=(",", ":")) + "\n")
        return result


def register():
    """vllm.general_plugins entry point, gated by explicit per-service configuration."""
    manifest = os.environ.get("HYPIC_WORKER_CONFIG")
    if not manifest:
        return
    import vllm_ascend.ops  # noqa: F401 - establish the stock custom-op import order

    from vllm_ascend.worker.model_runner_v1 import NPUModelRunner
    from vllm_ascend.worker.worker import NPUWorker
    from vllm_ascend.ops.gdn import AscendGatedDeltaNetAttention

    config = json.loads(Path(manifest).read_text(encoding="utf-8"))
    pinned = config["upstream"]
    for name, named_type in (("runner", NPUModelRunner), ("worker", NPUWorker),
                             ("gdn", AscendGatedDeltaNetAttention)):
        if file_hash(inspect.getsourcefile(named_type)) != pinned[name]:
            raise RuntimeError(f"HYPIC refuses mismatched Ascend source for {name}")
    if getattr(NPUWorker.load_model, "_hypic", False):
        return
    old_load = NPUWorker.load_model

    def load(worker, *args, **kwargs):
        result = old_load(worker, *args, **kwargs)
        runner = worker.model_runner
        bridge = WorkerHYPIC(runner, config)
        original_execute = runner.execute_model
        original_forward = runner._model_forward
        runner.execute_model = lambda schedule, *a, **k: bridge.wrap_execute(original_execute, schedule, *a, **k)
        runner._model_forward = lambda *a, **k: bridge.wrap_forward(original_forward, *a, **k)
        return result

    load._hypic = True
    NPUWorker.load_model = load
