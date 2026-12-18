"""Compact mixed prefill on actual Ascend batch rows, with native decode handoff."""

from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
import json
import os
from types import SimpleNamespace

from .plan import ReuseBody, SegmentHit, build_prefill_plan
from .routing import pure_prompt, resolve
from .rows import native_request_rows, native_stage_plan
from ..adapters.metadata import native_decode_view, native_prefill_view


@dataclass
class Stage:
    rows: object
    plan: object
    layout: object
    packed_start: int
    packed_end: int
    request: object = None
    capsule: object = None
    views: dict = field(default_factory=dict)
    admissions: dict = field(default_factory=dict)

    @property
    def hot(self):
        return self.capsule is not None


@dataclass
class Handoff:
    request: object
    plan: object
    written_slots: dict
    written: dict
    slots: dict
    hashes: dict
    endpoint: int
    stages: list = field(default_factory=list)


@contextmanager
def layer_metadata(metadata, name, view):
    previous = metadata[name]
    metadata[name] = view
    try:
        yield
    finally:
        metadata[name] = previous


class BatchHYPIC:
    def __init__(self, worker):
        self.worker = worker
        self.known = {}
        self.pending = {}
        self.reused = set()

    def track(self, schedule):
        from .worker import select_request

        for req_id in schedule.finished_req_ids:
            if req_id in self.pending:
                self.event(req_id, "handoff_unobserved")
                del self.pending[req_id]
            self.known.pop(req_id, None)
            self.reused.discard(req_id)
        for row in schedule.scheduled_new_reqs:
            single = SimpleNamespace(scheduled_new_reqs=[row],
                                     num_scheduled_tokens={row.req_id: schedule.num_scheduled_tokens[row.req_id]},
                                     scheduled_spec_decode_tokens=schedule.scheduled_spec_decode_tokens,
                                     scheduled_encoder_inputs=schedule.scheduled_encoder_inputs)
            request = select_request(single, self.worker)
            if request is not None:
                self.known[row.req_id] = request

    def event(self, rid, reason):
        w = self.worker
        if not w.qualify:
            return
        req = self.known.get(rid)
        with (w.output / f"native-{w.rank}.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(dict(request_id=req.probe_id if req else None, reason=reason,
                                       rank=w.rank, pid=os.getpid())) + "\n")

    def frame(self, count, positions, metadata):
        w = self.worker
        schedule = w.schedule
        attention = w.fa_meta(next(iter(w.fa_layers)), metadata)
        recurrent = w.gdn_meta(next(iter(w.gdn_layers)), metadata)
        resident = {}
        for req_id in schedule.num_scheduled_tokens:
            state = w.runner.requests[req_id]
            resident[req_id] = {"batch_index": w.runner.input_batch.req_id_to_index[req_id],
                                "runner_computed": state.num_computed_tokens,
                                "prompt_tokens": len(state.prompt_token_ids)}
        size = len(resident)
        actual = attention.num_actual_tokens
        if (w.modern and w.native_decode_graphs
                and str(w.forward_context().cudagraph_runtime_mode) == "FULL"):
            # The 0.30 FIA common metadata may include dummy tokens. The
            # scheduler, active GDN rows and native positions must still agree.
            if (actual not in (size, count) or recurrent.num_actual_tokens not in (size, count)
                    or recurrent.num_decode_tokens != size or recurrent.num_decodes != size
                    or recurrent.num_prefills or any(n != 1 for n in schedule.num_scheduled_tokens.values())):
                raise ValueError("0.30 graph active decode rows do not match the served schedule")
            actual = size
        padding = count - actual
        if padding:
            # A full native decode graph replays padded rows: the served schedule is a
            # pure one-token decode batch, while the prepared buffers carry extra rows.
            if (not 0 < padding <= 16 - size or size != actual
                    or recurrent.num_prefills or recurrent.num_decode_tokens != size
                    or recurrent.num_decodes not in (size, count)
                    or any(n != 1 for n in schedule.num_scheduled_tokens.values())):
                raise ValueError("padded native decode batch is not a pure one-token decode schedule")
        rows = native_request_rows(schedule.num_scheduled_tokens, resident,
                                   attention.query_start_loc[:size + 1].tolist(),
                                   attention.seq_lens[:size].tolist(),
                                   num_decodes=size if padding else recurrent.num_decodes)
        if padding and (schedule.scheduled_spec_decode_tokens or schedule.scheduled_encoder_inputs
                        or recurrent.spec_sequence_masks is not None
                        or positions is None or positions.shape[-1] != count):
            raise ValueError("padded native decode batch carries speculative work or foreign positions")
        if not padding and (attention.num_actual_tokens != count or recurrent.num_actual_tokens != count
                or recurrent.num_prefills + recurrent.num_decodes != size
                or attention.num_decodes != recurrent.num_decodes
                or recurrent.num_decode_tokens != recurrent.num_decodes
                or schedule.scheduled_spec_decode_tokens or schedule.scheduled_encoder_inputs
                or recurrent.spec_sequence_masks is not None
                or positions is None or positions.shape[-1] != count):
            raise ValueError("unsupported native mixed-batch shape or speculative/encoder work")
        for row in rows:
            expected = tuple(range(row.logical_start, row.logical_end))
            if any(tuple(axis.tolist()) != expected for axis in positions[..., row.original_start:row.original_end].reshape(-1, row.rows)):
                raise ValueError("native batch positions differ from prepared request rows")
        return rows

    def forward(self, original, count, ids, positions, intermediate, embedded, **kwargs):
        w = self.worker
        schedule = w.schedule
        if schedule is None:
            return original(count, ids, positions, intermediate, embedded, **kwargs)
        tagged = {key: self.known[key] for key in schedule.num_scheduled_tokens if key in self.known}
        if not self.pending and (not tagged or all(
            w.runner.requests[key].num_computed_tokens >= len(req.ids) for key, req in tagged.items()
        )):
            return original(count, ids, positions, intermediate, embedded, **kwargs)
        metadata = w.metadata()
        mixed = w.modern and w.native_decode_graphs and not w.mtp
        if w.modern and not mixed:
            recurrent = w.gdn_meta(next(iter(w.gdn_layers)), metadata)
            if not pure_prompt(schedule, recurrent, count):
                return self.native_mtp(original, count, ids, positions, intermediate, embedded, metadata, kwargs)
        rows = self.frame(count, positions, metadata)
        if mixed and str(w.forward_context().cudagraph_runtime_mode) == "FULL":
            # The first decode after reuse must read the published cache even
            # when all Python layer calls are bypassed by native graph replay.
            before = self.before(rows, metadata)
            result = original(count, ids, positions, intermediate, embedded, **kwargs)
            self.after(rows, metadata, before, canonical=all(not r.is_prompt for r in rows), compact=False)
            return result
        tokens = ids if ids is not None else w.runner.input_ids.gpu[:count]
        if (intermediate is not None or tokens.numel() != count or ((ids is None) == (embedded is None))
                or (embedded is not None and embedded.shape[0] != count)):
            raise RuntimeError("mixed HYPIC requires the actual pure-text native token/embedding buffer")
        eligible = {}
        for row in rows:
            req = tagged.get(row.request_id)
            if (req is None or row.native_decode or not row.is_prompt
                    or (mixed and row.request_id in self.reused)):
                continue
            resolved = resolve(req, w.capsules, row.logical_start, row.logical_end)
            if resolved is None:
                continue
            actual = tuple(tokens[row.original_start:row.original_end].tolist())
            if actual != req.ids[row.logical_start:row.logical_end]:
                raise RuntimeError("HYPIC received token rows different from the prompt")
            eligible[row.request_id] = resolved
        if w.modern and not mixed and len(eligible) != len(rows):
            # Leave all cold and mixed work to the native implementation.
            eligible.clear()
        signature = hashlib.sha256(json.dumps(
            [(row.request_id, row.logical_start, row.logical_end,
              eligible[row.request_id][1].digest if row.request_id in eligible else None) for row in rows]
        ).encode()).hexdigest()
        agreed = w.agree(SimpleNamespace(probe_id="mixed:" + signature), True, signature)
        if not agreed:
            eligible = {}
        else:
            w.capsules.touch(eligible[row.request_id][1].digest for row in rows if row.request_id in eligible)
        if w.modern and not mixed and any(row.request_id in self.reused for row in rows):
            # One v2p2 reuse per request, including in runs without readback.
            return self.native_mtp(original, count, ids, positions, intermediate, embedded, metadata, kwargs)
        before = self.before(rows, metadata)
        canonical = not eligible and all(row.native_decode and not row.is_prompt for row in rows)
        if not eligible:
            if w.modern and not mixed:
                for key in tagged:
                    self.event(key, "native_prefill_no_complete_tile")
            result = original(count, ids, positions, intermediate, embedded, **kwargs)
            self.after(rows, metadata, before, canonical=canonical, compact=False)
            return result
        stages, gather, decode_views = self.prepare(rows, eligible, tokens, metadata)
        gather_tensor = w.torch.tensor(gather, device=positions.device, dtype=w.torch.long)
        packed_positions = positions.index_select(-1, gather_tensor)
        from vllm_ascend.ops.rotary_embedding import update_cos_sin

        pending, touched, expected_fa = {}, set(), {}
        gdn_hooks = [(layer, self.gdn_hook(index, stages, metadata, pending, decode_views)) for index, layer in w.gdn_layers.items()]
        mask = w.AttentionMaskBuilder(positions.device).get_splitfuse_attn_mask()
        fa_hooks = [(layer, self.fa_hook(index, stages, mask, touched, expected_fa)) for index, layer in w.fa_layers.items()]
        update_cos_sin(packed_positions.reshape(-1, len(gather))[0] if w.modern else packed_positions)
        try:
            with w.layer_methods("_forward_core", gdn_hooks), w.layer_methods("forward", fa_hooks):
                packed = original(len(gather), None if ids is None else ids.index_select(0, gather_tensor),
                                  packed_positions, intermediate,
                                  None if embedded is None else embedded.index_select(0, gather_tensor), **kwargs)
        finally:
            update_cos_sin(positions.reshape(-1, count)[0] if w.modern else positions)
        expected = {(stage.rows.request_id, index) for stage in stages if stage.hot for index in w.gdn_layers}
        if set(pending) != expected or touched != set(w.fa_layers) or packed.shape[0] != len(gather):
            raise RuntimeError("mixed compact forward did not traverse every required request/layer")
        from .gdn import commit_gdn_slot

        for stage in stages:
            if not stage.hot:
                continue
            state_slots = {}
            expected_hashes = {index: expected_fa[stage.rows.request_id, index] for index in w.fa_layers} if w.qualify else {}
            for index, layer in w.gdn_layers.items():
                item = pending[stage.rows.request_id, index]
                if w.qualify:
                    from .worker import cache_digest

                    published = item.state[0].transpose(-1, -2).contiguous().to(layer.kv_cache[1].dtype)
                    expected_hashes[index] = cache_digest(item.conv_tail, published)
                proof = commit_gdn_slot(layer, item, stage.views[index], verify=w.qualify,
                                        retained_prefix=bool(stage.rows.logical_start))
                state_slots[index] = proof["state_slot"]
            if w.qualify:
                snap = w.snapshot(stage.plan, state_slots)
                if snap != expected_hashes:
                    raise RuntimeError("final mixed cache differs from each layer's verified staged bytes")
                self.pending[stage.rows.request_id] = Handoff(stage.request, stage.plan, state_slots, snap,
                                                              state_slots, snap, stage.rows.logical_end)
            self.reused.add(stage.rows.request_id)
            self.hit_receipt(stage, len(stages), sum(item.rows.native_decode for item in stages))
        self.after(rows, metadata, before, canonical=False, compact=True)
        if w.mtp:
            # The MTP proposer consumes all hidden rows, including skipped document
            # rows. Its logits and verification remain native. A sparse last-row
            # tensor here would poison the proposer's own KV cache.
            result = packed.new_empty((count, packed.shape[-1]))
            result.index_copy_(0, gather_tensor, packed)
            for stage in stages:
                body = next(step for step in stage.plan.steps if isinstance(step, ReuseBody))
                begin = stage.rows.original_start + body.hit.start - stage.rows.logical_start + body.hit.seam
                end = begin + len(body.destination_slots)
                result[begin:end].copy_(stage.capsule.hidden[0][body.hit.seam:])
            return result
        result = packed.new_zeros((count, packed.shape[-1]))
        for stage in stages:
            result[stage.rows.original_end - 1].copy_(packed[stage.packed_end - 1])
        return result

    def prepare(self, rows, eligible, tokens, metadata):
        from .fa import prepare_attention_layout
        from .gdn import prepare_gdn_slot, prepare_gdn_span_inputs

        w = self.worker
        first = next(iter(w.fa_layers))
        first_meta = w.fa_meta(first, metadata)
        cache = w.fa_layers[first].kv_cache
        stages, gather, written = [], [], set()
        decode_views = ({index: native_decode_view(w.gdn_meta(index, metadata)) for index in w.gdn_layers}
                        if any(row.native_decode for row in rows) else {})
        for row in rows:
            page_count = (row.logical_end + 127) // 128
            pages = tuple(first_meta.block_tables[row.batch_index, :page_count].tolist())
            request, capsule = eligible.get(row.request_id, (None, None))
            if request is not None:
                hit = SegmentHit(request.start, request.start + request.length, 8, capsule.digest, w.provenance)
                plan = build_prefill_plan(request.ids[:row.logical_end], (hit,), pages,
                                          num_kernel_pages=cache[0].shape[0], provenance=w.provenance,
                                          cached_prefix_end=row.logical_start)
            else:
                plan = native_stage_plan(tuple(tokens[row.original_start:row.original_end].tolist()),
                                         row.logical_start, pages, num_kernel_pages=cache[0].shape[0],
                                         provenance=w.provenance)
            selected = [row.original_start + position - row.logical_start for position in plan.positions]
            all_slots = list(plan.slot_mapping) + [slot for body in plan.steps if isinstance(body, ReuseBody)
                                                    for slot in body.destination_slots]
            if len(all_slots) != len(set(all_slots)) or written.intersection(all_slots):
                raise RuntimeError("actual mixed-batch cache write ownership overlaps")
            written.update(all_slots)
            selected_tensor = w.torch.tensor(selected, device=tokens.device, dtype=w.torch.long)
            for index in w.fa_layers:
                actual = w.fa_meta(index, metadata)
                if (tuple(actual.block_tables[row.batch_index, :page_count].tolist()) != pages
                        or tuple(actual.slot_mapping.index_select(0, selected_tensor).tolist()) != plan.slot_mapping):
                    raise RuntimeError("mixed compact slots differ from the native per-layer owner")
            stage = Stage(row, plan, prepare_attention_layout(plan, tokens.device), len(gather),
                          len(gather) + len(selected), request, capsule)
            if not row.native_decode:
                chunk = w.chunk_metadata((0, row.rows), tokens.device)
                for index in w.gdn_layers:
                    view = native_prefill_view(w.gdn_meta(index, metadata), row.prefill_index, row.rows, chunk)
                    stage.views[index] = view
                    if stage.hot:
                        stage.admissions[index] = prepare_gdn_slot(w.gdn_layers[index], view, w, row.rows,
                                                                   bool(row.logical_start))
                if stage.hot:
                    first_view = stage.views[next(iter(w.gdn_layers))]
                    left = stage.plan.fia_spans[0].packed_end
                    prepare_gdn_span_inputs(first_view, left, bool(row.logical_start), w.chunk_metadata)
                    prepare_gdn_span_inputs(first_view, len(stage.plan.input_ids) - left, True, w.chunk_metadata)
            stages.append(stage)
            gather.extend(selected)
        return stages, gather, decode_views

    def gdn_hook(self, index, stages, metadata, pending, decode_views):
        w = self.worker

        def wrap(previous):
            def forward(layer, mixed_qkv, b, a, core_attn_out):
                from vllm_ascend.ops import gdn as native_gdn
                from .gdn import gdn_hot_core

                parent = w.gdn_meta(index, metadata)
                if parent.num_decodes:
                    view = decode_views[index]
                    with layer_metadata(metadata, layer.prefix, view):
                        previous(mixed_qkv[:parent.num_decodes], b[:parent.num_decodes], a[:parent.num_decodes],
                                 core_attn_out[:parent.num_decodes])
                for stage in stages:
                    if stage.rows.native_decode:
                        continue
                    start, end = stage.packed_start, stage.packed_end
                    view = stage.views[index]
                    if stage.hot:
                        capsule = stage.capsule.gdn[index]
                        item = gdn_hot_core(layer, mixed_qkv[start:end], b[start:end], a[start:end],
                                            core_attn_out[start:end], left_rows=stage.plan.fia_spans[0].packed_end,
                                            capsule=capsule, provenance=capsule.provenance, metadata=view,
                                            chunk=native_gdn.chunk_gated_delta_rule,
                                            fused_gdn_gating=native_gdn.DeviceOperator.fused_gdn_gating,
                                            chunk_meta_factory=w.chunk_metadata,
                                            retained_prefix=bool(stage.rows.logical_start),
                                            prepared_slot=stage.admissions[index])
                        pending[stage.rows.request_id, index] = item
                    else:
                        with layer_metadata(metadata, layer.prefix, view):
                            previous(mixed_qkv[start:end], b[start:end], a[start:end], core_attn_out[start:end])
                if w.qualify and not bool(core_attn_out.isfinite().all()):
                    raise RuntimeError(f"nonfinite mixed GDN output at layer {index}")
            return forward
        return wrap

    def fa_hook(self, index, stages, mask, touched, expected_fa):
        w = self.worker

        def wrap(previous):
            def forward(layer, query, key, value, output_shape=None, output_dtype=None):
                if output_dtype is not None and output_dtype != query.dtype:
                    raise RuntimeError("unsupported full attention output dtype")
                from .fa import hybrid_attention_prefill

                if output_shape is not None or index in touched:
                    raise RuntimeError("unsupported or repeated mixed FA call")
                touched.add(index)
                outputs = []
                for stage in stages:
                    start, end = stage.packed_start, stage.packed_end
                    bodies = {stage.capsule.digest: stage.capsule.fa[index]} if stage.hot else {}
                    outputs.append(hybrid_attention_prefill(stage.layout, (layer.kv_cache[0], layer.kv_cache[1]), query[start:end],
                                                            key[start:end], value[start:end], bodies, index, mask,
                                                            verify_writes=w.qualify))
                    if w.qualify and stage.hot:
                        from .fa import read_attention_slots
                        from .worker import cache_digest

                        body = next(step for step in stage.plan.steps if isinstance(step, ReuseBody))
                        slots = w.torch.tensor(body.destination_slots, device=query.device, dtype=w.torch.int32)
                        expected_fa[stage.rows.request_id, index] = cache_digest(*read_attention_slots(
                            (layer.kv_cache[0], layer.kv_cache[1]), slots))
                return w.torch.cat(outputs, dim=0)
            return forward
        return wrap

    def native_mtp(self, original, count, ids, positions, intermediate, embedded, metadata, kwargs):
        """Keep native decode/verification intact. Verify before the first state write."""
        w = self.worker
        active = set(w.schedule.num_scheduled_tokens).intersection(self.pending)
        if not active:
            return original(count, ids, positions, intermediate, embedded, **kwargs)
        from .rows import NativeRequestRows
        from .worker import cache_digest, fa_cache
        from .fa import read_attention_slots
        from .gdn import conv_history
        pending = {}
        for rid in active:
            proof = self.pending[rid]
            idx = w.runner.input_batch.req_id_to_index[rid]
            start = w.runner.requests[rid].num_computed_tokens
            n = w.schedule.num_scheduled_tokens[rid]
            if start != proof.endpoint:
                raise RuntimeError("native handoff skipped or rewound logical rows")
            row = NativeRequestRows(rid, idx, 0, n, start, start+n, len(proof.request.ids),
                                    start >= len(proof.request.ids), None)
            slots, seen = {}, {}
            body = next(step for step in proof.plan.steps if isinstance(step, ReuseBody))
            for i, layer in w.fa_layers.items():
                meta = w.fa_meta(i, metadata)
                if tuple(meta.block_tables[idx, :len(proof.plan.page_table)].tolist()) != proof.plan.page_table:
                    raise RuntimeError("native attention pages changed across HYPIC handoff")
                location = w.torch.tensor(body.destination_slots, device=positions.device, dtype=w.torch.int32)
                seen[i] = cache_digest(*read_attention_slots(fa_cache(layer), location))
            pending[rid] = row, slots, seen

        def check_layer(i):
            def hook(previous):
                def checked(layer, mixed_qkv, b, a, core_attn_out):
                    from ..adapters.v030 import native_slot
                    from vllm_ascend.attention.utils import wait_for_kv_layer_from_connector
                    wait_for_kv_layer_from_connector(layer.prefix)
                    meta = w.gdn_meta(i, metadata)
                    for rid, (row, slots, seen) in pending.items():
                        slot = native_slot(meta, row.batch_index)
                        slots[i] = slot
                        conv, state = layer.kv_cache
                        seen[i] = cache_digest(conv_history(conv[slot]), state[slot])
                    return previous(mixed_qkv, b, a, core_attn_out)
                return checked
            return hook

        with w.layer_methods("_forward_core", [(layer, check_layer(i)) for i, layer in w.gdn_layers.items()]):
            result = original(count, ids, positions, intermediate, embedded, **kwargs)
        for rid, (row, slots, seen) in pending.items():
            proof = self.pending[rid]
            if seen != proof.hashes:
                mismatch = [i for i in proof.hashes if seen.get(i) != proof.hashes[i]]
                raise RuntimeError(f"unverified state transfer at {row.logical_start}, layers {mismatch}")
            if row.native_decode:
                self.emit(proof, row, slots, seen, len(w.schedule.num_scheduled_tokens))
                del self.pending[rid]
            else:
                self.after([row], metadata, {rid: (slots, seen)}, canonical=False, compact=False)
        return result

    def state_slots(self, row, metadata):
        w = self.worker
        return {index: int(w.gdn_meta(index, metadata).non_spec_state_indices_tensor[row.batch_index].item())
                for index in w.gdn_layers}

    def before(self, rows, metadata):
        w = self.worker
        before = {}
        for row in rows:
            proof = self.pending.get(row.request_id)
            if proof is None:
                continue
            if row.logical_start != proof.endpoint:
                raise RuntimeError("qualified mixed request rewound or skipped logical rows")
            for index in w.fa_layers:
                native = w.fa_meta(index, metadata)
                pages = tuple(native.block_tables[row.batch_index, :len(proof.plan.page_table)].tolist())
                if pages != proof.plan.page_table:
                    raise RuntimeError("mixed continuation changed the reused FA page row")
            slots = self.state_slots(row, metadata)
            snap = w.snapshot(proof.plan, slots)
            if snap != proof.hashes:
                raise RuntimeError(f"mixed native cache handoff differs before position {row.logical_start}")
            before[row.request_id] = slots, snap
        return before

    def after(self, rows, metadata, before, *, canonical, compact):
        w = self.worker
        for row in rows:
            if row.request_id not in before:
                continue
            proof = self.pending[row.request_id]
            slots, snap = before[row.request_id]
            if canonical:
                self.emit(proof, row, slots, snap, len(rows))
                del self.pending[row.request_id]
                continue
            after = w.snapshot(proof.plan, slots)
            proof.stages.append({"start": row.logical_start, "rows": row.rows,
                                 "kind": "prompt_tail" if row.is_prompt else "mixed_decode",
                                 "source_slots": proof.slots, "slots": slots, "before": snap, "after": after,
                                 "compact_forward": compact})
            proof.slots, proof.hashes, proof.endpoint = slots, after, row.logical_end

    def hit_receipt(self, stage, batch_size, native_decodes):
        w = self.worker
        req = stage.request
        with (w.output / f"hit-{w.rank}.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps({"request_id": req.probe_id, "rank": w.rank, "physical_npu": w.physical,
                                   "serving_pid": os.getpid(),
                                   "source_sha256": w.provenance.producer_sha256,
                                   "segment_sha256": stage.capsule.digest, "segment_start": req.start,
                                   "segment_length": req.length,
                                   "native_prefix_tokens": self.known[req.request_id].cached_prefix,
                                   "prefill_start_tokens": stage.rows.logical_start,
                                   "stage_end": req.stage_end, "skipped_rows": req.length - 8,
                                   "gdn_layers": sorted(w.gdn_layers), "fa_layers": sorted(w.fa_layers),
                                   "readback_enabled": w.qualify, "batch_compaction": True,
                                   "input_batch_requests": batch_size,
                                   "input_batch_native_decodes": native_decodes}) + "\n")

    def emit(self, proof, row, slots, readback, batch_size):
        import os

        w = self.worker
        body = next(step for step in proof.plan.steps if isinstance(step, ReuseBody))
        with (w.output / f"rank-{w.rank}.jsonl").open("a", encoding="utf-8") as file:
            for index, written in sorted(proof.written.items()):
                stages = [{"logical_start": stage["start"], "rows": stage["rows"], "kind": stage["kind"],
                           "source_state_slot": stage["source_slots"].get(index),
                           "target_state_slot": stage["slots"].get(index),
                           "before_sha256": stage["before"][index], "after_sha256": stage["after"][index],
                           "compact_forward": stage["compact_forward"]} for stage in proof.stages]
                record = {"request_id": proof.request.probe_id, "rank": w.rank, "layer": index,
                          "physical_npu": w.physical, "serving_pid": os.getpid(),
                          "source_sha256": w.provenance.producer_sha256, "segment_sha256": body.hit.segment_sha256,
                          "kind": "gdn" if index in slots else "fa", "local_body_start": body.hit.seam,
                          "global_body_start": body.hit.start + body.hit.seam,
                          "body_tokens": len(body.destination_slots),
                          "logical_positions": list(range(body.hit.start + body.hit.seam, body.hit.end)),
                          "cache_write_sha256": written, "cache_write_readback_sha256": written,
                          "decode_handoff_sha256": proof.hashes[index], "decode_readback_sha256": readback[index],
                          "hit": True, "written": True, "decode_handoff": True,
                          "handoff_scope": "batched_native_decode", "native_decode_batch_size": batch_size,
                          "hypic_prefill_end": proof.plan.sequence_length,
                          "native_decode_position": row.logical_start, "native_prefill_handoffs": stages}
                record.update({"state_slot": proof.written_slots[index], "decode_state_slot": slots[index]}
                              if index in slots else {"physical_slots": list(body.destination_slots),
                                                      "decode_physical_slots": list(body.destination_slots)})
                file.write(json.dumps(record, separators=(",", ":")) + "\n")
