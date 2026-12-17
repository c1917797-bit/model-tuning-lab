"""Reuse only the position-independent input linear maps in GDN layer zero.

All rows still run through the native convolution, recurrence, attention, MLP,
MTP proposal and verification. The cache owns no model state or KV pages.
"""
from dataclasses import dataclass
import hashlib
import json
import os

from .plan import segment_digest
from .routing import pure_prompt, resolve


@dataclass(frozen=True, eq=False)
class _Document:
    digest: str
    ids: tuple
    values: dict
    shapes: tuple


@dataclass(frozen=True)
class _Span:
    request: object
    document: _Document
    begin: int       # absolute position in the full prompt
    end: int
    packed: int      # corresponding row in the prepared InputBatch

    @property
    def length(self):
        return self.end - self.begin


class ProjectionReuse:
    """One instance per eager 0.30 TP worker, sharing its bounded public LRU."""

    def __init__(self, worker):
        self.w = worker
        layer = worker.gdn_layers[0]
        names = (("in_proj_qkv", "in_proj_ba", "in_proj_z") if hasattr(layer, "in_proj_qkv")
                 else ("in_proj_qkvz", "in_proj_ba"))
        self.modules = {name: getattr(layer, name) for name in names}
        if len(set(map(id, self.modules.values()))) != len(names):
            raise RuntimeError("expected independent first-layer projections")

    def _record(self, event, req, digest, **fields):
        w = self.w
        record = dict(event=event, request_id=req.probe_id, rank=w.rank,
                      serving_pid=os.getpid(), physical_npu=w.physical,
                      source_sha256=w.provenance.producer_sha256, layer=0,
                      segment_sha256=digest, segment_start=req.start,
                      segment_length=req.length, **fields)
        with (w.output / f"projection-{w.rank}.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, separators=(",", ":")) + "\n")

    @staticmethod
    def _project(native, x):
        out, bias = native(x)
        if bias is not None or out.ndim != 2 or out.shape[0] != x.shape[0]:
            raise RuntimeError("unsupported first-layer projection result")
        return out

    def _gates(self, native, x):
        # Tiny BA calls can select a split-K reduction. Keep one contiguous
        # GEMM, padded to a multiple of 512, and discard only synthetic rows.
        n = x.shape[0]
        pad = (-n) % 512
        if not pad:
            return self._project(native, x)
        packed = self.w.torch.cat((x, x.new_zeros((pad, x.shape[1]))), dim=0)
        return self._project(native, packed)[:n].clone()

    def _run(self, call, count, operation):
        seen = set()

        def hook(name):
            def install(native):
                def forward(module, x):
                    if name in seen or x.ndim != 2 or x.shape[0] != count:
                        raise RuntimeError("unexpected first-layer projection invocation")
                    seen.add(name)
                    return operation(name, native, x), None
                return forward
            return install

        hooks = [(module, hook(name)) for name, module in self.modules.items()]
        with self.w.layer_methods("forward", hooks):
            result = call()
        if seen != set(self.modules):
            raise RuntimeError("native GDN skipped expected layer-zero projection hooks")
        return result

    def _warm(self, call, count, req, row, valid):
        w = self.w
        digest = segment_digest(req.ids)
        # Publication requires the entire isolated, explicitly approved document.
        # The worker clears uncommitted parts on finish or cancellation.
        prior = w.warming.pop(req.request_id, None)
        if row.logical_start == 0:
            prior = (digest, 0, {name: [] for name in self.modules})
        ready = (valid and digest in w.public and req.start == 0 and req.length == len(req.ids)
                 and prior is not None and prior[:2] == (digest, row.logical_start))
        tag = f"warm:{digest}:{row.logical_start}:{row.logical_end}"
        if not w.agree(req, ready, tag):
            return call()
        parts = prior[2]

        def capture(name, native, x):
            value = self._project(native, x)
            cached = self._gates(native, x) if name == "in_proj_ba" and x.shape[0] % 512 else value
            parts[name].append(cached.detach().clone())
            return value

        result = self._run(call, count, capture)
        if row.logical_end < len(req.ids):
            w.warming[req.request_id] = (digest, row.logical_end, parts)
            return result
        values = {k: v[0] if len(v) == 1 else w.torch.cat(v, dim=0) for k, v in parts.items()}
        valid = all(t.shape[0] == len(req.ids) and bool(t.isfinite().all()) for t in values.values())
        size = sum(t.untyped_storage().nbytes() for t in values.values())
        shapes = tuple(t.shape[0] for t in next(iter(parts.values())))
        publication = w.capsules.plan(_Document(digest, req.ids, values, shapes), size)
        admitted = w.agree(req, valid and publication.admitted, publication.signature)
        if admitted:
            w.capsules.commit(publication)
        self._record("warm", req, digest, admitted=admitted, finite=valid,
                     capsule_bytes=size, cache_bytes=w.capsules.resident_bytes,
                     cache_max_bytes=w.capsules.max_bytes, modules=list(values),
                     chunks=len(next(iter(parts.values()))))
        return result

    def _match(self, req, row):
        # Resolve one whole authorized document, then intersect it with each
        # physical stage. A repeated substring alone cannot authorize a hit.
        match = resolve(req, self.w.capsules, req.cached_prefix, len(req.ids))
        if match is None:
            return None
        hit, doc = match
        if doc.digest not in self.w.public or doc.ids != req.ids[hit.start:hit.start+hit.length]:
            return None
        begin = max(hit.start, row.logical_start)
        end = min(hit.start + hit.length, row.logical_end)
        if begin >= end:
            return None
        return _Span(hit, doc, begin, end, row.original_start + begin - row.logical_start)

    def _compare(self, actual, expected):
        if actual.shape != expected.shape or actual.dtype != expected.dtype:
            raise RuntimeError("native projection contract changed")
        # Include the rows before/after the reused span. A different GEMM row
        # count can also change rounding on the recomputed part of the frame.
        left = actual.contiguous().view(dtype=self.w.torch.uint8)
        right = expected.contiguous().view(dtype=self.w.torch.uint8)
        mismatch = (left != right).view(*actual.shape, actual.element_size()).any(-1)
        n = int(mismatch.sum().item())
        info = dict(exact=n == 0, differing_values=n, shape=list(actual.shape))
        if n:
            first = int(mismatch.flatten().int().argmax().item())
            info["first_row"], info["first_column"] = divmod(first, actual.shape[1])
            info["max_abs"] = float((actual.float() - expected.float()).abs().max().item())
        return info

    def _hit(self, call, count, spans):
        w = self.w
        checks = {}
        # A partial QKVZ call can switch GEMM reduction order, even for
        # prefix rows wholly outside the document. Preserve all those native
        # calls. Only reuse wide linear maps on complete, equally sized tiles.
        wide = sum(span.length for span in spans) == count
        for span in spans:
            cursor = 0
            offset = span.begin - span.request.start
            for n in span.document.shapes:
                if max(cursor, offset) < min(cursor+n, offset+span.length) and n != count:
                    wide = False
                cursor += n
        reused = []

        def reuse(name, native, x):
            if name != "in_proj_ba" and not wide:
                return self._project(native, x)
            reused.append(name)
            cursor, cold = 0, []
            for span in spans:
                if cursor < span.packed:
                    cold.append(x[cursor:span.packed])
                cursor = span.packed + span.length
            if cursor < count:
                cold.append(x[cursor:])
            fresh = self._gates(native, w.torch.cat(cold, dim=0)) if cold else None
            cursor, fresh_row, pieces = 0, 0, []
            for span in spans:
                if cursor < span.packed:
                    n = span.packed - cursor
                    pieces.append(fresh[fresh_row:fresh_row+n])
                    fresh_row += n
                offset = span.begin - span.request.start
                cached = span.document.values[name][offset:offset+span.length]
                pieces.append(cached)
                cursor = span.packed + span.length
            if cursor < count:
                pieces.append(fresh[fresh_row:])
            # Never expose cached storage to a native consumer that may update
            # projections in place, even when the entire stage is a single hit.
            output = w.torch.cat(pieces, dim=0)
            if w.qualify:
                checks[name] = self._compare(output, self._project(native, x))
            return output

        result = self._run(call, count, reuse)
        w.capsules.touch(span.document.digest for span in spans)
        exact = all(item["exact"] for item in checks.values()) if w.qualify else None
        for span in spans:
            self._record("hit", span.request, span.document.digest,
                         logical_start=span.begin, logical_end=span.end, packed_start=span.packed,
                         projection_rows_reused=span.length, input_batch_requests=len(spans),
                         frame_rows=count, verified=w.qualify, exact=exact,
                         reused_modules=reused, wide_reuse=wide,
                         modules=checks if w.qualify else reused)
        return result

    def forward(self, original, count, ids, positions, intermediate, embedded, **kwargs):
        w = self.w
        schedule = w.schedule

        def call():
            return original(count, ids, positions, intermediate, embedded, **kwargs)

        if (schedule is None or intermediate is not None or positions is None or not w.public
                or schedule.scheduled_spec_decode_tokens or schedule.scheduled_encoder_inputs
                or not schedule.num_scheduled_tokens
                or any(k not in w.batch.known for k in schedule.num_scheduled_tokens)):
            return call()
        meta = w.metadata()
        if not pure_prompt(schedule, w.gdn_meta(0, meta), count):
            return call()
        rows = w.batch.frame(count, positions, meta)
        requests = [w.batch.known[r.request_id] for r in rows]
        tokens = ids if ids is not None else w.runner.input_ids.gpu[:count]
        valid = (tokens.ndim == 1 and tokens.numel() == count and
                 all(tuple(tokens[r.original_start:r.original_end].tolist()) ==
                     req.ids[r.logical_start:r.logical_end] for r, req in zip(rows, requests)))
        if len(rows) == 1 and requests[0].mode == "warm":
            return self._warm(call, count, requests[0], rows[0], valid)
        if any(req.mode == "warm" for req in requests):
            return call()

        spans = [self._match(req, r) for req, r in zip(requests, rows)]
        plan = [(s.request.request_id, s.document.digest, s.request.start, s.begin, s.end, s.packed)
                if s is not None else None for s in spans]
        tag = hashlib.sha256(json.dumps([count, plan], separators=(",", ":")).encode()).hexdigest()
        if not w.agree(requests[0], valid and all(spans), tag):
            return call()
        return self._hit(call, count, spans)
