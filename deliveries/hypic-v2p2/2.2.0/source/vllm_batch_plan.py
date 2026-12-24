"""Map real native batch rows before any HYPIC compaction or cache mutation."""

from dataclasses import dataclass

from ascend_prefill_plan import CacheProvenance, ComputeSpan, PAGE_SIZE, PrefillPlan


@dataclass(frozen=True)
class NativeRequestRows:
    request_id: str
    batch_index: int
    original_start: int
    original_end: int
    logical_start: int
    logical_end: int
    prompt_tokens: int
    native_decode: bool
    prefill_index: object

    @property
    def rows(self):
        return self.original_end - self.original_start

    @property
    def is_prompt(self):
        return self.logical_start < self.prompt_tokens


def native_request_rows(scheduled_tokens, resident, query_offsets, sequence_lengths, *, num_decodes):
    """Use prepared InputBatch order, including reorder after a request finishes.

    Scheduler dictionary order is not the prepared tensor order. A one-row
    native decode may also be the last prompt row; retain its logical identity.
    """
    count = len(scheduled_tokens)
    if (count < 1 or set(scheduled_tokens) != set(resident) or type(num_decodes) is not int
            or not 0 <= num_decodes <= count or len(query_offsets) != count + 1
            or len(sequence_lengths) != count or query_offsets[0] != 0
            or any(type(value) is not int or value < 0 for value in query_offsets)
            or any(a >= b for a, b in zip(query_offsets, query_offsets[1:]))):
        _frame_diag("counts", count, scheduled_tokens, resident, query_offsets, sequence_lengths, num_decodes)
        raise ValueError("native batch counts or query offsets are inconsistent")
    ordered = [None] * count
    for request_id, info in resident.items():
        index = info["batch_index"]
        if type(index) is not int or not 0 <= index < count or ordered[index] is not None:
            _frame_diag("indices", count, scheduled_tokens, resident, query_offsets, sequence_lengths, num_decodes)
            raise ValueError("prepared batch indices must be unique and dense")
        ordered[index] = request_id
    result = []
    for index, request_id in enumerate(ordered):
        info = resident[request_id]
        rows = scheduled_tokens[request_id]
        start, end = query_offsets[index:index + 2]
        logical_start, prompt = info["runner_computed"], info["prompt_tokens"]
        if (type(rows) is not int or rows != end - start or type(logical_start) is not int
                or logical_start < 0 or type(prompt) is not int or prompt < 1
                or sequence_lengths[index] != logical_start + rows
                or (index < num_decodes and rows != 1)
                or (index >= num_decodes and logical_start + rows > prompt)):
            _frame_diag("identity", count, scheduled_tokens, resident, query_offsets, sequence_lengths, num_decodes)
            raise ValueError("prepared request identity, token range or sequence length differs")
        result.append(NativeRequestRows(request_id, index, start, end, logical_start, logical_start + rows,
                                        prompt, index < num_decodes,
                                        None if index < num_decodes else index - num_decodes))
    if query_offsets[-1] != sum(scheduled_tokens.values()):
        _frame_diag("total", count, scheduled_tokens, resident, query_offsets, sequence_lengths, num_decodes)
        raise ValueError("native total row count differs from the schedule")
    return tuple(result)


def native_stage_plan(stage_token_ids, logical_start, page_table, *, num_kernel_pages, provenance):
    """Build a non-reuse FA span from the actual current stage token IDs.

    Past token IDs are unnecessary: its already-owned native pages provide
    the retained context. This also covers a decode row in a mixed forward.
    """
    tokens = tuple(stage_token_ids)
    if (not isinstance(provenance, CacheProvenance) or not tokens
            or any(type(token) is not int or not 0 <= token < 2**31 for token in tokens)
            or type(logical_start) is not int or logical_start < 0
            or type(num_kernel_pages) is not int or num_kernel_pages < 1):
        raise ValueError("native stage needs actual token IDs, positions and provenance")
    length = logical_start + len(tokens)
    required = (length + PAGE_SIZE - 1) // PAGE_SIZE
    pages = tuple(page_table[:required])
    if (len(pages) != required or len(set(pages)) != required
            or any(type(page) is not int or not 0 <= page < num_kernel_pages for page in pages)):
        raise ValueError("native pages do not cover the logical stage")
    positions = tuple(range(logical_start, length))
    slots = tuple(pages[position // PAGE_SIZE] * PAGE_SIZE + position % PAGE_SIZE for position in positions)
    return PrefillPlan(provenance, length, tokens, positions, slots, pages,
                       (ComputeSpan(logical_start, length, 0, len(tokens)),))


def _frame_diag(tag, count, scheduled_tokens, resident, query_offsets, sequence_lengths, num_decodes):
    """Diagnostic only: dump the frame inputs before an invariant raises."""
    import json, os, pathlib, time
    try:
        root = os.environ.get("QWEN_RUN_EVIDENCE")
        if not root:
            return
        def conv(v, n, tail=False):
            try:
                items = list(v)
                items = items[-n:] if tail else items[:n]
                return [x.item() if hasattr(x, "item") else x for x in items]
            except Exception:
                return repr(v)[:200]
        row = {"diag": "hypic/frame/v1", "tag": tag,
               "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "pid": os.getpid(),
               "count": count, "len_resident": len(resident),
               "sets_equal": set(scheduled_tokens) == set(resident),
               "num_decodes_type": type(num_decodes).__name__, "num_decodes": repr(num_decodes),
               "len_query_offsets": len(query_offsets), "len_sequence_lengths": len(sequence_lengths),
               "query_offsets_head": conv(query_offsets, 24), "query_offsets_tail": conv(query_offsets, 4, True),
               "sequence_lengths_head": conv(sequence_lengths, 24), "sequence_lengths_tail": conv(sequence_lengths, 4, True),
               "scheduled": [(k, repr(v)) for k, v in list(scheduled_tokens.items())[:24]],
               "resident": [(k, repr(v.get("batch_index")), repr(v.get("runner_computed")), repr(v.get("prompt_tokens")))
                            for k, v in list(resident.items())[:24]]}
        target = pathlib.Path(root) / "workers" / ("frame-diag-%d.json" % os.getpid())
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as file:
            file.write(json.dumps(row) + "\n")
    except Exception as error:
        try:
            import os, pathlib
            pathlib.Path(os.environ["QWEN_RUN_EVIDENCE"], "workers", "frame-diag-error.txt").open("a").write(repr(error) + "\n")
        except Exception:
            pass
