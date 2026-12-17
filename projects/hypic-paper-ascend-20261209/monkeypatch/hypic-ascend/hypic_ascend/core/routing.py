"""Only reuse exact token sequences from explicitly published, public documents."""
from array import array
from dataclasses import replace
from .plan import segment_digest


def find_body(ids, body, lo, hi):
    """Match an entire body and leave at least one query token in this step."""
    if len(body) <= 8 or lo < 0 or hi > len(ids) or hi - lo <= len(body):
        return None
    start = max(lo, 1)
    data = array("I", ids[start:hi-1]).tobytes()
    target = array("I", body).tobytes()
    pos = data.find(target)
    while pos >= 0:
        if pos % 4 == 0:
            at = start + pos // 4
            if tuple(ids[at:at+len(body)]) == tuple(body):
                return at
        pos = data.find(target, pos + 1)
    return None


def resolve(req, cache, start, end):
    if req.mode == "auto":
        # At most one eligible tile per request and physical prefill stage.
        for item, _ in sorted(cache.entries.values(), key=lambda row: -len(row[0].ids)):
            pos = find_body(req.ids, item.ids, start, end)
            if pos is not None:
                return replace(req, mode="hit", start=pos, length=len(item.ids),
                               cached_prefix=start, stage_end=end), item
        return None
    if req.mode != "hit" or req.start < start or req.start + req.length >= end:
        return None
    ids = req.ids[req.start:req.start + req.length]
    item = cache.lookup(segment_digest(ids), ids)
    if item is None:
        return None
    return replace(req, cached_prefix=start, stage_end=end), item


def pure_prompt(schedule, metadata, count):
    return (not schedule.scheduled_spec_decode_tokens and not schedule.scheduled_encoder_inputs
            and not metadata.num_decodes and not metadata.num_spec_decodes
            and not metadata.num_spec_decode_tokens and metadata.spec_sequence_masks is None
            and metadata.num_prefills == len(schedule.num_scheduled_tokens)
            and metadata.num_actual_tokens == count == sum(schedule.num_scheduled_tokens.values()))
