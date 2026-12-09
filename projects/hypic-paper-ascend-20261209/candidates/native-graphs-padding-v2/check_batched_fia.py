"""CPU equivalence of fused FA spans, cache writes, and frame rejection gates."""

from dataclasses import replace
import json
from unittest.mock import patch

import torch

from ascend_prefill_plan import CacheProvenance, SegmentHit, build_prefill_plan, segment_digest
from vllm_batch_plan import native_stage_plan
import vllm_hypic_fa as fa


def must_reject(call):
    try:
        call()
    except (ValueError, RuntimeError):
        return
    raise AssertionError("invalid fused frame was accepted")


def main():
    torch.manual_seed(17)
    provenance = CacheProvenance("software-only", "1" * 64, "2" * 64, "3" * 64, 0)
    document = tuple(range(100, 124))
    ids = (1,) * 7 + document + (2,) * 17
    hit = SegmentHit(7, 31, 8, segment_digest(document), provenance)
    plans = [native_stage_plan((9,), 192, (0, 1), num_kernel_pages=8, provenance=provenance),
             native_stage_plan((9,) * 32, 128, (2, 3), num_kernel_pages=8, provenance=provenance),
             build_prefill_plan(ids, (hit,), (4,), num_kernel_pages=8, provenance=provenance)]
    layouts = tuple(fa.prepare_attention_layout(plan, "cpu") for plan in plans)
    batch = fa.prepare_attention_batch(layouts)
    assert batch.counts == tuple(len(plan.input_ids) for plan in plans)
    assert batch.packed_query_ends[-1] == sum(batch.counts)
    body = fa.CachedAttentionBody(provenance, 3, segment_digest(document), 8,
                                 torch.randn(16, 1, 256).bfloat16(), torch.randn(16, 1, 256).bfloat16())
    bodies = ({}, {}, {body.segment_sha256: body})
    total = sum(batch.counts)
    query = torch.randn(total, 6, 256).bfloat16()
    key = torch.randn(total, 1, 256).bfloat16()
    value = torch.randn(total, 1, 256).bfloat16()
    original_cache = (torch.randn(8, 128, 1, 256).bfloat16(), torch.randn(8, 128, 1, 256).bfloat16())
    mask = torch.zeros(2048, 2048, dtype=torch.int8)
    calls = {"write": 0, "attention": 0}

    def writer(**kwargs):
        calls["write"] += 1
        slots = kwargs["slot_mapping"].long()
        kwargs["key_cache"][slots // 128, slots % 128] = kwargs["key"]
        kwargs["value_cache"][slots // 128, slots % 128] = kwargs["value"]

    def attention(**kwargs):
        calls["attention"] += 1
        output, start = [], 0
        for row, (end, kv_len) in enumerate(zip(kwargs["actual_seq_lengths"], kwargs["actual_seq_lengths_kv"])):
            positions = torch.arange(kv_len)
            pages = kwargs["block_table"][row, positions // 128].long()
            keys = kwargs["key"][pages, positions % 128].view(kv_len, 1, 256).expand(-1, 6, -1).float()
            values = kwargs["value"][pages, positions % 128].view(kv_len, 1, 256).expand(-1, 6, -1).float()
            q = kwargs["query"][start:end].float()
            scores = torch.einsum("thd,shd->hts", q, keys) * kwargs["scale"]
            logical_queries = torch.arange(kv_len - end + start, kv_len)
            scores.masked_fill_(positions.view(1, 1, -1) > logical_queries.view(1, -1, 1), float("-inf"))
            output.append(torch.einsum("hts,shd->thd", scores.softmax(-1), values).to(query.dtype))
            start = end
        return torch.cat(output), None

    serial_cache = tuple(t.clone() for t in original_cache)
    fused_cache = tuple(t.clone() for t in original_cache)
    with patch.object(fa, "_native_ops", lambda: (writer, attention)):
        serial, offset = [], 0
        for layout, body_map, count in zip(layouts, bodies, batch.counts):
            serial.append(fa.hybrid_attention_prefill(layout, serial_cache, query[offset:offset + count],
                                                      key[offset:offset + count], value[offset:offset + count],
                                                      body_map, 3, mask, verify_writes=True))
            offset += count
        assert calls == {"write": 3, "attention": 3}
        calls.update(write=0, attention=0)
        combined = fa.batched_hybrid_attention_prefill(batch, fused_cache, query, key, value, bodies, 3, mask,
                                                       verify_writes=True)
        assert calls == {"write": 1, "attention": 1}
        assert torch.equal(torch.cat(serial), combined)
        assert all(torch.equal(left, right) for left, right in zip(serial_cache, fused_cache))
        wrong = ({}, {}, {body.segment_sha256: replace(body, provenance=replace(provenance, tp_rank=1))})
        must_reject(lambda: fa.batched_hybrid_attention_prefill(batch, fused_cache, query, key, value, wrong, 3, mask))
        bad = replace(batch, logical_kv_ends=(1,) * len(batch.logical_kv_ends))
        must_reject(lambda: fa.batched_hybrid_attention_prefill(bad, fused_cache, query, key, value, bodies, 3, mask))
        batch.write_slots.fill_(0)
        must_reject(lambda: fa.batched_hybrid_attention_prefill(batch, fused_cache, query, key, value, bodies, 3, mask))
    must_reject(lambda: fa.prepare_attention_batch((layouts[0], layouts[0])))
    print(json.dumps({"scope": "CPU_reference_not_native_FIA_or_E2E", "decode_tail_and_hot_spans": True,
                      "outputs_bitwise_equal": True, "cache_bytes_bitwise_equal": True,
                      "cache_and_attention_calls": "3-to-1", "overlap_mutation_wrong_rank_rejected": True,
                      "npu_gate": "not_run"}))


if __name__ == "__main__":
    main()
