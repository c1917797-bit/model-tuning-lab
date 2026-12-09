"""Use an actual native mixed-batch observation and a post-finish reorder."""

import json
from pathlib import Path

from ascend_prefill_plan import CacheProvenance
from vllm_batch_plan import native_request_rows, native_stage_plan


def main():
    source = Path(__file__).parent / "fixtures/native_batch_contract.json"
    observed = json.loads(source.read_text())
    fa, gdn = observed["metadata_fa"], observed["metadata_gdn"]
    mapped = native_request_rows(observed["scheduled"], observed["resident"],
                                 fa["query_start_loc"]["values"], fa["seq_lens"]["values"],
                                 num_decodes=gdn["num_decodes"])
    assert [row.rows for row in mapped] == [1, 1536, 27648]
    assert [row.prefill_index for row in mapped] == [None, 0, 1]
    assert [row.logical_start for row in mapped] == [32768, 30720, 3072]
    # Actual late probe ordering after request 1 finished: dict order 0,2,3;
    # prepared native tensor order 3,0,2.
    scheduled = {"0": 1, "2": 1, "3": 1}
    resident = {"0": {"batch_index": 1, "runner_computed": 32773, "prompt_tokens": 32768},
                "2": {"batch_index": 2, "runner_computed": 32772, "prompt_tokens": 32768},
                "3": {"batch_index": 0, "runner_computed": 32771, "prompt_tokens": 32768}}
    mapped = native_request_rows(scheduled, resident, [0, 1, 2, 3], [32772, 32774, 32773], num_decodes=3)
    assert [row.request_id for row in mapped] == ["3", "0", "2"]
    try:
        native_request_rows(scheduled, resident, [0, 1, 2, 3], [32774, 32773, 32772], num_decodes=3)
    except ValueError:
        pass
    else:
        raise AssertionError("scheduler dictionary order was incorrectly accepted as tensor order")
    provenance = CacheProvenance("a", "b" * 64, "c" * 64, "d" * 64, 0)
    plan = native_stage_plan([22], 32768, list(range(257)), num_kernel_pages=300, provenance=provenance)
    assert plan.input_ids == (22,) and plan.positions == (32768,) and plan.slot_mapping == (32768,)
    assert plan.fia_metadata()["actual_seq_lengths"] == (1,)
    assert plan.fia_metadata()["actual_seq_lengths_kv"] == (32769,)
    print(json.dumps({"actual_mixed_rows": True, "post_finish_reorder": True,
                      "wrong_tensor_order_rejected": True, "native_decode_span": True}))


if __name__ == "__main__":
    main()
