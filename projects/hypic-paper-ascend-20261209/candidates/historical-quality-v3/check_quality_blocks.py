"""Frozen-case coverage and native-prefix isolation for task batching."""

from run_vllm_hypic_activation import quality_blocks


def main():
    cases = [{"id": "long-a", "prompt_token_ids": [10] * 1536 + [1]},
             {"id": "long-b", "prompt_token_ids": [10] * 1536 + [2]},
             {"id": "long-c", "prompt_token_ids": [20] * 1536 + [3]},
             {"id": "short-a", "prompt_token_ids": [30] * 10},
             {"id": "short-b", "prompt_token_ids": [30] * 10}]
    blocks = list(quality_blocks(cases, 3))
    actual = [row["id"] for block in blocks for row in block]
    assert len(actual) == len(cases) and set(actual) == {row["id"] for row in cases}
    for block in blocks:
        assert 1 <= len(block) <= 3
        prefixes = [tuple(row["prompt_token_ids"][:1536]) for row in block if len(row["prompt_token_ids"]) >= 1536]
        assert len(set(prefixes)) == len(prefixes)
    assert not any({"long-a", "long-b"} <= {row["id"] for row in block} for block in blocks)
    assert list(quality_blocks([], 3)) == []
    print({"all_frozen_cases_once": True, "shared_native_prefix_separated": True,
           "short_prompts_do_not_force_serial_batches": any(len(block) == 3 for block in blocks),
           "task_accuracy_npu_gate": "not_run"})


if __name__ == "__main__":
    main()
