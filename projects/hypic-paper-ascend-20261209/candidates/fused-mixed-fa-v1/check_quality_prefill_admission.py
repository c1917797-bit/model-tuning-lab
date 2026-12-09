"""CPU thread controls for whole-prompt quality admission with overlapping decode."""

import json
from threading import Lock
import time

from run_vllm_hypic_activation import execute_quality_block


def main():
    block = [{"id": index, "prompt_token_ids": [1] * 20000} for index in range(4)]
    state = {"prefills": 0, "max_prefills": 0, "decodes": 0, "max_decodes": 0}
    lock = Lock()

    def request(case, on_first_token):
        assert on_first_token is not None
        with lock:
            state["prefills"] += 1
            state["max_prefills"] = max(state["max_prefills"], state["prefills"])
        time.sleep(0.01)
        with lock:
            state["prefills"] -= 1
            state["decodes"] += 1
            state["max_decodes"] = max(state["max_decodes"], state["decodes"])
        on_first_token()
        time.sleep(0.04)
        with lock:
            state["decodes"] -= 1
        return case["id"]

    rows, gated = execute_quality_block(block, 4, 30000, request)
    assert rows == [0, 1, 2, 3] and gated
    assert state["max_prefills"] == 1 and state["max_decodes"] >= 2
    assert state["prefills"] == state["decodes"] == 0
    original = [row["prompt_token_ids"][:] for row in block]
    calls = []

    def fail(case, _callback):
        calls.append(case["id"])
        raise ValueError("software request failure")

    try:
        execute_quality_block(block, 4, 30000, fail)
    except (ValueError, RuntimeError):
        pass
    else:
        raise AssertionError("failed task was accepted")
    assert calls == [0]
    assert [row["prompt_token_ids"] for row in block] == original
    short = [{"id": index, "prompt_token_ids": [1] * 100} for index in range(4)]

    def small(case, callback):
        assert callback is None
        return case["id"]

    rows, gated = execute_quality_block(short, 4, 30000, small)
    assert rows == [0, 1, 2, 3] and not gated
    print(json.dumps({"scope": "software_admission_only", "one_new_long_prefill_at_a_time": True,
                      "decodes_overlap": True, "prompts_unchanged": True,
                      "request_failure_prevents_downstream_dispatch": True, "npu_quality_gate": "not_run"}))


if __name__ == "__main__":
    main()
