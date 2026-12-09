"""Read-only observations of the pinned native worker's real mixed batches."""

from dataclasses import fields, is_dataclass
import hashlib
import json
import os
from pathlib import Path


def register():
    target = os.environ.get("HYPIC_BATCH_PROBE_ROOT")
    if not target:
        return
    import torch
    from vllm.distributed import get_tp_group
    from vllm.forward_context import get_forward_context
    from vllm_ascend.worker.worker import NPUWorker

    previous_load = NPUWorker.load_model

    def load(worker, *args, **kwargs):
        result = previous_load(worker, *args, **kwargs)
        runner = worker.model_runner
        rank = get_tp_group().rank_in_group
        root = Path(target)
        root.mkdir(parents=True, exist_ok=True)
        execute, forward = runner.execute_model, runner._model_forward
        current = None
        source = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

        def summarize(value, depth=0):
            if isinstance(value, torch.Tensor):
                report = {"shape": list(value.shape), "dtype": str(value.dtype), "device": str(value.device),
                          "stride": list(value.stride()), "data_ptr": value.data_ptr()}
                if value.numel() <= 8192 and value.ndim <= 2:
                    report["values"] = value.tolist()
                return report
            if value is None or isinstance(value, (str, int, float, bool)):
                return value
            if isinstance(value, (list, tuple)) and len(value) <= 64:
                return [summarize(item, depth + 1) for item in value]
            if is_dataclass(value) and depth < 3:
                # Ascend attaches Conv/chunk helpers after constructing the
                # upstream dataclass, so fields() alone omits live ABI data.
                names = {field.name for field in fields(value)} | set(vars(value))
                return {name: summarize(getattr(value, name), depth + 1) for name in sorted(names)}
            return str(type(value))

        def run(schedule, *a, **k):
            nonlocal current
            current = schedule
            try:
                return execute(schedule, *a, **k)
            finally:
                current = None

        def observe(count, ids, positions, intermediate, embedded, **k):
            if current is not None and len(current.num_scheduled_tokens) > 1:
                metadata = get_forward_context().attn_metadata
                names = [name for name in metadata if "layers.0." in name or "layers.1." in name
                         or "layers.2." in name or "layers.3." in name or "layers.7." in name]
                resident = {}
                for req_id in current.num_scheduled_tokens:
                    state = runner.requests.get(req_id)
                    index = getattr(runner.input_batch, "req_id_to_index", {}).get(req_id)
                    prompt = getattr(state, "prompt_token_ids", None)
                    resident[req_id] = {"batch_index": index,
                                        "runner_computed": getattr(state, "num_computed_tokens", None),
                                        "prompt_tokens": len(prompt) if prompt is not None else None}
                record = {"scope": "read_only_native_mixed_batch_contract", "rank": rank,
                          "serving_pid": os.getpid(), "observer_sha256": source,
                          "scheduled_tokens": current.num_scheduled_tokens, "forward_rows": count,
                          "new_requests": [row.req_id for row in current.scheduled_new_reqs],
                          "cached_requests": summarize(current.scheduled_cached_reqs),
                          "resident": resident,
                          "positions_first": positions[..., :4].tolist(),
                          "positions_last": positions[..., -4:].tolist(),
                          "metadata": {name: summarize(metadata[name]) for name in names}}
                with (root / f"batch-{rank}.jsonl").open("a", encoding="utf-8") as file:
                    file.write(json.dumps(record) + "\n")
            return forward(count, ids, positions, intermediate, embedded, **k)

        runner.execute_model = run
        runner._model_forward = observe
        return result

    NPUWorker.load_model = load
