"""Experimental physical row layout, after scheduling and before metadata refresh.

The v1 batch retains its own request/slot mapping. Do not select, wait for or
drop any request. Use only prompt content, never benchmark or reference data.
"""
from array import array
from hashlib import sha256
import sys


def fingerprint(ids):
    buf = array("I", ids)
    if sys.byteorder != "little":
        buf.byteswap()
    return sha256(buf).digest()


def place(runner, output):
    batch = runner.input_batch
    ids = tuple(batch.req_ids)
    if len(ids) < 2:
        runner._layout_rows = None
        return None
    if (getattr(output, "scheduled_spec_decode_tokens", None)
            or len(output.num_scheduled_tokens) != len(ids)
            or any(output.num_scheduled_tokens.get(r) != 1
                   or batch.num_computed_tokens_cpu[i] < batch.num_prompt_tokens[i]
                   for i, r in enumerate(ids))):
        runner._layout_rows = None
        return None
    if ids == getattr(runner, "_layout_rows", None):
        return None
    prompts = [runner.requests[r].prompt_token_ids for r in ids]
    if any(p is None for p in prompts):
        runner._layout_rows = None
        return None
    keys = [fingerprint(p) for p in prompts]
    # Stable ties preserve the existing order of identical prompts.
    target = tuple(ids[i] for i in sorted(range(len(ids)), key=keys.__getitem__))
    for i, r in enumerate(target):
        j = batch.req_id_to_index[r]
        if i != j:
            batch.swap_states(i, j)
    if tuple(batch.req_ids) != target:
        raise RuntimeError("batch permutation failed")
    runner._layout_rows = target
    return ids, target


def install(model_runner, record):
    native = model_runner._may_reorder_batch
    if getattr(native, "_row_layout", False):
        return

    def reorder(self, scheduler_output):
        native(self, scheduler_output)
        changed = place(self, scheduler_output)
        if changed is not None:
            record(*changed)
    reorder._row_layout = True
    model_runner._may_reorder_batch = reorder
