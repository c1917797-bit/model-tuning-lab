"""Observe an ordered diagnostic at the real MTP1 sampler. No logits or prompt exports."""
from functools import wraps
from hashlib import sha256
import json
import os
from pathlib import Path
import struct


def digest(tokens):
    return sha256(struct.pack(f"<{len(tokens)}I", *tokens)).hexdigest()


def describe(counts, flat, outputs, vocab):
    if len(counts) != len(outputs) or any(c not in (0, 1) for c in counts) or sum(counts) != len(flat):
        raise ValueError("unexpected MTP1 output")
    cursor, result = 0, []
    for count, values in zip(counts, outputs):
        real = [i for i in values if 0 <= i < vocab]
        if not real or len(real) > count+1 or values[:len(real)] != real:
            raise ValueError("invalid MTP1 padding")
        accepted = None
        if count:
            accepted = flat[cursor] == real[0]
            if accepted != (len(real) == 2):
                raise ValueError("unexpected greedy acceptance")
            cursor += 1
        result.append([len(real), accepted, digest(real[:1]), digest(real)])
    return result


def register():
    if not os.environ.get("Q38_SAMPLE"):
        return
    import torch
    from vllm_ascend.worker.model_runner_v1 import NPUModelRunner
    old = NPUModelRunner._sample
    if getattr(old, "_instrument_mtp1", False):
        return
    directory = Path(os.environ["Q38_SAMPLE"])
    stream, rank, serial = None, None, 0
    known = {}

    @wraps(old)
    def sample(self, logits, spec_decode_metadata):
        nonlocal stream, rank, serial
        b = self.input_batch
        reqs = list(b.req_ids)
        if not reqs:
            return old(self, logits, spec_decode_metadata)
        for rid in reqs:
            if rid not in known:
                prompt = getattr(self.requests.get(rid), "prompt_token_ids", None)
                if prompt is None or len(prompt) != 32768:
                    return old(self, logits, spec_decode_metadata)
                known[rid] = digest(prompt)
        if stream is None:
            rank = torch.distributed.get_rank()
            stream = (directory / f"sample-{rank}.jsonl").open("x", encoding="utf-8", buffering=1)
        meta = spec_decode_metadata
        counts = [int(c) for c in meta.num_draft_tokens] if meta is not None else [0]*len(reqs)
        q = self.query_start_loc.np
        rows = [[known[rid], int(b.num_computed_tokens_cpu[i]), int(q[i+1]-q[i]), counts[i]]
                for i,rid in enumerate(reqs)]
        out = old(self, logits, spec_decode_metadata)
        serial += 1
        results = None
        if rank == 0:
            tokens = out.sampled_token_ids.detach().cpu().tolist()
            flat = meta.draft_token_ids.detach().cpu().flatten().tolist() if sum(counts) else []
            try:
                results = describe(counts, flat, tokens, logits.shape[-1])
            except ValueError as exc:
                # A failed observation invalidates this audit, not the serving run.
                results = {"error": str(exc)}
        print(json.dumps(dict(step=serial, rank=rank, rows=rows, results=results),
                         separators=(",", ":")),file=stream)
        return out

    sample._instrument_mtp1 = True
    NPUModelRunner._sample = sample
