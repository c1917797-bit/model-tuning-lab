"""Diagnostic only, modeled on apc_mtp_coexist/q38_sample.py.

The hook calls the real Ascend sampler exactly once. It never writes to the
sampler, model state, schedule, logits or outputs. Keep traces on the host.
"""
from functools import wraps
from hashlib import sha256
import json
import os
from pathlib import Path
import struct


def digest(tokens):
    return sha256(struct.pack(f"<{len(tokens)}I", *tokens)).hexdigest()


def describe(counts, flat, outputs, vocab):
    if (len(counts)!=len(outputs) or any(c not in (0,1) for c in counts)
            or sum(counts)!=len(flat)):
        raise ValueError("MTP1 metadata")
    drafts = iter(flat)
    results = []
    for count, values in zip(counts,outputs):
        real = [i for i in values if 0<=i<vocab]
        if not real or len(real)>1+count or values[:len(real)]!=real:
            raise ValueError("MTP1 padding")
        accepted = draft = None
        if count:
            token = next(drafts)
            if not 0<=token<vocab:
                raise ValueError("invalid draft")
            draft = digest([token])
            accepted = token==real[0]
            if accepted!=(len(real)==2):
                raise ValueError("greedy MTP1")
        results.append([len(real),accepted,digest(real[:1]),digest(real),draft])
    return results


def register():
    if not os.getenv("Q38_OBSERVE"):
        return
    import torch
    from tw_capture import physical, sha
    from vllm_ascend.worker.model_runner_v1 import NPUModelRunner
    old = NPUModelRunner._sample
    if getattr(old,"_tw_observed",False):
        return
    directory = Path(os.environ["Q38_OBSERVE"])
    length = int(os.environ["Q38_OBSERVE_LENGTH"])
    if length not in (32768,65536):
        raise ValueError("unsupported diagnostic prompt")
    known = {}
    stream, rank, serial = None, None, 0

    @wraps(old)
    def sample(self, logits, spec_decode_metadata):
        nonlocal stream, rank, serial
        b = self.input_batch
        reqs = list(b.req_ids)
        if not reqs:
            return old(self,logits,spec_decode_metadata)
        for rid in reqs:
            if rid not in known:
                prompt = getattr(self.requests.get(rid),"prompt_token_ids",None)
                if prompt is None or len(prompt)!=length:
                    # Initial graph warmup has no frozen user request. Any missing
                    # real frame fails the independent engine and SSE audit.
                    return old(self,logits,spec_decode_metadata)
                known[rid] = digest(prompt)
        if stream is None:
            rank = torch.distributed.get_rank()
            logical = torch.npu.current_device()
            stream = (directory/f"sample-{rank}.jsonl").open("x",encoding="utf-8",buffering=1)
            print(json.dumps(dict(rank=rank,logical=logical,physical=physical(logical),
                  source=sha(__file__),length=length,pid=os.getpid())),file=stream)
        meta = spec_decode_metadata
        counts = [int(c) for c in meta.num_draft_tokens] if meta is not None else [0]*len(reqs)
        q = self.query_start_loc.np
        rows = [[known[rid],int(b.num_computed_tokens_cpu[i]),int(q[i+1]-q[i]),counts[i]]
                for i,rid in enumerate(reqs)]
        out = old(self,logits,spec_decode_metadata)
        serial += 1
        results = None
        if rank==0:
            tokens = out.sampled_token_ids.detach().cpu().tolist()
            flat = meta.draft_token_ids.detach().cpu().flatten().tolist() if sum(counts) else []
            try:
                results = describe(counts,flat,tokens,logits.shape[-1])
            except ValueError as exc:
                results = dict(error=str(exc))
        print(json.dumps(dict(step=serial,rank=rank,rows=rows,results=results),
                         separators=(",",":")),file=stream)
        return out

    sample._tw_observed = True
    NPUModelRunner._sample = sample
