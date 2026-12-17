"""Validation-only, opt-in observation at the native MTP1 sampler boundary."""
import hashlib
import json
import os
from pathlib import Path


def register():
    if not os.environ.get("TRACE_DIR"):
        return
    from vllm_ascend.worker.model_runner_v1 import NPUModelRunner
    old = NPUModelRunner._sample
    if getattr(old, "_trace_bs", False):
        return
    table = json.loads(Path(__file__).with_name("maps.json").read_bytes())
    directory = Path(os.environ["TRACE_DIR"])
    directory.mkdir(exist_ok=True)
    identity = {}
    serial = 0

    def trace(self, logits, spec_decode_metadata):
        nonlocal serial
        import torch
        rank = torch.distributed.get_rank()
        b = self.input_batch
        reqs = list(b.req_ids)
        n = len(reqs)
        meta = spec_decode_metadata
        drafts = [int(x) for x in meta.num_draft_tokens] if meta is not None else [0]*n
        rows = []
        cursor = 0
        for i,rid in enumerate(reqs):
            if rid not in identity:
                req = self.requests.get(rid)
                ids = getattr(req, "prompt_token_ids", None)
                if ids is None:
                    return old(self,logits,spec_decode_metadata)
                digest = hashlib.sha256(json.dumps(list(ids),separators=(",",":")).encode()).hexdigest()
                identity[rid] = (table["lookup"].get(digest),hashlib.sha256(rid.encode()).hexdigest())
            key, req_hash = identity[rid]
            count = 1+drafts[i]
            if key:
                computed = int(b.num_computed_tokens_cpu[i])
                done = int(b.num_tokens_no_spec[i])-32768
                r=dict(key=key,rid=req_hash,slot=i,start=computed,done=done,
                       offset=cursor,drafts=drafts[i],length=int(self.query_start_loc.np[i+1]-self.query_start_loc.np[i]))
                if rank == 0 and key in table["targets"]:
                    position,left,right=table["targets"][key]
                    if abs(done+1-position)<=4:
                        mat=logits[cursor:cursor+count].detach().float().cpu()
                        top,idx=mat.topk(2,dim=-1)
                        r.update(scores=mat[:,[left,right]].tolist(),top=top.tolist(),ids=idx.tolist(),
                                 raw_sha=[hashlib.sha256(t.numpy().tobytes()).hexdigest() for t in mat])
                rows.append(r)
            cursor+=count
        if not rows:
            return old(self,logits,spec_decode_metadata)
        out=old(self,logits,spec_decode_metadata)
        serial+=1
        if rank == 0:
            tokens=out.sampled_token_ids.detach().cpu().tolist()
            draft_ids=meta.draft_token_ids.detach().cpu().tolist() if meta is not None else []
            for r in rows:
                i=r["slot"]
                p=sum(drafts[:i])
                r["draft"]=draft_ids[p:p+drafts[i]]
                r["sampled"]=tokens[i]
        with (directory/f"rank-{rank}.jsonl").open("a") as f:
            f.write(json.dumps(dict(step=serial,pid=os.getpid(),batch=n,rows=rows),separators=(",",":"))+"\n")
        return out
    trace._trace_bs=True
    NPUModelRunner._sample=trace
