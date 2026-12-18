"""Diagnostic only. Hash exact state and observe the native sampler. Never modify logits."""
import hashlib
import json
import os
from pathlib import Path


def digest(b):
    return hashlib.sha256(b).hexdigest()


def register():
    if not os.getenv("HP_DIAG"):
        return
    from vllm_ascend.worker.model_runner_v1 import NPUModelRunner
    old=NPUModelRunner._sample
    if getattr(old,"_hp_diag",False):
        return
    base=Path(os.environ["HP_DIAG"])
    seq=0
    table={}
    target=json.loads((base/"target.json").read_bytes())

    def log(rank, event, **x):
        with (base/f"events-{rank}.jsonl").open("a") as out:
            out.write(json.dumps(dict(event=event,rank=rank,pid=os.getpid(),**x),separators=(",",":"))+"\n")

    def index(runner,rid):
        if rid not in table:
            req=runner.requests.get(rid)
            ids=getattr(req,"prompt_token_ids",None)
            if ids is None:
                return None
            table[rid]=target.get(digest(json.dumps(list(ids),separators=(",",":")).encode()))
        return table[rid]

    def traced(self, logits, spec_decode_metadata):
        nonlocal seq
        import torch
        rank=torch.distributed.get_rank()
        b=self.input_batch
        rows=[]
        for i,rid in enumerate(list(b.req_ids)):
            q=index(self,rid)
            if q is None:
                continue
            start=int(b.num_computed_tokens_cpu[i])
            n=int(self.query_start_loc.np[i+1]-self.query_start_loc.np[i])
            pos=start+n-32768+1
            r=dict(q=q,id=digest(rid.encode()),slot=i,start=start,n=n,pos=pos)
            if rank==0 and 1<=pos<=5:
                v=logits[i].detach().float().cpu().contiguous()
                values,tokens=v.topk(3)
                r.update(sha=digest(v.numpy().tobytes()),top=tokens.tolist(),scores=values.tolist())
            rows.append(r)
        answer=old(self,logits,spec_decode_metadata)
        if rows:
            seq+=1
            if rank==0 and any("sha" in x for x in rows):
                ids=answer.sampled_token_ids.detach().cpu().tolist()
                for r in rows:
                    if "sha" in r:
                        r["picked"]=ids[r["slot"]]
            log(rank,"sample",seq=seq,rows=rows)
        return answer
    traced._hp_diag=True
    NPUModelRunner._sample=traced

    def raw(t):
        import torch
        return digest(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())

    forward=NPUModelRunner._model_forward
    def after(self,*args,**kwargs):
        result=forward(self,*args,**kwargs)
        import torch
        b=self.input_batch
        for row,rid in enumerate(list(b.req_ids)):
            if index(self,rid)!=30:
                continue
            start=int(b.num_computed_tokens_cpu[row])
            if start>=32768:
                continue
            n=int(self.query_start_loc.np[row+1]-self.query_start_loc.np[row])
            if start+n not in (16384,32768):
                continue
            rank=torch.distributed.get_rank()
            try:
                from vllm.forward_context import get_forward_context
                meta=get_forward_context().attn_metadata
                model=getattr(self.model,"language_model",self.model)
                hashes={}
                for j,layer in enumerate(model.model.layers):
                    if layer.layer_type=="full_attention":
                        a=layer.self_attn.attn
                        pages=meta[a.layer_name].block_tables[row,:(start+n)//128].long().contiguous()
                        for k,t in zip(("K","V"),a.kv_cache,strict=True):
                            hashes[str(j)+k]=raw(t.index_select(0,pages))
                    else:
                        a=layer.linear_attn
                        g=meta[a.prefix]
                        ix=row-g.num_decodes
                        slots=g.prefill_state_indices.reshape(-1)
                        if not (0<=ix<g.num_prefills and len(slots)==g.num_prefills):
                            raise RuntimeError("prefill geometry")
                        loc=int(slots[ix].item())
                        for k,t in enumerate(a.kv_cache):
                            hashes[str(j)+"G"+str(k)]=raw(t[loc])
                log(rank,"prefill",id=digest(rid.encode()),start=start,n=n,hashes=hashes)
            except Exception as exc:
                log(rank,"diagnostic_error",id=digest(rid.encode()),error=str(exc)[:240])
        return result
    NPUModelRunner._model_forward=after
    if os.getenv("HP_READBACK")=="1":
        from hypic_prefix.boundary import Boundary
        restore=Boundary.restore
        def checked(self,key,ids,dest):
            restore(self,key,ids,dest)
            snap=self.entries[key.slot].tensors
            originals={(layer,i):raw(t) for layer in self.fa+self.gdn for i,t in enumerate(snap[layer])}
            for ix,rid in enumerate(ids):
                checked=0
                for layer in self.fa+self.gdn:
                    dst=dest[layer][ix]
                    for i,t in enumerate(layer.kv_cache):
                        actual=t.index_select(0,dst) if layer in self.fa else t[dst]
                        if raw(actual)!=originals[layer,i]:
                            raise RuntimeError("bit mismatch in restored state")
                        checked+=1
                log(self.rank,"bytes",id=digest(rid.encode()),n=key.tokens,checked=checked)
        Boundary.restore=checked
