"""Appended after witness26. Hash selected gathered rows before the sampler mutates logits."""
_state26=ContextVar("tw_hidden26",default=None)
_register_witness26=register


def register():
    _register_witness26()
    if not os.getenv("Q38_OBSERVE"):
        return
    import torch
    from tw_capture import sha
    from vllm_ascend.worker import model_runner_v1 as module
    cls=module.NPUModelRunner
    launch=cls.sample_tokens
    if getattr(launch,"_trace26",False):
        return
    _check21(sha(module.__file__)==_RUNNER26 and os.environ["Q38_OBSERVE_LENGTH"]=="32768"
             and getattr(cls._sample,"_tw_observed",False),"trace26 runner")

    @wraps(launch)
    def enter(self,*args,**kwargs):
        state=self.execute_model_state
        if state is None or torch.distributed.get_rank()!=0:
            return launch(self,*args,**kwargs)
        tag=_state26.set(state.sample_hidden_states)
        try:
            return launch(self,*args,**kwargs)
        finally:
            _state26.reset(tag)

    enter._trace26=True
    cls.sample_tokens=enter


def _snapshot26(runner,rows,logits,meta):
    import torch
    import numpy as np
    for slot,(key,start,q,count) in enumerate(rows):
        if key==_PROMPT26 and start+q>=32768:
            break
    else:
        return None
    b=runner.input_batch
    prefill=start<32768
    _check21((prefill and start+q==32768 and count==0) or
             (not prefill and q==1+count),"emission geometry")
    previous=0 if prefill else start+1-32768
    _check21(0<=previous<512 and int(b.num_prompt_tokens[slot])==32768,"output cursor")
    # Hash actual active host input rows. The auditor independently checks
    # these against the frozen prompt, all committed SSE IDs and the draft.
    ids=b.token_ids_cpu[slot]
    def typed(a):
        return np.asarray(a,dtype="<u4").tobytes()
    prefix=typed(ids[32768:32768+previous])
    record=dict(slot=slot,previous=previous,input_start=start,q=q,
                prompt=sha256(typed(ids[:32768])).hexdigest(),
                prefix=sha256(prefix).hexdigest(),
                input_last=sha256(typed(ids[start+q-count-1:start+q-count])).hexdigest(),
                draft=sha256(typed(ids[start+q-1:start+q])).hexdigest() if count else None,
                end=int(b.num_tokens_no_spec[slot]),scores=[])
    total=0
    targets,bonus=[],[]
    for _,_,_,n in rows:
        _check21(n in (0,1),"MTP1 counts")
        if n:
            targets.append(total)
        total+=n
        bonus.append(total)
        total+=1
    if meta is not None:
        _check21(meta.target_logits_indices.detach().cpu().flatten().tolist()==targets and
                 meta.bonus_logits_indices.detach().cpu().flatten().tolist()==bonus,"score map")
    else:
        _check21(not targets,"spec metadata")
    hidden=_state26.get()
    _check21(hidden is not None and hidden.shape==(total,5120) and hidden.dtype==torch.bfloat16
             and logits.ndim==2 and logits.shape[0]==total and logits.shape[1]>=2 and
             logits.dtype in (torch.float32,torch.bfloat16),"score ABI")
    first=bonus[slot]-count
    h=hidden[first:bonus[slot]+1].detach().cpu().contiguous()
    y=logits[first:bonus[slot]+1].detach().cpu().contiguous()
    for j in range(1+count):
        z=y[j].float().numpy()
        _check21(np.isfinite(h[j].float().numpy()).all() and not np.isnan(z).any()
                 and not np.isposinf(z).any() and np.isfinite(z).sum()>=2,"invalid scores")
        record["scores"].append(dict(flat=first+j,hidden=_digest22(h[j],torch),
             logits=_digest22(y[j],torch),fp32=sha256(z.tobytes()).hexdigest()))
    return record


def _commit26(point,results):
    if point is not None:
        _check21(isinstance(results,list),"sampler result")
        count=results[point["slot"]][0]
        _check21(1<=count<=len(point["scores"]),"sampler count")
        del point["scores"][min(count,512-point["previous"]):]
    return point
