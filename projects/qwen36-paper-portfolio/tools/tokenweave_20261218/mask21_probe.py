"""Appended to the pinned tw_observe module. No second sampler or processor."""
from contextvars import ContextVar
from functools import wraps as _wrap
from hashlib import sha256 as _sha
from pathlib import Path as _Path
import struct as _struct

_BUILTIN="6105816ece77e5b1dbee0d07abc90ce039d650bac2ddb85c93280c48b00f2ebe"
_REJECTION="bb1d39de851540c16c2dd2b16df60c60a1fc4957cedb88bdce9417efc0d55eda"
_scope21=ContextVar("tw_min_tokens_inspector",default=None)
_installed21=None


def _check21(ok,what):
    if not ok:
        raise RuntimeError("mask21 "+what)


def _tok21(v):
    return _sha(_struct.pack("<I",int(v))).hexdigest()


def _hook21(original):
    @_wrap(original)
    def watch(self,logits,num_draft_tokens):
        active=_scope21.get()
        if active is not None:
            active.before(self,logits,num_draft_tokens)
        result=original(self,logits,num_draft_tokens)
        if active is not None:
            active.after(result)
        return result
    return watch


def _install21():
    global _installed21
    from vllm.v1.sample.logits_processor import builtin
    from vllm_ascend.sample import rejection_sampler
    cls=builtin.MinTokensLogitsProcessor
    if _installed21 is None:
        _check21(_sha(_Path(builtin.__file__).read_bytes()).hexdigest()==_BUILTIN and
                 _sha(_Path(rejection_sampler.__file__).read_bytes()).hexdigest()==_REJECTION and
                 rejection_sampler.MinTokensLogitsProcessor is cls and
                 cls.apply_with_spec_decode.__module__==builtin.__name__,"loaded processor drift")
        _installed21=_hook21(cls.apply_with_spec_decode)
        cls.apply_with_spec_decode=_installed21
    _check21(cls.apply_with_spec_decode is _installed21,"processor rebound")


class _Scores21:
    def __init__(self,scores,counts,meta):
        import numpy as np
        self.np=np
        self.raw=scores.numpy()
        self.counts=counts
        self.calls=0
        self.before_rows=self.after_rows=None
        self.targets=[]
        self.bonus=[]
        self.slots=[]
        cur=0
        for slot,n in enumerate(counts):
            _check21(n in (0,1),"not MTP1")
            if n:
                self.slots.append(slot)
                self.targets.append(cur)
            self.bonus.append(cur+n)
            cur+=n+1
        _check21(cur==len(self.raw),"raw row count")
        if meta is not None:
            targets=meta.target_logits_indices.detach().cpu().flatten().tolist()
            bonus=meta.bonus_logits_indices.detach().cpu().flatten().tolist()
            _check21(targets==self.targets and bonus==self.bonus,"target/bonus mapping")
        else:
            _check21(not self.targets,"missing target metadata")

    def snapshot(self,x):
        a=x.detach().cpu().numpy()
        _check21(a.dtype==self.np.float32 and a.shape==(len(self.targets),self.raw.shape[1]),
                 "target shape or dtype")
        # A CPU tensor may already alias a view mutated by index_put_.
        return a.copy() if x.device.type=="cpu" else a

    def before(self,processor,x,counts):
        self.calls+=1
        _check21(self.calls==1 and list(map(int,counts))==self.counts,"processor coverage")
        self.before_rows=self.snapshot(x)
        self.policy=[]
        for slot in self.slots:
            item=processor.min_toks.get(slot)
            if item is None:
                self.policy.append(None)
            else:
                lower,ids,stops,structured=item
                _check21(not structured,"unexpected structured output")
                self.policy.append((int(lower),len(ids),tuple(sorted(map(int,stops)))))

    def after(self,y):
        self.after_rows=self.snapshot(y)

    def finish(self,tokens):
        np=self.np
        _check21(len(tokens)==len(self.counts) and
                 (not self.targets or self.calls==1 and self.after_rows is not None),
                 "unobserved target rows")
        slots={slot:i for i,slot in enumerate(self.slots)}
        picks=[]
        masks=[]
        for slot,(out,n) in enumerate(zip(tokens,self.counts)):
            real=[int(t) for t in out if 0<=t<self.raw.shape[1]]
            _check21(1<=len(real)<=1+n and real==out[:len(real)],"returned IDs")
            slot_picks=[]
            for j,chosen in enumerate(real):
                target=n and not j
                raw_i=self.targets[slots[slot]] if target else self.bonus[slot]
                raw=self.raw[raw_i]
                best=int(raw.argmax())
                slot_picks.append([raw_i,_tok21(chosen),float(raw[chosen]),float(raw[best]),_tok21(best)])
                if not target:
                    continue
                i=slots[slot]
                old,new=self.before_rows[i],self.after_rows[i]
                same=np.array_equal(old.view(np.uint32),raw.view(np.uint32))
                changed=np.flatnonzero(old.view(np.uint32)!=new.view(np.uint32))
                only_mask=bool(np.all(np.isfinite(old[changed])) and np.all(np.isneginf(new[changed])))
                policy=self.policy[i]
                lower,prior,stops=policy if policy else (None,None,())
                pre,post=int(old.argmax()),int(new.argmax())
                masks.append(dict(slot=slot,index=raw_i,raw_equal=bool(same),only_mask=only_mask,
                     minimum=lower,prior=prior,stops=[_tok21(v) for v in stops],
                     changes=[_tok21(v) for v in changed],
                     before=[_tok21(pre),float(old[pre]),float(old[chosen])],
                     after=[_tok21(post),float(new[post]),float(new[chosen])]))
            picks.append(slot_picks)
        return dict(calls=self.calls,targets=self.targets,bonus=self.bonus,
                    picks=picks,masks=masks)
