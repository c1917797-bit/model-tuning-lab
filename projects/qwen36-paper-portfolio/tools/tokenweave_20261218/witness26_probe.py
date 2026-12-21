"""Append after mask21_probe.py. Only rank zero sees one selected row per step."""


def _top26(x,chosen):
    import numpy as np
    _check21(x.ndim==1 and x.dtype==np.float32 and len(x)>1 and
             not np.isnan(x).any() and not np.isposinf(x).any(),"logits")
    i=int(x.argmax())
    other=x.copy()
    other[i]=-np.inf
    j=int(other.argmax())
    _check21(np.isfinite(x[j]) and np.isfinite(x[chosen]),"unrankable score")
    return dict(sha256=_sha(x.tobytes()).hexdigest(),
                first=[_tok21(i),float(x[i])],second=[_tok21(j),float(x[j])],
                ties=int((x==x[i]).sum()),gap=float(x[i])-float(x[j]),
                choice=[_tok21(chosen),float(x[chosen])])


class _Witness26:
    def __init__(self,slot,scores,counts,meta):
        _check21(scores.dim()==2 and all(n in (0,1) for n in counts),"not MTP1")
        self.slot=slot
        self.counts=counts
        self.calls=0
        self.width=scores.shape[1]
        self.mask=None
        self.index=sum(counts[:slot])+slot
        self.target=sum(counts[:slot]) if counts[slot] else None
        self.raw=scores[self.index].detach().cpu().float().numpy().copy()
        targets,bonus=[],[]
        for n in counts:
            start=len(targets)+len(bonus)
            if n:
                targets.append(start)
            bonus.append(start+n)
        _check21(len(targets)+len(bonus)==len(scores),"raw rows")
        if meta is not None:
            _check21(meta.target_logits_indices.detach().cpu().flatten().tolist()==targets and
                     meta.bonus_logits_indices.detach().cpu().flatten().tolist()==bonus,"target/bonus indices")
        else:
            _check21(not targets,"spec metadata")
        self.targets,self.bonus=targets,bonus

    def snapshot(self,x):
        import numpy as np
        _check21(tuple(x.shape)==(len(self.targets),self.width),"processed shape")
        y=x[self.target].detach().cpu().numpy()
        _check21(y.dtype==np.float32,"processed dtype")
        return y.copy()

    def before(self,processor,x,counts):
        self.calls+=1
        _check21(self.calls==1 and list(map(int,counts))==self.counts,"processor coverage")
        self.pre=self.snapshot(x)
        item=processor.min_toks.get(self.slot)
        _check21(item is not None and not item[3],"unobserved policy")
        self.lower,self.prior,self.stops=int(item[0]),len(item[1]),sorted(map(int,item[2]))

    def after(self,y):
        self.post=self.snapshot(y)

    def finish(self,tokens):
        import numpy as np
        chosen=int(tokens[self.slot][0])
        _check21(0<=chosen<self.width,"choice")
        if self.target is not None:
            _check21(self.calls==1 and hasattr(self,"post"),"missing mask")
            a,b=self.pre,self.post
            delta=np.flatnonzero(a.view(np.uint32)!=b.view(np.uint32))
            _check21(a.tobytes()==self.raw.tobytes() and np.isfinite(a[delta]).all() and
                     np.isneginf(b[delta]).all(),"unexpected processing")
            self.mask=dict(before=_top26(a,chosen),after=_top26(b,chosen),
                           minimum=self.lower,prior=self.prior,
                           stops=[_tok21(i) for i in self.stops],
                           changes=[_tok21(i) for i in delta])
        return dict(slot=self.slot,index=self.index,target=self.target,targets=self.targets,
                    bonus=self.bonus,calls=self.calls,raw=_top26(self.raw,chosen),mask=self.mask)
