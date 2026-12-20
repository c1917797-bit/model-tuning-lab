"""Adapt the original observer to true GDN non-speculative row boundaries.

All decode rows routed to FLA must consume their real number of rows.
Isolate each diagnostic segment in a fresh, stateless FLA call after native
forward, before the sole scatter. No tensor from the shadow reaches serving.
"""


def _index24(layout,prefills,slot,starts):
    lens=[b-a for a,b in zip(starts,starts[1:])]
    selected=[i for i,n in enumerate(lens) if n>2]
    _need23(starts and starts[0]==0 and all(n>=0 and n!=2 for n in lens) and
            [lens[i] for i in selected]==[layout[i][2] for i in prefills] and
            lens.count(1)<=sum(e[2]==1 for e in layout),"GDN non-speculative lengths")
    j=selected[prefills.index(slot)]
    return j,slice(starts[j],starts[j+1])


def _cut24(self,r,starts):
    j,s=_index24(self.layout,self.prefills,r["slot"],starts)
    _need23(s.stop-s.start==r["q"],"segment width")
    return j,s


_native24=_Watch24.fla


def _iso24(self,orig,**kw):
    from vllm_ascend.ops.gdn_attn_builder import _build_non_spec_chunked_prefill_metadata
    ans=_native24(self,orig,**kw)
    starts=_list24(kw["prebuilt_meta"].cu_seqlens_host)
    t=self.t
    for r in self.rows:
        j,s=self.cut(r,starts)
        _need23(r["conv_slot"]==r["ssm_slot"] and r["conv_offset"]==r["fla_offset"]==s.start,
                "GDN cache or packed position")
        r["actual_cu"]=starts
        r["actual_seq"]=j
        obs={}
        def isolate(op,q,k,v,g,beta,*extra,**params):
            _need23(_list24(params["cu_seqlens"])==[0,r["q"]],"isolated sequence")
            for label,x in (("unit_q",q),("unit_k",k)):
                obs[label]=_snapshot24(t,x[0].transpose(0,1),True)
            return op(q,k,v,g,beta,*extra,**params)
        single=dict(kw)
        for label in ("q","k","v","g","beta"):
            single[label]=kw[label][:,s].clone().contiguous()
        single["initial_state"]=kw["initial_state"][j:j+1].clone().contiguous()
        single["prebuilt_meta"]=_build_non_spec_chunked_prefill_metadata(
            None,t.tensor([0,r["q"]],dtype=t.int64,device="cpu"),kw["q"].device,
            build_device_metadata=False)
        single["fused_fwd"]=lambda *a,**b:isolate(kw["fused_fwd"],*a,**b)
        x,last=orig(**single)
        obs["fla_out"]=_snapshot24(t,x[0],True)
        obs["final"]=_snapshot24(t,last[0],False)
        r["isolated"]=obs
    return ans


_Watch24.cut=_cut24
_Watch24.fla=_iso24
