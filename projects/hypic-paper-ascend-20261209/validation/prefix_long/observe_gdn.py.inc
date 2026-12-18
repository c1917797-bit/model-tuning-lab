    # Read-only: inspect live projected rows and raw attention output in the custom op.
    from vllm_ascend.ops.gdn import AscendGatedDeltaNetAttention as GDN
    import re
    runner=None
    core=GDN._forward_core
    def see(self,mixed_qkv,b,a,core_attn_out):
        result=core(self,mixed_qkv,b,a,core_attn_out)
        if runner is None:
            return result
        match=re.search(r"(?:^|\.)layers\.(0|1|2|4)\.",self.prefix)
        if not match:
            return result
        import torch
        rank=torch.distributed.get_rank()
        layer=int(match.group(1))
        batch=runner.input_batch
        for slot,rid in enumerate(list(batch.req_ids)):
            q=index(runner,rid)
            if q!=30:
                continue
            start=int(batch.num_computed_tokens_cpu[slot])
            if start>=32768:
                continue
            left=int(runner.query_start_loc.np[slot])
            n=int(runner.query_start_loc.np[slot+1])-left
            if left<0 or n<=0 or left+n>mixed_qkv.shape[0]:
                raise RuntimeError("unverified GDN bounds")
            def sig(x):
                # Compare 64-row windows at fixed *absolute* positions.
                anchors=(0,4096,8128,8192,12288,16320,16384,20480,24512,24576,28672,32704)
                return {str(k):raw(x[left+k-start:left+k-start+64]) for k in anchors
                        if start<=k and k+64<=start+n}
            log(rank,"core",id=digest(rid.encode()),layer=layer,start=start,n=n,offset=left,
                width=mixed_qkv.shape[0],parts={name:sig(t) for name,t in
                (("qkv",mixed_qkv),("b",b),("a",a),("core",core_attn_out))},
                fused_available=GDN._fused_chunk_available)
        return result
    GDN._forward_core=see
