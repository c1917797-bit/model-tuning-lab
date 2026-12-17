"""Experimental general plugin. Restricted to the verified eager TP4 MTP1 setup."""
import copy
import json
import os
from pathlib import Path
import time


def need(ok, message):
    if not ok:
        raise RuntimeError("replay probe: " + message)


def register():
    if os.environ.get("GDN_PROBE") != "verify":
        return
    import torch
    import trace_bs
    trace_bs.register()
    from vllm.forward_context import get_forward_context
    from vllm_ascend.worker.model_runner_v1 import NPUModelRunner
    run = NPUModelRunner.execute_model
    if getattr(run, "_replay_probe", False):
        return
    dest = Path(os.environ["TRACE_DIR"])
    dest.mkdir(exist_ok=True)
    state = dict(active=False, step=0, layers=0, checked=0)
    graphs = {}

    def record(event, **data):
        rank = torch.distributed.get_rank()
        with (dest / f"graph-{rank}.jsonl").open("a") as out:
            print(json.dumps(dict(event=event, rank=rank, pid=os.getpid(), step=state["step"],
                                  layers=state["layers"], checked=state["checked"], **data)), file=out)

    def inputs(meta):
        d = meta.spec_decode_metadata
        c = d.spec_causal_conv1d
        return (meta.spec_state_indices_tensor, c.query_start_loc, c.num_accepted_tokens, d.actual_seq_lengths)

    def bind(meta):
        from dataclasses import replace
        m = copy.copy(meta)
        ids, loc, accept, lengths = tuple(None if t is None else t.clone() for t in inputs(meta))
        d = meta.spec_decode_metadata
        conv = replace(d.spec_causal_conv1d, cache_indices=ids, query_start_loc=loc, num_accepted_tokens=accept)
        m.spec_decode_metadata = replace(d, spec_causal_conv1d=conv, actual_seq_lengths=lengths)
        m.spec_state_indices_tensor = ids
        m.num_accepted_tokens = accept
        m.spec_query_start_loc = loc
        return m

    def install():
        from vllm.model_executor.models.qwen3_5 import Qwen3_5DecoderLayer as Layer
        base = Layer.forward
        need(torch.distributed.get_world_size() == 4, "TP4 required")
        pool = torch.npu.graph_pool_handle()
        stream = torch.npu.Stream()

        def apply(self, hidden_states, residual, positions=None, **kw):
            def normal(x, r):
                return base(self, hidden_states=x, residual=r, positions=positions, **kw)
            if not state["active"] or self.layer_type != "linear_attention":
                return normal(hidden_states, residual)
            prefix = self.linear_attn.prefix
            table = get_forward_context().attn_metadata
            meta = table[prefix]
            need(not self.use_attn_reduce_scatter_for_moe and not kw and hidden_states.shape[0] == 64
                 and meta.num_actual_tokens == 64 and meta.num_prefills == meta.num_decodes == 0
                 and meta.num_spec_decodes == 32 and meta.spec_sequence_masks is not None, "geometry")
            cache = self.linear_attn.kv_cache
            need(len(cache) == 2 and cache[1].dtype == torch.float32, "cache contract")
            addresses = tuple(t.data_ptr() for t in cache)
            first = prefix not in graphs
            verify = True
            idx = meta.spec_state_indices_tensor
            need(tuple(idx.shape) == (32, 2), "K1 slot geometry")
            if verify:
                slots = idx.reshape(-1).long()
                def snapshot():
                    return [t.index_select(0, slots) for t in cache]
                before = snapshot()
                ref = normal(hidden_states.clone(), None if residual is None else residual.clone())
                after = snapshot()
                for target, old in zip(cache, before):
                    target.index_copy_(0, slots, old)

            if first:
                record("capture", prefix=prefix, cache=[list(t.shape) for t in cache])
                fixed = bind(meta)
                x = hidden_states.clone()
                res = None if residual is None else residual.clone()
                graph = torch.npu.NPUGraph()
                table[prefix] = fixed
                try:
                    with torch.npu.graph(graph, pool=pool, stream=stream):
                        result = normal(x, res)
                finally:
                    table[prefix] = meta
                graphs[prefix] = graph, fixed, x, res, result, addresses
                # A capture must not substitute for the step's single replay.
                for target, old in zip(cache, before):
                    target.index_copy_(0, slots, old)
            else:
                graph, fixed, x, res, result, ptrs = graphs[prefix]
                need(addresses == ptrs and (res is None) == (residual is None), "cache/residual changed")
                for dst, src in zip(inputs(fixed), inputs(meta)):
                    if dst is None and src is None:
                        continue
                    need(dst.shape == src.shape and dst.dtype == src.dtype, "metadata changed")
                    dst.copy_(src)
            x.copy_(hidden_states)
            if res is not None:
                res.copy_(residual)
            graph.replay()
            if verify:
                # Compare the returned hidden and residual plus all selected conv and SSM slots.
                ok = [torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
                      for a, b in zip([*ref, *after], [*result, *snapshot()], strict=True)]
                if not all(ok):
                    record("mismatch", prefix=prefix, exact=ok)
                    raise RuntimeError(f"replay differs {prefix} {ok}")
                state["checked"] += 1
            state["layers"] += 1
            return result
        Layer.forward = apply
        record("installed", module=base.__module__)

    def execute(self, scheduler_output, *args, **kwargs):
        nums = scheduler_output.num_scheduled_tokens
        spec = scheduler_output.scheduled_spec_decode_tokens
        if not (len(nums) == len(spec) == 32 and set(nums) == set(spec)
                and all(v == 2 for v in nums.values()) and all(len(v) == 1 for v in spec.values())):
            return run(self, scheduler_output, *args, **kwargs)
        state.update(step=state["step"] + 1, layers=0, checked=0)
        if state["step"] == 5:
            install()
        state["active"] = state["step"] >= 5
        start = time.monotonic_ns()
        try:
            value = run(self, scheduler_output, *args, **kwargs)
            if state["active"]:
                need(state["layers"] == len(graphs) == 48, "incomplete replay coverage")
            record("step", host_ms=(time.monotonic_ns()-start)/1e6)
            return value
        finally:
            state["active"] = False
    execute._replay_probe = True
    NPUModelRunner.execute_model = execute
