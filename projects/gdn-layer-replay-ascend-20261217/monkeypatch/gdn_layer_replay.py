"""Native GDN layer replay. Opt in only on the verified eager TP4 MTP1 stack."""
import copy
import json
import os
from pathlib import Path
import hashlib


def need(ok, message):
    if not ok:
        raise RuntimeError("GDN replay: " + message)


def register():
    if os.environ.get("GDN_REPLAY") != "1":
        return
    import torch
    from vllm.forward_context import get_forward_context
    from vllm_ascend.worker.model_runner_v1 import NPUModelRunner
    run = NPUModelRunner.execute_model
    if getattr(run, "_gdn_layer_replay", False):
        return
    path = os.environ.get("GDN_REPLAY_RECEIPTS")
    dest = Path(path) if path else None
    if dest:
        dest.mkdir(exist_ok=True)
    identity = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    state = dict(active=False, step=0, layers=0)
    graphs = {}

    def record():
        if dest is not None:
            rank = torch.distributed.get_rank()
            with (dest / f"graph-{rank}.jsonl").open("a") as out:
                print(json.dumps(dict(rank=rank, pid=os.getpid(), step=state["step"],
                                      layers=state["layers"], graphs=len(graphs), checked=0,
                                      plugin_sha256=identity)), file=out)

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
            idx = meta.spec_state_indices_tensor
            need(tuple(idx.shape) == (32, 2), "K1 slot geometry")
            if first:
                # The capture must never advance live recurrent state twice.
                slots = idx.reshape(-1).long()
                before = [t.index_select(0, slots) for t in cache]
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
                torch.npu.current_stream().wait_stream(stream)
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
            state["layers"] += 1
            return result
        Layer.forward = apply

    def execute(self, scheduler_output, *args, **kwargs):
        nums = scheduler_output.num_scheduled_tokens
        spec = scheduler_output.scheduled_spec_decode_tokens
        if not (len(nums) == len(spec) == 32 and set(nums) == set(spec)
                and all(v == 2 for v in nums.values()) and all(len(v) == 1 for v in spec.values())):
            return run(self, scheduler_output, *args, **kwargs)
        state.update(step=state["step"] + 1, layers=0)
        if state["step"] == 5:
            install()
        state["active"] = state["step"] >= 5
        try:
            value = run(self, scheduler_output, *args, **kwargs)
            if state["active"]:
                need(state["layers"] == len(graphs) == 48, "incomplete replay coverage")
            record()
            return value
        finally:
            state["active"] = False
    execute._gdn_layer_replay = True
    NPUModelRunner.execute_model = execute
