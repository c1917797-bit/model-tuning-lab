"""Diagnostic-only vLLM entry point. Never part of the serving distribution."""
from functools import wraps
import hashlib
import json


def register():
    from hypic_ascend.core.worker import WorkerHYPIC
    if getattr(WorkerHYPIC, "_observed", False):
        return
    original = WorkerHYPIC.wrap_forward

    @wraps(original)
    def trace(self, forward, count, ids, positions, intermediate, embedded, **kwargs):
        def run():
            return original(self, forward, count, ids, positions, intermediate, embedded, **kwargs)

        if self.schedule is None or len(self.schedule.num_scheduled_tokens) != 1 or positions is None:
            return run()
        rid, = self.schedule.num_scheduled_tokens
        if rid not in {"cmpl-warm-0", "cmpl-long-off-0", "cmpl-long-hot-0"}:
            return run()
        first = int(positions.reshape(-1,count)[0,0].item())
        target = 32768 + 20
        if first and not first <= target < first+count:
            return run()
        fields = {}
        handlers = []
        torch = self.torch

        def emit(packet):
            with (self.output / f"observer-{self.rank}.jsonl").open("a") as out:
                out.write(json.dumps(dict(packet, req=rid, rank=self.rank, first=first, count=count))+"\n")

        def sample(key, x):
            if isinstance(x,tuple):
                x = x[0]
            m = x.shape[0]
            if first:
                select = {"step21":target-first}
            elif rid == "cmpl-warm-0":
                select = {"seam":7, "body":8, "body_end":511}
            elif m == 8064:
                select = {"first":0, "seam":3271, "body":3272, "body_end":3775,
                          "right":3776, "end":8063}
            elif m == 7560:
                select = {"first":0, "seam":3271, "right":3272, "end":7559}
            else:
                raise RuntimeError(f"unreviewed trace layout {key}, {m}")
            picks = torch.tensor(list(select.values()), device=x.device, dtype=torch.long)
            selected = x.detach().index_select(0,picks).contiguous().cpu()
            fields[key] = {label: hashlib.sha256(row.view(torch.uint8).numpy().tobytes()).hexdigest()
                           for label,row in zip(select, selected)}

        def record(key):
            def hook(module, inputs, output):
                sample(key, output)
            return hook

        def attention(module, inputs, kw):
            for i,key in enumerate(("query","key","value")):
                x = inputs[i] if len(inputs)>i else kw[key]
                sample("3.fa."+key,x)

        for i in (0,1,2,3,4,7,15,31,47,63):
            layer = self.layers[i]
            if i in self.gdn_layers:
                att = layer.linear_attn
                proj = att.in_proj_qkv if hasattr(att,"in_proj_qkv") else att.in_proj_qkvz
                handlers.append(proj.register_forward_hook(record(str(i)+".proj")))
                handlers.append(att.in_proj_ba.register_forward_hook(record(str(i)+".ba")))
            else:
                att = layer.self_attn
                if i == 3:
                    handlers.append(att.attn.register_forward_pre_hook(attention, with_kwargs=True))
            handlers.append(att.register_forward_hook(record(str(i)+".attn")))
            handlers.append(layer.mlp.register_forward_hook(record(str(i)+".mlp")))
        try:
            result = run()
            sample("final", result)
            emit({"hashes":fields})
        finally:
            for handle in handlers:
                handle.remove()
        if first and self.rank == 0:
            model = self.runner.model
            previous = model.compute_logits
            saved = vars(model).get("compute_logits")
            def logits(*args, **kw):
                if saved is not None:
                    model.compute_logits = saved
                else:
                    delattr(model, "compute_logits")
                out = previous(*args, **kw)
                if out is not None:
                    cpu = out.detach().float().cpu()
                    emit({"target":target, "logits":[{"top":int(row.argmax()),
                           "native_id_score":float(row[11451]), "candidate_id_score":float(row[10661])}
                          for row in cpu]})
                return out
            model.compute_logits = logits
        return result

    WorkerHYPIC.wrap_forward = trace
    WorkerHYPIC._observed = True
