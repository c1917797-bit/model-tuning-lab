"""Shadow A2 paged FIA v2 on real mixed calls. The model always consumes native v1."""
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path


BACKEND = "bea4e410f797557e29cedbb495024147606e74b0e056d725194760ca69296eba"
ADAPTOR = "f4392f346816c85f138d7e033a924c6b628ae684cd4fcd7a6d8818518351b5c9"


def digest(file):
    return sha256(Path(file).read_bytes()).hexdigest()


def check(ok, why):
    if not ok:
        raise RuntimeError("FIA v2 probe: " + why)


def prepare(args, torch):
    """Translate only the 0.30 A2 no-sink, no-quantization, no-split dispatch."""
    m = args["attn_metadata"]
    q, k, v = (args[key] for key in ("query", "key", "value"))
    page = args["block_size"]
    table = args["block_table"]
    qlens, kvlens = args["actual_seq_lengths"], args["actual_seq_lengths_kv"]
    check((args["num_heads"], args["num_key_value_heads"], args["head_size"], args["scale"],
           args["input_layout"], args["sparse_mode"]) == (6, 1, 256, 0.0625, "TND", 3)
          and not args["is_prefill_no_cache"] and m.causal and args["atten_mask"] is not None,
          "dispatch")
    check(set(args) == set("query key value atten_mask block_table input_layout block_size "
                           "actual_seq_lengths actual_seq_lengths_kv num_key_value_heads num_heads "
                           "head_size scale key_cache value_cache current_key current_value "
                           "attn_metadata is_prefill_no_cache sparse_mode".split()), "unknown option")
    check(len(qlens) == len(kvlens) == m.num_prefills + m.num_decodes
          and qlens[-1] == m.num_actual_tokens and tuple(q.shape) == (qlens[-1], 6, 256)
          and q.dtype == k.dtype == v.dtype == torch.bfloat16 and q.device == k.device == v.device,
          "BF16 query geometry")
    check(page in (128, 896) and k.shape == v.shape and k.shape[1:] in ((page, 256), (1, page, 256))
          and table is not None and table.ndim == 2 and table.shape[0] >= len(kvlens)
          and max(kvlens) <= page * table.shape[1], "paged KV geometry")
    return dict(query=q, key=k, value=v, atten_mask=args["atten_mask"], block_table=table,
                actual_seq_qlen=qlens, actual_seq_kvlen=kvlens, block_size=page,
                num_query_heads=6, num_key_value_heads=1, softmax_scale=args["scale"],
                input_layout="TND", sparse_mode=3, inner_precise=0,
                pre_tokens=2147483647, next_tokens=2147483647,
                learnable_sink=None, return_softmax_lse=False)


def schedule(step, index, mode):
    # Rotate through all 16 calls. Time both orders on the very same tensors.
    if index == (step - 1) % 16:
        return "ABBA" if step % 2 else "BAAB"
    return "AB" if mode == "full" else "A"


def paired(order, calls, torch, query):
    """Nothing except the score dispatches and markers belongs inside event windows."""
    timed = len(order) == 4
    markers = [torch.npu.Event(enable_timing=True) for _ in range(5)] if timed else []
    results = []
    if timed:
        markers[0].record()
    for i, side in enumerate(order):
        results.append(calls[side]())
        if timed:
            markers[i + 1].record()
    elapsed = []
    if timed:
        markers[-1].synchronize()
        elapsed = [a.elapsed_time(b) for a, b in zip(markers, markers[1:])]
    native = results[order.index("A")]
    seen = set()
    for i, (out, _) in enumerate(results):
        ptr = out.untyped_storage().data_ptr()
        check(ptr not in seen and out.shape == query.shape and out.dtype == query.dtype
              and out.device == query.device, "score alias or shape")
        seen.add(ptr)
        if i != order.index("A"):
            ref = native[0].view(torch.int16)
            other = out.view(torch.int16)
            if not torch.equal(ref, other):
                first = int((ref != other).flatten().int().argmax().item())
                raise RuntimeError(f"FIA v2 probe: BF16 mismatch side={order[i]} call={i} word={first}")
    return native, elapsed


class Probe:
    def __init__(self, mode, native, candidate, torch, emit):
        self.mode, self.native, self.candidate = mode, native, candidate
        self.torch, self.emit = torch, emit
        self.count = 0

    def invoke(self, args):
        step, index = divmod(self.count, 16)
        step += 1
        self.count += 1
        order = schedule(step, index, self.mode)
        info = dict(step=step, index=index, order=order)
        try:
            kw = prepare(args, self.torch)
            m = args["attn_metadata"]
            info.update(prefills=int(m.num_prefills), decodes=int(m.num_decodes),
                        rows=int(m.num_actual_tokens), page=int(kw["block_size"]),
                        q=list(map(int, kw["actual_seq_qlen"])), kv=list(map(int, kw["actual_seq_kvlen"])))
            if order == "A":
                result, ms = self.native(**args), []
            else:
                calls = {"A": lambda: self.native(**args), "B": lambda: self.candidate(**kw)}
                result, ms = paired(order, calls, self.torch, kw["query"])
            self.emit(dict(event="score", exact=True if "B" in order else None, ms=ms, **info))
            return result
        except Exception as exc:
            self.emit(dict(event="failure", error=type(exc).__name__,
                           detail=str(exc)[:180] if str(exc).startswith("FIA v2 probe:") else "", **info))
            raise


def register():
    path = os.environ.get("Q38_FIA_V2_TRACE")
    if not path:
        return
    root = Path(path)
    mode = os.environ.get("Q38_FIA_V2_MODE")
    check(mode in ("sample", "full") and root.is_absolute() and root.is_dir()
          and not os.getenv("Q38_ATTN_TRACE") and not os.getenv("Q38_TIMING"), "configuration")
    check(all(version(p).split("+")[0] == "0.30.0" for p in ("vllm", "vllm-ascend"))
          and version("torch-npu") == "2.10.0.post7", "version")
    import torch
    import torch_npu
    from vllm.distributed import get_tp_group
    from vllm_ascend.attention import attention_v1 as backend
    from vllm_ascend.device import device_op
    base = backend.DeviceOperator
    if getattr(base, "_q38_fia_v2", False):
        return
    check(digest(backend.__file__) == BACKEND and digest(device_op.__file__) == ADAPTOR
          and base is device_op.BaseDeviceAdaptor and not backend.envs_vllm.VLLM_BATCH_INVARIANT
          and not backend.get_current_hardware_profile().supports(
              backend.HardwareCapability.CHUNKED_PREFILL_PHASE_SPLIT), "backend dispatch")
    original = base.npu_fused_infer_attention_score
    candidate = torch_npu.npu_fused_infer_attention_score_v2
    probe = None

    class MixedScores(base):
        _q38_fia_v2 = True

        @staticmethod
        def npu_fused_infer_attention_score(**kwargs):
            nonlocal probe
            meta = kwargs["attn_metadata"]
            if (backend._EXTRA_CTX.capturing or backend._EXTRA_CTX.is_draft_model
                    or not meta.num_decodes or not meta.num_prefills):
                return original(**kwargs)
            if probe is None:
                group = get_tp_group()
                rank = group.rank_in_group
                check(group.world_size == 4 and 0 <= rank < 4, "TP4")
                log = (root / f"rank-{rank}.jsonl").open("x", encoding="utf-8", buffering=65536)

                def emit(row):
                    flush = row["event"] != "score" or row["index"] == 15
                    print(json.dumps(dict(rank=rank, **row), allow_nan=False), file=log, flush=flush)

                emit(dict(event="init", pid=os.getpid(), mode=mode, plugin=digest(__file__),
                          backend=BACKEND, adaptor=ADAPTOR))
                probe = Probe(mode, original, candidate, torch, emit)
            check(meta.attn_state == backend.AscendAttentionState.ChunkedPrefill
                  and kwargs["query"].device.type == "npu", "unsupported mixed state")
            return probe.invoke(kwargs)

    # Scope the dispatch to this single backend module, never patch torch or device_op.
    backend.DeviceOperator = MixedScores
