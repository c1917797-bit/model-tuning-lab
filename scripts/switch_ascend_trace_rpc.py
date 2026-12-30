"""Bounded eager TP state capture inside the existing V1 worker group. No import hooks."""

import hashlib
from pathlib import Path
import re

import switch_ascend_probe_worker as rank
import switch_ascend_trace_worker as trace
import switch_ascend_trace_merge as shards
import switch_ascend_trace_reader as reader

_check, _digest = rank._check, rank._digest
_ATTR = "_mst_tp_state_v1"
SOURCE_PINS = {
    "vllm-ascend/vllm_ascend/ops/gdn.py": "5e3b0fb0d9fd71bdcf64fdd5f0e182f12041e291b0122b638613ada2f53224ed",
    "vllm-ascend/vllm_ascend/ops/gdn_attn_builder.py": "66c1475836292660b6502cfcfc08f8a0dcd3e25f4941dcec11d6db0baa96987a",
    "vllm-ascend/vllm_ascend/attention/attention_v1.py": "bea4e410f797557e29cedbb495024147606e74b0e056d725194760ca69296eba",
    "vllm/vllm/model_executor/layers/mamba/mamba_utils.py": "ce9845b4a4ef4bc46577a33038ed69d59ceccb52f30e9c5bdaa36e48be3b2ca4",
    "vllm/vllm/model_executor/models/qwen3_5.py": "3abeac36180df7bd1bd96b1a7c698a8f212d92c063026420cbdd16d1980e90e6",
    "vllm/vllm/model_executor/models/qwen3_next.py": "4fa5112ac2bf7886d41d9e1f6c3da8793620d1ec49c961b31e9609459a6a7f7a",
    "vllm/vllm/v1/worker/gpu_model_runner.py": "87c29d08c0bbf66993d8b984811e7325e35e6436242a773feb55ec88f16b2c51",
    "vllm/vllm/v1/worker/utils.py": "0ca3ec6bf4d20076145b7fe64e564962adebedc8f75a856b517ba0b2f2d77acf",
}


def code_pin():
    path = Path(__file__)
    raw = path.read_bytes() if path.is_file() else __loader__.get_data(__file__)
    return hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()


def audit_sources(root="/vllm-workspace"):
    """Match the reviewed V1 block table, state layout and model sources before launch."""
    base = Path(root).absolute()
    for name, pin in SOURCE_PINS.items():
        path = base / name
        _check(
            path.is_file()
            and path.resolve() == path
            and hashlib.sha256(path.read_bytes()).hexdigest() == pin,
            "unreviewed paged state source " + name,
        )
    return _digest(SOURCE_PINS)


def pins():
    return dict(
        observer=trace.code_pin(),
        merge=shards.code_pin(),
        reader=reader.code_pin(),
        rpc=code_pin(),
        sources=_digest(SOURCE_PINS),
        rank=rank.code_pin(),
    )


class Gather:
    """Gather only active CPU slices. A fixed-size header precedes every variable-size exchange."""

    def __init__(self, group, lane, layout, sample):
        import torch.distributed as dist

        self.group = group
        self.lane = lane
        self.layout = layout
        self.tp = layout["tp"]
        self.sample = sample
        self.frame = 0
        _check(
            type(lane) is int
            and 0 <= lane < self.tp
            and (
                self.tp == 1
                or (
                    group is not None
                    and dist.get_backend(group) == "gloo"
                    and dist.get_world_size(group) == self.tp
                    and dist.get_rank(group) == lane
                )
            ),
            "need the ordered TP CPU group",
        )

    def _all(self, value):
        import torch
        import torch.distributed as dist

        if self.tp == 1:
            return [value]
        # Gloo writes on another thread. Never give it inference-only output tensors.
        with torch.inference_mode(False):
            output = [torch.empty_like(value) for _ in range(self.tp)]
            dist.all_gather(output, value.contiguous(), group=self.group)
        return output

    def __call__(self, data, *, kind, index, length):
        import torch

        roles = ("key", "value") if kind == "full_attention" else ("conv", "recurrent")
        header = [
            self.sample,
            self.layout,
            self.frame,
            kind,
            index,
            length,
            [(k, list(data[k].shape), str(data[k].dtype)) for k in roles],
        ]

        def key(lane):
            return list(bytes.fromhex(_digest([lane, header])))

        stamps = self._all(torch.tensor(key(self.lane), dtype=torch.uint8, device="cpu"))
        _check(
            all(t.tolist() == key(i) for i, t in enumerate(stamps)),
            "rank, sample, layer or shape drift before gather",
        )
        rows = [{} for _ in range(self.tp)]
        for role in roles:
            for i, t in enumerate(self._all(data[role])):
                rows[i][role] = t
        self.frame += 1
        return shards.merge(rows, layout=self.layout, kind=kind)


def _group():
    from vllm.distributed.parallel_state import get_tp_group

    return get_tp_group().cpu_group


def _patch(worker, job):
    """An integration job is always clean. Patch jobs must own their active quality hook."""
    active = vars(worker).get(rank._QUALITY)
    if "permit" not in job:
        _check("patch_sha256" not in job and active is None, "foreign integration patch")
        return None
    permit = job["permit"]
    pin = job.get("patch_sha256")
    _check(
        type(permit) is dict
        and _digest(permit) == job["sample"]
        and permit["arm"] in ("disabled", "enabled", "restarted")
        and permit["tp"] == job["layout"]["tp"]
        and permit["pins"] == job["pins"]
        and permit["layout_sha256"] == _digest(job["layout"])
        and permit["weights_sha256"] == job["spec"]["weights_sha256"]
        and _digest(job["prompt_ids"]) == job["spec"]["input_sha256"]
        and type(pin) is str
        and re.fullmatch("[a-f0-9]{64}", pin)
        and pin != "0" * 64,
        "unbound patch observation",
    )
    expected = pin if permit["arm"] == "enabled" else None
    _check(
        permit["patch_sha256"] == permit["binding_sha256"] == expected
        and (
            active is not None and active[0][0] == job["sample"]
            if expected is not None
            else active is None
        ),
        "missing, stale or foreign patch activation",
    )
    return expected


def dispatch(worker, action, job, token=None):
    """Attach after admission and remove before engine teardown. Never return tensor payloads."""
    wrapped = vars(worker).get("worker")
    if wrapped is not None and hasattr(wrapped, "model_runner"):
        worker = wrapped
    owner = _digest(job)
    held = vars(worker).get(_ATTR)
    if action == "abort":
        if held is not None:
            _check(held[0] == owner, "foreign state observer")
            held[1].release()
            delattr(worker, _ATTR)
        return dict(aborted=True)
    layout = job["layout"]
    state = rank.inspect_rank(worker, job["sample"], None, "inspect")
    lane = state["lane"]
    _check(
        state["world"] == layout["tp"]
        and state["replica"] == state["stage"] == 0
        and state["rank"] == lane
        and state["patch_sha256"] == _patch(worker, job)
        and job["workers"][lane] == state["state_sha256"]
        and job["pins"] == pins(),
        "worker changed during state observation",
    )
    reply = dict(rank=lane, owner=owner, action=action, state_sha256=state["state_sha256"])
    if action == "install":
        _check(held is None and token is None, "observer already installed")
        _check(audit_sources() == job["pins"]["sources"], "source drift")
        view = reader.Reader(worker, spec=job["spec"], request_id=job["internal"], layout=layout)
        params = list(view.model.parameters())
        _check(
            worker.device.type == "npu"
            and params
            and all(p.device == worker.device for p in params),
            "model is not resident on the reviewed device",
        )
        gather = Gather(_group(), lane, layout, owner)
        probe = trace.Observer(
            view.model,
            view.layers,
            view,
            spec=job["spec"],
            prompt_ids=job["prompt_ids"],
            request_id=job["internal"],
            device=worker.device,
            gather=gather,
        )
        probe.install()
        setattr(worker, _ATTR, (owner, probe))
    else:
        _check(held is not None and held[0] == owner, "missing or stale observer")
        probe = held[1]
        if action == "sample":
            probe.sample(token)
            reply["step"] = probe.steps[-1]
        else:
            _check(action == "release" and token is None, "unknown observer operation")
            record = probe.release()
            delattr(worker, _ATTR)
            record["steps_sha256"] = _digest(record.pop("steps"))
            record["frames"] = probe.gather.frame
            record.update(rank=lane, state_sha256=state["state_sha256"])
            reply["observation"] = record
    return dict(reply, run_id=probe.run_id, count=len(probe.steps))
