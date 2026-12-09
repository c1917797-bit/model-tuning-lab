"""Exercise schedule continuation and independent receipt-chain rejection."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS

from validate_tp4_hypic import verify_activation, verify_hit_routes
from vllm_hypic_plugin import WorkerHYPIC


def schedule_continuation():
    worker = WorkerHYPIC.__new__(WorkerHYPIC)
    worker.schedule = worker.pending_decode = None
    worker.batch = None
    worker.allow_native_prefix = True
    worker.tracked, worker.warming = {}, {}
    row = NS(req_id="warm", sampling_params=NS(extra_args={"hypic_probe_id": "warm", "hypic_mode": "warm"}),
             prompt_token_ids=list(range(17)), num_computed_tokens=0, mm_features=[], prompt_embeds=None,
             lora_request=None)
    sched = NS(scheduled_new_reqs=[row], num_scheduled_tokens={"warm": 12}, scheduled_spec_decode_tokens={},
               scheduled_encoder_inputs={}, finished_req_ids=set(), scheduled_cached_reqs=NS(req_ids=[]))
    initial = worker.wrap_execute(lambda *_: worker.request, sched)
    assert (initial.cached_prefix, initial.stage_end) == (0, 12)
    sched.scheduled_new_reqs = []
    sched.num_scheduled_tokens = {"warm": 5}
    sched.scheduled_cached_reqs = NS(req_ids=["warm"], num_computed_tokens=[12])
    tail = worker.wrap_execute(lambda *_: worker.request, sched)
    assert tail.ids == initial.ids and (tail.cached_prefix, tail.stage_end) == (12, 17)


def receipt_chain():
    config = {"num_hidden_layers": 2, "layer_types": ["linear_attention", "full_attention"]}
    config_bytes = json.dumps(config).encode()
    requests = [{"request_id": str(i), "segment_sha256": "b" * 64, "segment_start": 10 + i,
                 "segment_length": 16, "seam_width": 8, "prompt_tokens": 40} for i in range(2)]
    manifest = {"source_sha256": "a" * 64, "physical_npus": [2, 3, 4, 5], "layer_kinds": ["gdn", "fa"],
                "model_config_sha256": sha256(config_bytes).hexdigest(), "requests": requests}
    receipts = []
    for request in requests:
        for rank in range(4):
            for layer in range(2):
                gdn = layer == 0
                before, after = "c" * 64, ("d" if gdn else "c") * 64
                start = request["segment_start"] + 8
                row = {"request_id": request["request_id"], "rank": rank, "layer": layer,
                       "serving_pid": rank + 100, "physical_npu": rank + 2, "kind": "gdn" if gdn else "fa",
                       "source_sha256": "a" * 64, "segment_sha256": "b" * 64,
                       "local_body_start": 8, "global_body_start": start, "body_tokens": 8,
                       "logical_positions": list(range(start, start + 8)),
                       "hit": True, "written": True, "decode_handoff": True,
                       "cache_write_sha256": before, "cache_write_readback_sha256": before,
                       "decode_handoff_sha256": after, "decode_readback_sha256": after,
                       "hypic_prefill_end": 32, "native_decode_position": 40,
                       "native_prefill_handoffs": [{"logical_start": 32, "rows": 8, "before_sha256": before,
                                                    "after_sha256": after, "source_state_slot": 7 if gdn else None,
                                                    "target_state_slot": 8 if gdn else None}]}
                row.update({"state_slot": 7, "decode_state_slot": 8} if gdn else
                           {"physical_slots": list(range(8)), "decode_physical_slots": list(range(8))})
                receipts.append(row)
    with TemporaryDirectory() as temp:
        config_path, receipt_path = Path(temp) / "config.json", Path(temp) / "receipts.jsonl"
        config_path.write_bytes(config_bytes)
        write = lambda: receipt_path.write_text("\n".join(map(json.dumps, receipts)), encoding="utf-8")
        write()
        assert verify_activation(manifest, receipt_path, config_path)["verified"]
        receipts[0]["native_prefill_handoffs"][0]["before_sha256"] = "e" * 64
        write()
        assert not verify_activation(manifest, receipt_path, config_path)["verified"]
        receipts[0]["native_prefill_handoffs"][0]["before_sha256"] = "c" * 64
        for row in receipts:
            gdn = row["kind"] == "gdn"
            row["handoff_scope"] = "batched_native_decode"
            row["native_decode_batch_size"] = 4
            row["native_decode_position"] = 41
            row["native_prefill_handoffs"][0]["kind"] = "prompt_tail"
            row["native_prefill_handoffs"].append({"logical_start": 40, "rows": 1, "kind": "mixed_decode",
                                                    "source_state_slot": 8 if gdn else None,
                                                    "target_state_slot": 8 if gdn else None,
                                                    "before_sha256": row["decode_handoff_sha256"],
                                                    "after_sha256": ("e" if gdn else "c") * 64})
            row["decode_handoff_sha256"] = row["decode_readback_sha256"] = ("e" if gdn else "c") * 64
        write()
        assert verify_activation(manifest, receipt_path, config_path)["verified"]
        receipts[0]["native_prefill_handoffs"][1]["kind"] = "prompt_tail"
        write()
        assert not verify_activation(manifest, receipt_path, config_path)["verified"]
        for request in requests:
            request["native_prefix_tokens"] = 0
        for rank in range(4):
            hit_rows = [{"request_id": request["request_id"], "rank": rank, "physical_npu": rank + 2,
                         "serving_pid": rank + 100, "source_sha256": "a" * 64, "segment_sha256": "b" * 64,
                         "segment_start": request["segment_start"], "segment_length": 16, "skipped_rows": 8,
                         "native_prefix_tokens": 0, "stage_end": 32, "gdn_layers": [0], "fa_layers": [1],
                         "readback_enabled": False} for request in requests]
            (Path(temp) / f"hit-{rank}.jsonl").write_text("\n".join(map(json.dumps, hit_rows)), encoding="utf-8")
        assert verify_hit_routes(manifest, Path(temp))["verified"]
        wrong_device = Path(temp) / "hit-0.jsonl"
        wrong_device.write_text(wrong_device.read_text().replace('"physical_npu": 2', '"physical_npu": 5'))
        assert not verify_hit_routes(manifest, Path(temp))["verified"]


if __name__ == "__main__":
    schedule_continuation()
    receipt_chain()
    print(json.dumps({"schedule_continuation": True, "receipt_chain_tamper_rejected": True,
                      "timing_rank_device_mismatch_rejected": True}))

