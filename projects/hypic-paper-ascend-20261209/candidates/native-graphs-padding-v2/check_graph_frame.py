"""CPU controls using the exact native builder's CPU-produced padding rows."""

import json
from pathlib import Path
from types import SimpleNamespace as NS

import torch

from vllm_graph_frame import padded_graph_decodes
from vllm_hypic_batch import BatchHYPIC
from vllm_hypic_plugin import WorkerHYPIC


def reject(call):
    try:
        call()
    except (ValueError, RuntimeError):
        return
    raise AssertionError("invalid padded native frame was admitted")


def packet(case, positive_fa_dummy):
    actual, padded = case["actual"], case["padded"]
    descriptor, graph = object(), object()
    entry = NS(aclgraph=graph, output=torch.empty(padded, 8))
    model = NS(concrete_aclgraph_entries={descriptor: entry})
    schedule = NS(num_scheduled_tokens={f"r{i}": 1 for i in range(actual)},
                  scheduled_spec_decode_tokens={}, scheduled_encoder_inputs={})
    states = {rid: NS(num_computed_tokens=100 + i * 7, prompt_token_ids=[11] * 32)
              for i, rid in enumerate(schedule.num_scheduled_tokens)}
    order = {rid: actual - 1 - i for i, rid in enumerate(states)}
    logical = [None] * actual
    for rid, index in order.items():
        logical[index] = states[rid].num_computed_tokens
    positions = torch.zeros(3, padded, dtype=torch.int64)
    positions[:, :actual] = torch.tensor(logical)
    metadata = {}
    for index in (3, 7):
        if positive_fa_dummy:
            q = list(range(actual + 1)) + [padded]
            fa_decodes = actual + int(padded - actual == 1)
            fa_decode_tokens = padded if padded - actual == 1 else actual
        else:
            q = case["query_start_loc"]
            fa_decodes, fa_decode_tokens = padded, actual
        metadata["fa", index] = NS(
            num_actual_tokens=actual, num_decodes=fa_decodes, num_decode_tokens=fa_decode_tokens,
            query_start_loc=torch.tensor(q, dtype=torch.int32), seq_lens=torch.tensor([v + 1 for v in logical]),
            slot_mapping=torch.arange(actual, dtype=torch.int32))
    for index in (0, 1):
        slots = torch.tensor(case["state_indices"], dtype=torch.int32)
        slots[:actual] += index
        offsets = torch.tensor(case["query_start_loc"], dtype=torch.int32)
        metadata["gdn", index] = NS(
            num_actual_tokens=actual, num_prefills=0, num_prefill_tokens=0, num_decodes=padded,
            num_decode_tokens=actual, num_spec_decodes=0, num_spec_decode_tokens=0,
            spec_sequence_masks=None, non_spec_state_indices_tensor=slots,
            non_spec_query_start_loc=offsets,
            non_spec_decode_metadata=NS(causal_conv1d=NS(
                cache_indices=slots.clone().reshape(padded, 1), query_start_loc=offsets.clone())))
    context = NS(batch_descriptor=descriptor, cudagraph_runtime_mode="FULL", capturing=False,
                 attn_metadata=metadata)
    worker = NS(native_decode_graphs=True, schedule=schedule, runner=NS(model=model, requests=states,
                input_batch=NS(req_id_to_index=order)), forward_context=lambda: context,
                fa_layers={3: object(), 7: object()},
                gdn_layers={i: NS(kv_cache=(NS(shape=(256,)), NS(shape=(256,)))) for i in (0, 1)},
                fa_meta=lambda i, m: m["fa", i], gdn_meta=lambda i, m: m["gdn", i])
    worker.graph_frame_admission = (model, descriptor, entry, graph, actual, padded, entry.output.data_ptr())
    return worker, positions, metadata, context


def main():
    fixture = json.loads((Path(__file__).parent / "fixtures/native_graph_padding_cpu.json").read_bytes())
    assert fixture["scope"] == "CPU_execution_of_exact_native_padding_method_not_served_NPU"
    assert fixture["native_builder_sha256"] == "42cc0284b57193112b8a8ad19704aa3401f02294f0c36333c307d748f462fe16"
    for case in fixture["cases"]:
        for fa_form in (False, True):
            worker, positions, metadata, context = packet(case, fa_form)
            actual, padded = case["actual"], case["padded"]
            saved = []
            for item in metadata.values():
                saved.extend((value, value.clone()) for value in vars(item).values() if torch.is_tensor(value))
                if hasattr(item, "non_spec_decode_metadata"):
                    saved.extend((value, value.clone()) for value in vars(item.non_spec_decode_metadata.causal_conv1d).values())
            rows = BatchHYPIC(worker).frame(padded, positions, metadata)
            assert [row.request_id for row in rows] == [f"r{i}" for i in reversed(range(actual))]
            assert all(row.native_decode and row.rows == 1 for row in rows)
            assert padded_graph_decodes(worker, padded, actual, positions, metadata) == actual
            assert all(torch.equal(value, old) for value, old in saved)
            gdn = metadata["gdn", 1]
            gdn.non_spec_state_indices_tensor[-1] = 9
            reject(lambda: BatchHYPIC(worker).frame(padded, positions, metadata))
            gdn.non_spec_state_indices_tensor[-1] = 0
            gdn.non_spec_query_start_loc[-1] = actual + 1
            reject(lambda: BatchHYPIC(worker).frame(padded, positions, metadata))
            gdn.non_spec_query_start_loc[-1] = actual
            gdn.non_spec_decode_metadata.causal_conv1d.cache_indices[-1] = 9
            reject(lambda: BatchHYPIC(worker).frame(padded, positions, metadata))
            gdn.non_spec_decode_metadata.causal_conv1d.cache_indices[-1] = 0
            metadata["fa", 7].seq_lens[0] += 1
            reject(lambda: BatchHYPIC(worker).frame(padded, positions, metadata))
            metadata["fa", 7].seq_lens[0] -= 1
            positions[:, 0] += 1
            reject(lambda: BatchHYPIC(worker).frame(padded, positions, metadata))
            positions[:, 0] -= 1
            context.capturing = True
            reject(lambda: BatchHYPIC(worker).frame(padded, positions, metadata))
            context.capturing = False
            context.cudagraph_runtime_mode = "NONE"
            reject(lambda: BatchHYPIC(worker).frame(padded, positions, metadata))
            context.cudagraph_runtime_mode = "FULL"
            previous = worker.graph_frame_admission
            worker.graph_frame_admission = None
            reject(lambda: BatchHYPIC(worker).frame(padded, positions, metadata))
            worker.graph_frame_admission = previous
    worker = WorkerHYPIC.__new__(WorkerHYPIC)
    worker.native_decode_graphs = True
    old, admitted = object(), object()
    worker.graph_frame_admission = old
    worker.graph_admission = lambda _: admitted

    def broken(*args, **kwargs):
        assert worker.graph_frame_admission is admitted
        raise RuntimeError("deliberate forward failure")

    worker._wrap_forward_impl = broken
    reject(lambda: worker.wrap_forward(None, 4, None, None, None, None))
    assert worker.graph_frame_admission is old
    print(json.dumps({"scope": "CPU_native_builder_padding_contract_not_served_NPU",
                      "actual_shapes": [[case["actual"], case["padded"]] for case in fixture["cases"]],
                      "native_GDN_pad_used": True, "FA_zero_or_positive_dummy_prefixes": True,
                      "prepared_real_row_reorder": True, "parent_tensors_unchanged": True,
                      "nonnull_dummy_bad_offsets_conv_slots_FA_lengths_positions_capture_rejected": True,
                      "eager_padding_not_silently_admitted": True, "admission_restored_on_failure": True,
                      "served_NPU_graph_gate": "not_run"}))


if __name__ == "__main__":
    main()
