"""Compare serial and fused native Ascend FIA on identical admitted inputs.

This is a primitive correctness and microtiming probe, not a model-quality or
end-to-end performance result. Run through the existing MAIN single owner.
"""

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import sys
import time


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def new_json(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, indent=2)
        file.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--window", type=Path, required=True)
    parser.add_argument("--expected-physical", type=int, choices=range(2, 6), required=True)
    parser.add_argument("--timing-repeats", type=int, default=3)
    args = parser.parse_args()
    if not 0 <= args.timing_repeats <= 5:
        parser.error("microtiming repeats must be between zero and five")
    source = args.source.resolve(strict=True)
    window = args.window.resolve(strict=True)
    evidence_value = os.environ.get("QWEN_RUN_EVIDENCE")
    if not evidence_value:
        parser.error("MAIN owner QWEN_RUN_EVIDENCE is required before importing torch")
    evidence = Path(evidence_value).resolve(strict=True)
    if not evidence.is_relative_to(window) or evidence == window:
        parser.error("evidence is outside the authorized MAIN window")
    sys.path.insert(0, str(source))
    from vllm_hypic_plugin import source_hash

    if source_hash() != args.source_sha256:
        raise RuntimeError("immutable worker source differs from the requested candidate")
    import torch
    import torch_npu

    torch.npu.set_device(0)
    torch_npu.npu.set_compile_mode(jit_compile=False)
    physical = ctypes.c_int32(-1)
    aclrt = ctypes.CDLL("libascendcl.so")
    if (aclrt.aclrtGetPhyDevIdByLogicDevId(0, ctypes.byref(physical)) != 0
            or physical.value != args.expected_physical or torch.npu.device_count() != 1):
        raise RuntimeError("MAIN logical-zero mapping or single-device visibility differs")
    import vllm_ascend.ops
    from vllm_ascend.attention.attention_mask import AttentionMaskBuilder
    from vllm_ascend.utils import enable_custom_op
    from ascend_prefill_plan import CacheProvenance, SegmentHit, build_prefill_plan, segment_digest
    from vllm_batch_plan import native_stage_plan
    import vllm_hypic_fa as fa

    if Path(fa.__file__).resolve().parent != source or not enable_custom_op():
        raise RuntimeError("unexpected FA module or native custom operators unavailable")
    identity = {
        "scope": "native_FIA_same_input_primitive_not_model_quality_or_E2E",
        "worker_core_sha256": source_hash(), "fa_module_sha256": sha(fa.__file__),
        "probe_sha256": sha(__file__), "physical_npu": physical.value,
        "serving_pid": os.getpid(), "torch": torch.__version__, "torch_npu": torch_npu.__version__,
        "physical_mapping_checked": True, "main_evidence": str(evidence),
    }
    new_json(evidence / "fused-fia-probe-identity.json", identity)
    print(json.dumps({"probe_identity": identity}), flush=True)
    provenance = CacheProvenance(
        "primitive-shape-only-no-model-weights", "1" * 64, "2" * 64, source_hash(), 0)
    mask = AttentionMaskBuilder(torch.device("npu:0")).get_splitfuse_attn_mask()
    results = []

    @torch.inference_mode()
    def run_case(include_tail):
        generator = torch.Generator().manual_seed(4103 + int(include_tail))
        lengths = [32768 + 13 * i for i in range(14 if include_tail else 15)]
        if include_tail:
            lengths.append(32736)
        lengths.append(32768)
        page_counts = [(length + 127) // 128 for length in lengths]
        num_pages = sum(page_counts) + 7
        # All private rows have disjoint, shuffled physical pages, including
        # seven untouched sentinel pages at the end of the permutation.
        permutation = torch.randperm(num_pages, generator=generator).tolist()
        rows, cursor = [], 0
        for count in page_counts:
            rows.append(tuple(permutation[cursor:cursor + count]))
            cursor += count
        document = tuple(100 + i % 20000 for i in range(16384))
        digest = segment_digest(document)
        plans, labels = [], []
        for index, (length, pages) in enumerate(zip(lengths[:-1], rows[:-1])):
            count = 32 if include_tail and index == len(lengths) - 2 else 1
            plans.append(native_stage_plan((17,) * count, length - count, pages,
                                           num_kernel_pages=num_pages, provenance=provenance))
            labels.append("prompt_tail" if count == 32 else "native_decode")
        prompt = (11,) * 3264 + document + (19,) * (32768 - 3264 - len(document))
        hit = SegmentHit(3264, 3264 + len(document), 8, digest, provenance)
        plans.append(build_prefill_plan(prompt, (hit,), rows[-1], num_kernel_pages=num_pages,
                                        provenance=provenance, cached_prefix_end=3072))
        labels.append("hot_32k_prefill")
        layouts = tuple(fa.prepare_attention_layout(plan, "npu:0") for plan in plans)
        torch.npu.synchronize()
        started = time.perf_counter()
        batch = fa.prepare_attention_batch(layouts)
        torch.npu.synchronize()
        prepare_seconds = time.perf_counter() - started

        def random_tensor(shape):
            return torch.randn(shape, generator=generator, dtype=torch.bfloat16).to("npu:0")

        body = fa.CachedAttentionBody(provenance, 3, digest, 8,
                                      random_tensor((16376, 1, 256)), random_tensor((16376, 1, 256)))
        bodies = tuple({} for _ in plans[:-1]) + ({digest: body},)
        total = sum(batch.counts)
        query = random_tensor((total, 6, 256))
        key, value = random_tensor((total, 1, 256)), random_tensor((total, 1, 256))
        initial = (random_tensor((num_pages, 128, 1, 256)), random_tensor((num_pages, 128, 1, 256)))
        serial_cache = tuple(t.clone() for t in initial)
        fused_cache = tuple(t.clone() for t in initial)

        def serial(verify):
            outputs, offset = [], 0
            for layout, body_map, count in zip(layouts, bodies, batch.counts):
                outputs.append(fa.hybrid_attention_prefill(
                    layout, serial_cache, query[offset:offset + count], key[offset:offset + count],
                    value[offset:offset + count], body_map, 3, mask, verify_writes=verify))
                offset += count
            return torch.cat(outputs)

        def fused(verify):
            return fa.batched_hybrid_attention_prefill(
                batch, fused_cache, query, key, value, bodies, 3, mask, verify_writes=verify)

        serial_output, fused_output = serial(True), fused(True)
        torch.npu.synchronize()
        if not (bool(serial_output.isfinite().all()) and bool(fused_output.isfinite().all())):
            raise RuntimeError("nonfinite same-input native FIA output")
        cache_equal = all(torch.equal(a.view(torch.int16), b.view(torch.int16))
                          for a, b in zip(serial_cache, fused_cache))
        if not cache_equal:
            raise RuntimeError("fused K/V private cache bytes differ from serial cache")
        all_close = bool(torch.allclose(serial_output.float(), fused_output.float(), rtol=0.01, atol=0.0005))
        relative = float((serial_output.float() - fused_output.float()).norm() / serial_output.float().norm())
        if not all_close or relative > 0.005:
            raise RuntimeError(f"fused native FIA differs from serial: allclose={all_close}, relative={relative}")
        samples, stage_errors, offset = [], [], 0
        for index, (plan, count, label) in enumerate(zip(plans, batch.counts, labels)):
            left, right = serial_output[offset:offset + count].float(), fused_output[offset:offset + count].float()
            error = float((left - right).norm() / left.norm())
            if error > 0.005:
                raise RuntimeError(f"native FIA stage {index} relative error {error}")
            stage_errors.append(error)
            if label != "native_decode" or index in (0, 7, len(plans) - 2):
                chosen = {0, count - 1}
                if label == "hot_32k_prefill":
                    chosen.update({199, 200, count // 2})
                for local in sorted(chosen):
                    absolute = plan.positions[local]
                    positions = torch.arange(absolute + 1, device="npu:0", dtype=torch.long)
                    table = torch.tensor(plan.page_table, device="npu:0", dtype=torch.long)
                    pages = table[positions // 128]
                    k = fused_cache[0][pages, positions % 128, 0].float()
                    v = fused_cache[1][pages, positions % 128, 0].float()
                    scores = query[offset + local].float() @ k.T * (256 ** -0.5)
                    reference = scores.softmax(dim=-1) @ v
                    actual = fused_output[offset + local].float()
                    error = float((actual - reference).norm() / reference.norm())
                    if error >= 0.02:
                        raise RuntimeError(f"causal FP32 reference differs: stage={index}, position={absolute}, error={error}")
                    samples.append({"stage": index, "kind": label, "packed_row": offset + local,
                                    "logical_position": absolute, "fp32_reference_relative_error": error})
            offset += count
        written = set(batch.write_slot_ids)
        # Full-cache comparison includes untouched prefix, padding and sentinel
        # pages. Explicit sentinel readback also binds the original initial data.
        sentinel = torch.tensor(permutation[cursor:], device="npu:0", dtype=torch.long)
        untouched = all(torch.equal(t[sentinel].view(torch.int16), original[sentinel].view(torch.int16))
                        for t, original in zip(fused_cache, initial))
        if not untouched or len(written) != len(batch.write_slot_ids):
            raise RuntimeError("sentinel bytes changed or private write slots overlap")
        timings = {"serial": [], "fused": []}
        if args.timing_repeats:
            # Warm both exact call shapes outside the recorded microtimings.
            serial(False)
            fused(False)
            torch.npu.synchronize()
            for repetition in range(args.timing_repeats):
                for name, function in (("serial", serial), ("fused", fused))[::1 if repetition % 2 == 0 else -1]:
                    torch.npu.synchronize()
                    started = time.perf_counter()
                    output = function(False)
                    torch.npu.synchronize()
                    timings[name].append(time.perf_counter() - started)
            del output
        result = {
            "case": "14_decode_tail32_hot32k" if include_tail else "15_decode_hot32k",
            "stage_count": len(plans), "native_decode_rows": labels.count("native_decode"),
            "logical_lengths": lengths, "query_rows": total, "span_count": len(batch.packed_query_ends),
            "packed_query_ends": batch.packed_query_ends, "logical_kv_ends": batch.logical_kv_ends,
            "physical_pages": num_pages, "private_write_rows": len(written),
            "outputs_bitwise_equal": bool(torch.equal(serial_output, fused_output)),
            "outputs_allclose": all_close, "output_relative_error": relative,
            "stage_relative_errors": stage_errors, "entire_cache_bytes_equal": cache_equal,
            "untouched_sentinel_bytes_equal": untouched, "causal_reference_samples": samples,
            "frame_prepare_seconds": prepare_seconds, "microtiming_seconds": timings,
            "serial_cache_and_fia_submissions": len(plans), "fused_cache_and_fia_submissions": 1,
            "timing_scope": "one_FA_layer_with_synchronization_not_E2E_or_hardware_profile",
        }
        print(json.dumps(result), flush=True)
        return result

    for include_tail in (False, True):
        results.append(run_case(include_tail))
        torch.npu.empty_cache()
    new_json(evidence / "fused-fia-probe-result.json", {"identity": identity, "cases": results, "passed": True})
    print("same_input_native_FIA_passed", flush=True)


if __name__ == "__main__":
    main()
