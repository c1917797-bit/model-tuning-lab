# DeltaLog on Ascend 910B4: 16-step card 5 result

On 1 December 2026 the single-card eager component completed 16 steps. The domain-specific checks passed. The frozen strict numerical check failed. Full-model performance and task accuracy remain unmeasured.

## What ran

The original numeric owner was `exec-0000000000011dbb`. The stage's own producer used physical card 5 and reported 177.67 s. It emitted 40 records, including 32 mixed records across batch sizes 1 and 16. The domain reader accepted all 32 mixed records and all 63 sidecars. Independent readback verified that both owned containers exited and the owner and child were gone. Card 5 had no compute PID at the release check. Other workloads were preserved.

## Why the strict check failed

The strict reader stopped at batch 1, step 0. Across the 32 stored mixed records, applying the unchanged limits to the stored historical metrics finds 32 prefill output violations, 32 prefill state violations, four decode output violations and zero decode state violations. These counts come from the complete domain report. The original strict reader itself recorded five rows before stopping.

For the first failing prefill, the candidate and two invocations of the native chunk received byte-identical inputs, including the initial state. The candidate output and state matched both native returns byte for byte. All three therefore share that frame's discrepancy against the strict CPU64 reference. The data do not identify an internal chunk rounding point.

For the first failing decode, round-to-nearest-even BF16 conversion of the recorded 1,536 FP32 values reproduced all 1,536 actual outputs bit for bit. Quantization alone gave a peak relative error of 0.00307441, compared with the measured strict error 0.00307437 and the frozen limit of 0.00303. This attribution is scoped to the first failing frame. The original numerical verdict and limits stand.

## Host finalization and next evidence

The outer owner exited 3 after postverification encountered an unregistered inventory change. The two owned containers finished in a lifecycle order the previous codec could not represent. The failure-time full inventory was not persisted, so other simultaneous changes cannot be excluded. A separately prepared codec can represent both legitimate orders within the existing 54-byte record, rejects unexpected identities, and reproduced 48 historical records. It has not been used to change the historical verdict.

The remaining numerical question is where the shared native prefill and high-precision reference first diverge. Use the retained batch-1 frame to reproduce the actual chunk precision boundaries. Full GDN, graph/PDC, end-to-end throughput, TTFT/TPOT, and GSM8K/HumanEval/MMLU have no qualifying result in this run.

## Host evidence

- `EXECUTION_K_CARD5_NUMERIC16_TERMINAL_20261201.json (3b999a8754ad4b2b14de610b156073106d8281cf901f80d49ffc225ab77253e0)`
- `FIRST_MIXED_B1_NUMERICAL_ATTRIBUTION_20261201.json (bcbd84d401ff9aa5104433a547ee7dc0dc52947b93cfc07a14a2994a92626912)`
- `delta_source_prepare/r6k_n16_owned_order_repair_v1/SOURCE_ONLY_ORDER_REVIEW.json (5152ace3a8b5ef342e737408ae002e5c15c01e326f892ef623fc85cddb770d6e)`
