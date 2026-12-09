# BOLE/DeltaLog real-device lessons (2026-12-09)

This is a maintainer aid, not a new acceptance protocol. It summarizes the
Qwen3.8-27B BF16 work on yyp (vLLM/vLLM-Ascend 0.30.0, TP4, physical NPU
2–5, 32K input, 512 output, BS32). It intentionally keeps component,
shadow, diagnostic, and serving scopes separate. Private source, model
weights, RAW tensors, credentials, and generated outputs remain outside Git.

## Decision at this handoff

The paper mechanism is not rejected. The current BOLE/DeltaLog integration is
not accepted for whole-model performance: no candidate-activated, matched
native-MTP1 three-round result has passed the frozen numerical contract, and
the measured end-to-end paths are slower. Do not report a throughput, TTFT,
TPOT, or E2E gain from the evidence below.

## What actually succeeded

- **Device and scope evidence:** the real TP4 worker could be attached to
  physical 2–5, and independent readers could verify four-rank receipts. This
  proves target-device execution and evidence plumbing, not a speedup.
- **Shadow numerical boundary:** two disjoint same-engine candidate intervals
  passed the 34-stream token/state checks in the independent report
  `queue-BOLE-DeltaLog-Q2-page-table-reuse-C32.detached-130638Z/INDEPENDENT.json`
  (SHA-256
  `099f3c887afc9edd5cbc2662eb4fcc4bb82d9e945d5ebc4312296211edf04dcb`).
  The interval was a shadow/engine check; it did not alter serving traffic and
  cannot support an E2E claim.
- **Local recurrence/kernel evidence:** on real frames, the BOLE recurrence
  itself was faster than native and the combined BOLE+DeltaLog kernel path can
  be faster when buffers are preallocated. Those are component results only;
  selector, ownership, state handoff, sampling, and target work must be
  included before promotion.
- **Three-frame and allocator diagnostics:** a single-card three-frame replay
  matched BF16 outputs and FP32 state for that isolated input. A retained-buffer
  probe also showed that `allocated`, `reserved`, and driver-free memory can
  move independently. These results identify testable mechanisms, not a
  production replacement.

## What failed or remains inconclusive

- **Serving activation was absent in the formal C32 arm.** The 32/32 HTTP
  requests completed on the native MTP1 capacity/control path with
  `candidate_activated=false` and `formal_comparison=false`. Its throughput and
  latency are control observations only; never label them BOLE/DeltaLog gains.
- **The narrow BOLE gate lost its net budget.** In a real 114-row/15-role
  single-NPU pair, recurrence was about 10.8% faster, but total BOLE time was
  about 15.8% slower. Selected-state handoff was the dominant extra segment.
  The frozen BOLE BF16 gate also had one element out of bounds, so this version
  must not enter long-range testing.
- **The B15 Q4 selector was slower even before full serving.** Interleaved
  real-device medians were 3.3685 ms versus 3.3273 ms for the control (about
  1.24% slower), despite passing the local state checks. Stop this branch; do
  not append host synchronisation or copy-stream tweaks to the same ABI.
- **A layer-level model replay was not a formal pair.** One Qwen3.8 layer
  diagnostic was roughly 50.53 tok/s versus a separate historical native run
  around 107.33 tok/s. It exposed CPU FP64, D2H/readback, copies, and redundant
  native work, but the runs were not matched and cannot prove the algorithm is
  intrinsically ineffective.
- **Cold reclaim did not solve the path.** Calling `empty_cache()` only after
  the original drain completed increased observed free memory and admitted a
  few more frames, but added tens of milliseconds per rank and did not provide
  continuous coverage. Never put it in a hot decode loop or bypass the
  original capacity guard by adding reserved bytes to driver-free bytes.
- **Causal microbenchmarks were confounded.** Candidate-first order, extra
  native warmup, event waits, tensor lifetime, and stream ordering changed the
  result. An apparent event-based fix disappeared when an extra native call was
  added without the event. Treat those runs as inconclusive until order,
  warmup, stream, and liveness are factorially controlled.

## Root-cause model for the regression

The current loss is an implementation/serving-path problem until a matched
candidate-activated run proves otherwise:

1. The recurrence saves device work, but the path adds selected-state
   handoff, private seed/tape materialisation, ownership checks, CPU/FP64
   validation, D2H reads, and synchronisation.
2. The candidate often coexists with native work instead of replacing it, so
   the saved GDN work is not the saved serving work.
3. Retained memory is not equivalent to immediately allocatable contiguous
   memory on the correct stream. `allocated`, `reserved`, driver free bytes,
   backing range, and owner/lifetime must be reported separately.
4. A component or shadow can pass while the production sampler, scheduler,
   KV/state commit, and fallback path still run natively. Activation must be
   proven at the actual serving producer, on every TP rank.

## Rules for the next maintainer

### Before touching an NPU

- Freeze model/tokenizer, runtime/plugin/source hashes, dtype, TP and physical
  NPU ownership, prompt/output lengths, batch/concurrency, port, and one unique
  output root. Recheck that owner, guest, and independent reader resolve the
  same absolute inputs and implementation.
- Read the current handoff and classify the proposed run as component,
  shadow, diagnostic, serving, or formal. A shadow or native-only capacity arm
  cannot be promoted by relabelling.
- Predeclare a stop-loss budget. If the real candidate is not activated, if a
  local matched pair is slower, or if the remaining covered fraction cannot
  reach the target by an Amdahl bound, stop before long-range or formal TP4.

### Numerical and activation gates

- Keep the original BF16 output, FP32 state, DeltaLog, and independent FP64
  gates. Do not change the return dtype, reference rounding, threshold, or
  fallback semantics to make a run pass.
- Require a serving-worker receipt carrying request ID, decode position,
  candidate/native action, source hash, and every TP rank. Plugin loading,
  registration, a plan file, or a sidecar frame is not activation evidence.
- For long range, require the same accepted tokens, state handoff, scheduler
  commit, KV ownership, and normal EOS behavior. A prefix, one layer, or one
  isolated card is not a full-model result.

### Performance gates

- Use a fresh native MTP1 control and a candidate arm with identical model,
  input, batch, concurrency, warmup, sampling, cache policy, and output
  termination. Interleave order or randomize it, and report warmup separately.
- Attribute only work that the candidate actually removes. Include selector,
  handoff, state commit, fallback, sampling, communication, and host waits in
  the candidate clock. Report device intervals and end-to-end wall time
  separately.
- Run a short representative pair before long range. Proceed to long range
  only if the candidate is numerically valid and locally net faster. Proceed
  to three formal whole-model rounds only after the candidate has real serving
  activation and the Amdahl budget can reach the target.
- Report throughput, TTFT, TPOT, E2E, accepted-token/step counts, fallback
  counts, and candidate activation. Never infer throughput improvement from a
  faster recurrence or a lower kernel time alone.

### Memory and concurrency

- Record `memory_allocated`, `memory_reserved`, driver free bytes, private
  backing size, stream/event completion, and owner/lifetime at each admission.
  Preserve the fail-closed capacity guard until a replacement allocator has
  a real contiguous-capacity and stream-safety proof.
- Keep TP4 ownership exclusive. Parallelize CPU analysis and independent
  readers only when they cannot overlap the formal NPU owner or mutate its
  evidence. On timeout, inspect the existing handle and terminal state before
  retrying.

## Required report vocabulary

Use `accepted`, `rejected`, `inconclusive`, or `failed`, with scope. Examples:
`accepted: isolated recurrence component`; `rejected: B15 selector local
budget`; `inconclusive: non-matched layer diagnostic`; `failed: formal arm had
candidate_activated=false`. Keep the evidence path and SHA-256 beside each
claim. A negative result is a useful maintenance artifact when it closes a
route or identifies the next measurable boundary.

## Next executable change (when the goal is resumed)

Do not start another broad NPU sweep from this handoff. First implement one
small, source-bound change that removes the selected-state handoff and host
readback from the candidate's hot path while preserving the original numerical
gates and fail-closed capacity admission. Validate it with an interleaved,
matched device pair on the representative layer. If the pair is not both
numerically valid and net faster, reject that integration route and move to a
different production seam. Only a candidate-activated serving request that
passes long-range correctness can unlock the Qwen3.8-27B 32K/512/BS32 formal
three-round comparison against native MTP1.
