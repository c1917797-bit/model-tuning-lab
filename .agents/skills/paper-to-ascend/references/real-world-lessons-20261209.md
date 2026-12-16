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

### CannBot #329 audit and the corrected activation boundary

Issue [#329](https://gitcode.com/cann/cannbot/issues/329) describes the
`kernel-target-driven-rsi` plugin: it starts from a buildable kernel and
representative cases, measures the baseline, explores candidates, and keeps a
candidate only after correctness plus the configured measured improvement
threshold. The implementation is in merged [PR #543](https://gitcode.com/cann/cannbot/pull/543).
The PR notes that end-to-end performance on Ascend hardware was not verified
in its review, so the plugin's existence is not itself a result.

The yyp BOLE work audited here did **not** use that plugin. The execution
directories contain no `kernel-target-driven-rsi` installation, campaign JSON,
CostModel profile, source-bound reference, or `implementation.json`; the
candidate was the private monkeypatch
`bole030_layer0_b32.py` (SHA-256
`29a2479f91d68e27249beb908200fbefc8f49aabd10f87031588e0d64b8680c7`) and a
pre-existing compiled library. Future new operator code must use the plugin;
existing private candidates may be measured only as historical controls.

Do distinguish two C32 results. An earlier native-only capacity arm had
`candidate_activated=false` and remains control evidence. The later
`fused-v4-timed-r11` diagnostic has real layer-0 serving activation, but its
`CONTINUOUS_WIRE_RESULT.json` explicitly says `full_model_bole=false`, keeps
the native model sampler, and reports 163 mixed candidate/native steps and 754
native-fallback rows. It is an actual activation result, not a whole-model
BOLE acceptance or a CannBot result.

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

Do not start another broad NPU sweep from this handoff. For any **new
operator** (including a fused selected-state handoff), first use
`kernel-target-driven-rsi`: create a source-bound baseline, complete case
list, evaluator, reference plan, and CostModel/profile inputs; measure the
baseline; then let the plugin generate and verify candidates. Keep the plugin
run root and generated source outside the repository until its independent
source/hash audit is complete. Its candidate score is still only a component
gate.

The first plugin-backed change should remove selected-state handoff and host
readback from the candidate hot path while preserving the original numerical
gates and fail-closed capacity admission. Validate it with an interleaved,
matched device pair on the representative layer. If the pair is not both
numerically valid and net faster, reject that integration route and move to a
different production seam. Only a candidate-activated serving request that
passes long-range correctness can unlock the Qwen3.8-27B 32K/512/BS32 formal
three-round comparison against native MTP1.


### MAIN admission and dependency gaps (2026-12-09)

- A retry loop is not device execution evidence. The card-4 loop (50 attempts) and card-5 loop (30 attempts) both terminated with exit code 75; every attempt was rejected by MAIN with either “Physical card is reserved” or “pending TP4 priority prevents this single-card backfill”. No device-evaluation report was produced and “npu-smi” showed no running process. Record the operation IDs and terminal evidence; do not relabel this as a kernel failure or a completed measurement.
- The Qwen3.8-27B BF16 weights and the exact vLLM-Ascend 0.30.0 runtime are present under the target's bound runtime directories, but host Python has no torch/torch_npu/vllm imports. Formal serving must enter the bound image/runtime; host-side import failure is an environment fact, not a model result.
- The RSI plugin's automatic search still lacks an approved coding-agent provider on the target (no codex/claude/opencode binaries). Do not fabricate a provider shim. A source-bound plan/reference can be prepared, but optimization search remains pending until an approved provider is available.
- Device-only CostModel initialization for the two opaque external Ascend launches returned covered=0 and total=0. Treat this as a real coverage gap; never insert guessed latency records. Obtain a real msKPP/device-calibrated primitive record before using CostModel to rank candidates.
- Resume only under a fresh MAIN admission window with the intended physical-card lease and an available execution slot. Keep the report paths, hashes, operation IDs, and scheduler rejection evidence immutable.


### Frozen native-MTP1 command correction (2026-12-09)

For Qwen3.8-27B on vLLM/vLLM-Ascend 0.30.0, the strict native-MTP1 baseline must explicitly pass `--speculative-config {"method":"qwen3_5_mtp","num_speculative_tokens":1}`. The matched historical launch also used `--max-model-len 33280`, `--max-num-batched-tokens 8064`, `--max-num-seqs 32`, `--gpu-memory-utilization 0.94`, `--enforce-eager`, `--no-async-scheduling`, chunked prefill, prefix caching, aligned Mamba cache, `--language-model-only`, and `--mamba-ssm-cache-dtype float32`. A generic server launch with no speculative config is not an MTP1 comparison and must not be used as the baseline. The source-bound formal entry is recorded at `plugin-prep-20261209/qwen38-v030-formal-run.json`.


### Correct MAIN invocation and first fresh NPU component pass (2026-12-09)

- `main_admit.py ... single ... -- <evaluator>` already wraps
  `main-single-device-stage.sh`. Passing the owner wrapper again creates a
  nested claim and deterministically returns `Physical card is reserved`.
  The evaluator must also start from the candidate snapshot directory, not
  the package parent, because the adapter resolves `n4_project.json`,
  `N4_BUILD_CURRENT.json`, and `N4_INSTALL_CURRENT.json` relative to its
  current directory.
- The missing standalone artifacts were rebuilt from the pinned
  `head-input-ub-source` using the official build script and installed with
  `actual_device_calls=0`. The current DSO is
  `bole_tree_verify_twig4_head_input_ub.so` (SHA-256
  `518c268201bbd3622e2cea628c29d06bef51e3f34c2ff893736f50161e7b9877`).
- A fresh MAIN-owned physical NPU 4 run then passed
  `real-b32-fixed-n4-a2-l0` with
  `PASS_ACTUAL_B32_TRUE_TOPOLOGY_COMPONENT` at 921.889990568161 us and
  fresh binding SHA-256
  `93329454cd1e34c5739cdc895237957e889b1d220f8754b0b2b4c5ebefe322a4`.
  This is accepted as isolated component evidence only; it is not serving
  activation, long-range correctness, or whole-model throughput.
- The next missing deliverable is a serving-worker integration receipt on
  every TP rank (candidate replacing native GDN/BOLE path). Do not launch the
  Qwen3.8 formal three-round comparison until that receipt and a matched
  short candidate/native pair exist.


### CANN 9.2.1 rebuild and runtime-load audit (2026-12-09)

- The original component DSO was built against host CANN 9.0.0, while the
  exact vLLM-Ascend 0.30 runtime ships CANN 9.2.1. A host-side `ldd`
  therefore was not sufficient evidence for formal-image loadability.
- The CANN 9.2.1 compiler injects its default include tree from
  `ASCEND_HOME_PATH`. Leaving the host environment unchanged mixed
  `/usr/local/Ascend/cann-9.0.0` headers with the runtime 9.2.1 headers and
  produced `g_coreType` redefinitions and missing tikcpp headers. The
  corrected build exports `ASCEND_HOME_PATH`, `ASCEND_TOOLKIT_HOME`,
  `ASCEND_AICPU_PATH`, and `ASCEND_OPP_PATH` to the runtime's 9.2.1
  `aarch64-linux` tree.
- The 9.2.1 compiler emits `__cce_rtKernelEagerLaunch`, not the older
  `__asc_LaunchAndProfiling` entry. The build check must accept either
  supported entry and still reject `__cce_rtLaunch`; otherwise a valid
  9.2.1 build is falsely rejected.
- Rebuild operation `exec-00000000000003d8` completed with CANN 9.2.1.
  The DSO is
  `head-input-ub-source-cann921/bole_tree_verify_twig4_head_input_ub.so`,
  SHA-256 `3203a4ff93d72814baa24ef2e906ce6d57ba353ae20ba6fd33cb73d77d524123`.
  Its controlled `ldd` resolves torch/torch_npu and all CANN libraries to
  the exact runtime tree (driver libraries remain the host-bound driver).
- An exact-image Python probe imported torch 2.10.0+cpu and torch_npu
  2.10.0.post7, loaded the DSO with `ctypes.CDLL`, and observed the custom
  op namespace. This is a loader/ABI check only; it is not an NPU call.
  The CANN 9.2.1 metadata is kept in
  `N4_BUILD_CANN921.json` and `N4_INSTALL_CANN921.json` with
  `actual_device_calls=0`.
- Do not promote this artifact to serving until the standalone evaluator is
  rerun on an actually free MAIN-owned NPU and a vLLM worker receipt proves
  the candidate replaces native GDN on every TP rank.


### B32 donor pin and evidence-directory fixes (2026-12-09)

- The archived B32 true-topology driver uses the head-input-UB verifier DSO
  (SHA-256 `518c268201bbd3622e2cea628c29d06bef51e3f34c2ff893736f50161e7b9877`).
  The admission helper incorrectly applied the B2/B8 ancestor-sparse E6 pin
  (`34e256...`) to every batch, so a valid B32 anchor was rejected before
  device execution. Keep an explicit `B32_VERIFY_SHA` and select it only for
  batch 32; retain E6 for B2/B8. The corrected helper SHA-256 is
  `7f99c2079ee0e454876c172214ed59a089ac28c311f96a799e8ff0e92e22aeef`.
- MAIN's single-device owner exports `QWEN_RUN_EVIDENCE` and creates a
  random evidence directory. B32's driver requires `--out` and its binding
  beside that directory's `physical-mapping.json`; writing directly into a
  summary directory fails closed with `one explicit authorized MAIN owner and
  output receipt`. Use a tiny wrapper that resolves both output paths from
  `$QWEN_RUN_EVIDENCE`, then copy the completed immutable files to the
  summary root after the owner exits.
- The exact vLLM-Ascend runtime is a sibling of the worktree:
  `/home/chicaihong/ascend/vllm-ascend030-runtime.ZmIQP1Jk/exact-image-python`;
  do not prefix it with the qwen36-resume worktree path. The Qwen3.8 weights
  likewise live under `/home/chicaihong/ascend/qwen38-runtime.gnYVlVHs`.
- With those fixes, MAIN operation `exec-0000000000000420` on physical NPU
  4 completed `PASS_ACTUAL_B32_TRUE_TOPOLOGY_COMPONENT` using the CANN 9.2.1
  DSO (SHA-256
  `3203a4ff93d72814baa24ef2e906ce6d57ba353ae20ba6fd33cb73d77d524123`).
  The report SHA-256 is
  `7e672c409b7118d052d11931b05ab5c781e1aae0f6246b08ab2b56846870489f`;
  binding SHA-256 is
  `88bd09d711df31d991edeb658b09cdbf0c7dd28c618d4bf1ef71a6ce74656d5d`.
  Candidate N4 device medians were 0.9226300120 us for the selected path and
  6.5578300953 us for released native depth waves. This is accepted
  CANN9.2.1 component evidence only; it does not prove serving activation or
  whole-model throughput.


### FLA causal-conv ABI closure (2026-12-09)

- The first FLA Ascend-C smoke used the high-level cache layout
  `[slots, dim, width-1]` and a `null_block_id=-1` sentinel. It either failed
  with ACLNN error 561002 or executed with large numerical drift
  (`max_abs_output=15.8046875`, `max_abs_state=12.501953125`). Retain those
  runs as negative ABI evidence; do not reinterpret them as kernel defects.
- Inspection of the exact vLLM-Ascend 0.30 GDN call and the 310P operator test
  established the stable device boundary: token-major `[tokens, dim]` input,
  packed weight `[width, dim]`, state-major cache `[slots, width-1, dim]`,
  block indices excluding reserved null block 0, and `null_block_id=0`.
  Passing an explicit output buffer also matches the production GDN call.
- MAIN TP4 operation `exec-00000000000004ec` reran this ABI on the real
  2--5 reservation using the exact vLLM-Ascend 0.30 image. The immutable
  receipt is
  `.../continuation-48h-20261208T201427Z/causal-fast-abi-v13b.CIBTWFFD/causal-fast-smoke.json`:
  `PASS_CAUSAL_FAST_ABI_NUMERICAL`, `max_abs_output=0.0078125`,
  `max_abs_state=0.0`, dtype `float16`, shape `batch=8, dim=2048, width=4`.
  All four physical NPUs were verified free after cleanup.
- This closes the standalone FLA causal-conv ABI gap only. It does not yet
  prove vLLM serving-worker replacement, long-range GDN state equivalence, or
  Qwen3.8 throughput. The next missing artifact remains a per-rank serving
  activation receipt followed by a matched short native/candidate pair.


### All-GDN candidate wiring (2026-12-09)

- The first v1.8 candidate isolated the missing full-model step: the older
  source only attached layer 0 while the loaded Qwen3.8 model has 48
  `linear_attention` layers (layers 0, 1, 2 and every fourth layer after).
  The new installer enumerates and checks all 48 layers, installs a separate
  per-layer `_forward_core` wrapper, and uses one module-level causal-conv /
  recurrent dispatcher selected by the active layer context. This avoids
  wrapper nesting and preserves native fallback outside an active BOLE frame.
- Each layer now writes to an isolated `layer{idx}-ranks` evidence tree;
  shared draft/prompt maps are intentional, while recurrence context and
  counters stay per layer. The launcher metadata records
  `attached_linear_layers=48` but keeps `full_model_bole=false` until a real
  serving receipt proves all layers were entered and the long-range gate
  passes.
- Static compile passed in the exact vLLM-Ascend 0.30 image. A TP4 activation
  smoke was queued but correctly rejected by MAIN because the existing
  HypIC TP4 job held the reservation; do not bypass that owner. The next
  executable item is the same short shadow smoke after the owner exits,
  followed by per-rank layer-entry counts and a native/candidate pair.


## Plugin ledger versus runtime graph padding (2026-12-15, Ascend HYPIC worker)

- Enabling native decode graphs changes what the attention metadata means: rows are padded
  to the capture size and vllm-ascend inserts a dummy request into query_start_loc (TND
  layout), so num_decodes can exceed the scheduled request count. Any derived-batch ledger
  must be built from the real rows and validated against attention.num_actual_tokens, not
  against the padded count; the padded count is only valid for tensor-shape checks.
- When a runtime fix is validated, re-pin deliberately: copy the frozen worker family,
  rebase only the hash, and prove the old pin equals the fixed file plus the one removed
  line (reverse-restore sha). The pin guard firing is the system working, not a bug.
- Attribute before patching: a four-rank identical exception is deterministic; dump the
  failing frame inputs in a diag-only family, then fix the invariant, then re-qualify the
  full workload (the qualification receipts with readback cover the new path).
