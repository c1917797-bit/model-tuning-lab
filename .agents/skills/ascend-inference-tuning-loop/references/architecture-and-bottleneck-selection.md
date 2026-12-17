# Architecture and bottleneck before implementation

Read before ranking or resuming Ascend inference optimizations, especially hybrid GDN
models, low-bit caches, and prefill-only kernels. This reference supplements the
existing validation DAG and causal-recovery rules; it changes selection, not
acceptance thresholds. Practice source: October14 Qwen paper reassessment and
five-round rehearsal follow-through.

## 跨工作区接续

记录实际仓库根、分支、HEAD、未提交变更及生效的规则路径。核对最新用户目标、
当前实验约定、同一实现的最新终态，再读历史交接。执行端与维护端分叉时，
以选定的已审版本为参照，检查实际文件，包含引用和脚本。示例在仓库根执行，
`reviewed` 为已确认的提交 ID。

```sh
git status --short --branch
git rev-parse --show-toplevel HEAD
git rev-parse --verify "${reviewed}^{commit}" &&
  git diff --name-status "$reviewed" -- AGENTS.md .agents/HANDOFF.md .agents/skills.registry.yaml .agents/skills
git ls-files --others --exclude-standard -- .agents/skills
```

提交缺失或离线时标记未核对，可用已审文件哈希逐项比对。保留目标机专有补充，
只合入已审差异，复查实际加载路径和结果。无需让整棵分支相同。规则、数值判据
或最新失败互相冲突时，先解决受影响项，其余独立项可继续。旧指令中“待验证”
遇到后续同实现的有效失败时，以该失败为准。新开会话或换目录不能清空失败记录。

## 收益预算与退出条件

对固定成功输出量的吞吐目标，用相同请求最早提交到最后完成的墙钟 T
（已有协议另定边界时沿用该边界）。取候选实际能触及的关键路径时长上界 E。
按时间区间并集去重，排除被遮蔽的工作。阶段总时长只能作宽松上界。
按当前覆盖限制层、步、形状和 rank，不用命中次数比例代替时长。

目标增幅 g 用小数表示。至少要节省 `T × g / (1 + g)` 秒。若其余阶段不变，
局部耗时全消且新增不可重叠成本至少为 H 秒，最乐观增幅为
`T / (T − E + H) − 1`。H 未知时可取零作乐观估计。若调度或批次组成
随之改变，重新测受影响范围。不能把固定阶段假设下的上限外推给新机制。
记录原始证据定位与假设。可用[预算工具](../scripts/throughput_budget.py)复核。

```sh
python3 .agents/skills/ascend-inference-tuning-loop/scripts/throughput_budget.py --wall 128.26807533 --eligible 10.42685 --target-pct 15
```

| 证据 | 下一步 |
|---|---|
| 测量边界不清、区间重叠未消除或接管未证实 | 只做一次针对性归因，列出可区分的观测量和相反结果各自的动作。 |
| 上限低于目标 | 移出单独达标路线。可保留有独立验证价值的组件，指明拟组合项、额外成本及避免重复计时的方法。 |
| 上限够大 | 在有证据的候选中比较预期净节省、正确性风险和验证成本。优先试不改计算语义的现有能力。先测一个变量，保留回滚方式。 |
| 只加速了内核，包含打包、同步、状态交接的匹配总区间回退 | 暂停扩大。定位并隔离新增开销，改变相关实现后先重测同一总区间和原数值门槛。 |
| 有效整模配对回退或数值失败 | 分别记录 rejected 或 failed，停用该版本。仅在改变相关机制或获得能推翻原归因的新证据后重开，并链接旧结果。 |
| 可复核正收益但未达标 | 保留组件及其适用范围。验证组合时重测原生、A、B、A+B。未按协议通过全部条件前不宣布验收。 |

若怀疑插件自身耗时，用原生、加载但关闭、真实开启三组隔离装载成本。
正式增量始终相对用户指定的原生对照。保持生产检查一致，额外诊断单列。
不要为了加速删掉正确性所需的保护。共享相同瓶颈的两个实现不能充当独立备选。

## Selection record

Bind the installed checkpoint config and original weight identity, model/runtime
classes, exact image/CANN/operator sources, workload and supported plugin seam.
A family name such as Qwen3.X does not identify attention form or tensor shapes.
For a hybrid model, map each method separately to GDN prefill/chunkwise, GDN
recurrent decode, full-attention KV/readout, MLP/projection or communication.
Layer count is not elapsed-time share. Do not confuse GDN recurrent state with
a token-growing Transformer KV cache.

Before expensive adaptation, record:
- the dataflow and source/version/license, including the paper formula when relevant;
- the actual worker/operator call chain and affected shapes/stages;
- comparable target-model profiling or a bounded experiment that will establish
  the missing opportunity; identify its next observable decision;
- new packing, conversion, scratch, synchronization, cache and lifecycle costs;
- the shortest remaining path to full-model and task acceptance.

Architecture compatibility and official code justify consideration, not a
high expected gain. Missing local opportunity stays unresolved. Use a bounded
diagnostic to decide it; do not reject a paper just because the evidence is absent.
Reuse upstream and author implementations where appropriate. Necessary algorithm
ports may need scoped operators, ABI/layout or lifecycle adaptations.

## Benefit and control conditions

Kernel-time sums are diagnostic aggregates, not a critical-path fraction.
Prefill solve speedups do not imply recurrent decode speedups. Batch enlargement,
MTP/speculation, offload or specialized workload gains do not establish a
same-concurrency fixed1024 improvement when those conditions are out of scope.

For a proved removable critical-path fraction p and local speedup s, an idealized
upper bound is 1/(1-p+p/s). A 10% speedup needs p*(1-1/s)>=1-1/1.1 before new
overhead. Apply only with justified critical-path measurements; overlap and
serving throughput may invalidate the simple bound. No fixed12% universal gate.
Count whole-model throughput and separately report TTFT/TPOT.

Low-bit storage is distinct from arithmetic support. Packed INT2 storage can
reduce reads while unpack/dequantize and floating computation add cost. Inspect
the actual fused or split path against the production native operator. Do not
claim INT2 compute acceleration from two-bit codes or capacity savings from a
layout that retains an uncharged full-sized second cache.

## Portfolio choices

Rank by measured opportunity, task-quality risk, source/port readiness, remaining
integration cost and deadline slack. Publication year alone proves neither value
nor obsolescence. Prior work invested is not a reason to continue.

Two methods sharing the same unsupported packed backend, graph binding or
precision risk are correlated fallbacks; prepare a genuinely different route
when available. Historical HYPIC is a migration example, not this campaign's
new accepted result. Keep verified subtarget gains available for measured
composition; require D/A/B/A+B interaction and final-quality evidence.

After a failure choose the next node from causal evidence: repair a proved code
defect, obtain discriminating evidence for an unknown cause, or close a valid
measured configuration without extrapolating to all implementations/environments.
Do not grant a paper PASS from a different algorithm's substrate.

## Rehearsal and source proof lessons

Software/fault-injection coverage can expose preparation defects but does not
satisfy NPU, whole-model, performance or task gates. Test the actual aggregate
cold entry and real producer-to-consumer contract; helper mocks may miss schema
fields or exact interpreter/import ordering.

A cache file, symbol name or byte string is not proof that a process loaded the
candidate kernel. Bind registration, actual matching object, generated source,
returned binary and actual loaded module/maps. Persist partial diagnostic
evidence on exceptions, with a separate status from complete numerical PASS.

A no-device tokenizer dependency can import genuine CPU Torch/Triton. Distinguish
module/class definition from lazy device activation using source-bound behavior,
FD/library state and actual target execution. Do not fake packages to pass
imports. A guard can itself be wrong; retain its failed run and repair the
contract using a discriminating positive/negative case.

When an immutable dependency supplies several return values/configs, test the
actual execution configuration, not only source-read success. Reuse exact valid
prerequisite outputs and preserve the original failed parent.

## Quality and verification

Implementation agreement with an independent quantized reference establishes
port correctness, not dense-model task accuracy. Compare the final same model
and generation policy on current authorized tasks, smoke then full; report
percentage points and relative loss. The user's task1% allowance never relaxes
intermediate tensor/state tolerances.

Keep new deadlines explicit; never silently edit old sources or reset historical
clocks. An output claim must match actual stage/command/source/run identity.
Validate changed skill links and the repository skill tree, then checkpoint the
coherent stage. Specific evidence, scope and current queue belong in workstream
records, not repeated copies in several skills.
