# Graph 路径 HYPIC 实验报告（2026-12-15 至 12-16，ch910 TP4）

窗口：2026-12-15T07:41Z 至 2026-12-17T07:41Z，物理 NPU 2-5 独占。续跑根：
/home/chicaihong/ascend/qwen36-resume.61jWrLqC/execution-20261202T131927Z/continuation-48h-20261215T074500Z

## 1. 结论先行

- 性能门通过：论文独立实现的 HYPIC 在 decode graph 路径上，三对交替配对吞吐 +35.18 / +35.21 / +35.00%，均值 +35.13%（eager 路径此前为 +13.07%）。历史样例 +36.07% 在本机复现到 0.9pp 以内。
- 质量门（冻结 GSM8K 两臂，C16）按既定规则判 gate_fail：Δ -0.379pp，95% CI 下界 -1.004pp（门槛 -1.0pp）。负结果原样保留，未改判。
- 该门的噪声底已量化：同配置两次纯 graph 运行相差 -0.531pp（CI 不含 0），19 道翻转题贡献了全部变化；该门里插件零命中，不测 HYPIC 的计算路径。
- 真正命中路径的 task-quality（全量 1319，每 case 必命中，同 server 内逐题配对）：candidate 94.69% vs native 94.24%，Δ +0.455pp，CI [-0.313, +1.223]。
- 历史对齐：async 调度（历史服务条件）三对 +37.93 / +38.33 / +37.85%，均值 +38.03%，candidate 绝对吞吐约 164 tok/s；基线关 APC（历史控制器条件）为负结果，见第 6 节。

## 2. 性能门：三对交替（no-async，APC 开，graph）

目录 hypic-native-decode-graph-three-pairs-g1.Xc1q7Qi4（12:31:33Z 至 13:06:37Z，exit 0）。
summary sha256 69bde773816ee8de4b829115c4ccb1781ecb823ed12173139895c668c0206ed6；native-graph-replay-proof verified，四 rank 均有 hypic 与 native 两类回放回执。

| 对 | native tok/s | TTFT ms | TPOT ms | candidate tok/s | TTFT ms | TPOT ms | Δ 吞吐 | Δ TTFT | Δ TPOT |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 111.39 | 26966 | 107.6 | 150.58 | 13912 | 83.1 | +35.18% | -48.4% | -22.8% |
| 1 | 111.28 | 26992 | 107.8 | 150.48 | 15141 | 81.8 | +35.21% | -43.9% | -24.1% |
| 2 | 110.93 | 29432 | 104.9 | 150.12 | 14710 | 82.3 | +35.00% | -50.0% | -21.6% |

p95 e2e 198.4 / 198.6 / 193.5 s 降至 132.0 / 129.1 / 128.9 s。每对 candidate_activation verified，正确性绑定资格轮 hypic-native-decode-graph-qual-v1.es9VQdrV（40x1024，readback 开，10240 行逐层回执，receipt 308be6d984709bc443da2a69f6d7b3a157b3a27c6ede8887cc7fe36c9968974e）。

对照：eager 已验收 +13.07%；历史样例 +36.07%；归因投影 +22.5%（乐观 +24.5%）。超出投影的原因是 TPOT delta 实测 -22.8%，而投影沿用了 eager 的 -9.7%：HYPIC 省掉每请求 16376 行正文 prefill 后，decode 被 prefill 混批卡住的次数同步减少。

## 3. 图路径如何被打通（根因链与家族链）

1. 钉值闸：smoke-v1（exit 1）插件拒绝 "mismatched Ascend source for runner"。driver 钉的是修复前的 model_runner_v1.py（94d75dbe...），runtime 已含验证过的一行 _use_aclgraph 修复（68c22784...）。反向还原证明：把被删的那一行塞回临时副本，哈希精确回到钉值（备份 .bak-fix 同值）。证据 pin-rebase-proof-20261215/。
2. 家族链（旧目录未改动，均为拷贝）：v2（launcher 26254dea...）→ v2.1（仅重钉 runner，launcher 3d16eb74...，插件 source_sha256 3a86214a... 不变）→ v2p2（frame() 感知 padding，插件 source_sha256 dae86ca2...，vllm_hypic_batch.py bb9de4f1...）。记录见 graph-family-provenance-20261215.json。checkpoint 里记的 source 729d43c0 与实测不符，以实测 3a86214a 为准。
3. 账本根因：纯 decode 图回放步骤里 runner 把行补到 capture 尺寸，vllm-ascend 为 FIA TND 约束往 query_start_loc 插入 dummy 请求，GDN 元数据 num_decodes=16 而 schedule 只有 12 个请求。插件只要处于 pending（命中到首个 decode 的 handoff 窗口）就会对这些步骤调用 frame()，不变量 "num_decodes <= count" 必然失败。四 rank 同时抛同一 ValueError；diag-v2（v2p3diag 家族，逐帧 trace + 失败前落盘）给出数字。修复：账本按真实行建立（size == attention.num_actual_tokens，padded 步 num_decodes=size），张量形状仍按 padded count 校验。
4. 修复验证：fix-v1（20x128）exit 0；qual-v1（40x1024，readback）exit 0；随后三对计时。三个失败证据目录原样保留：smoke-v1、smoke-v2、diag-v1（另一个不变量 indices 不稠密，发生在候选臂首个请求，未再复现，保留为待解释项）。

## 4. GSM8K 两臂门与噪声底

门（quality_gate_graph_result.json，sha b27b29ce8088dde546a5084a18a255d1415c2cb95d4b8cfa5ef3294b764fa228）：native 96.361%（1271/1319），candidate 95.982%（1266/1319），Δ -0.379pp，CI [-1.004, +0.246]，McNemar p=0.36，verdict gate_fail。CI 公式与 12-14 两次门记录逐位复现一致。

噪声底（quality_noise_floor_graph_20261215.json，sha eac6878c165a2f4533e05f0874d48c61f2db99cad9fdda8edaa648186ebed3f7）：
- native 与 native2（同配置纯 graph，两次运行）：96.361% vs 95.830%，Δ -0.531pp，CI [-0.911, -0.151]，394/1319 条回复文本不同。
- candidate 对 native2：Δ +0.152pp，CI [-0.255, +0.559]。
- 三次运行只有 19 道题在翻转（模式 100/001/011/110 = 9/5/2/3），所有差异都来自它们。
- 候选臂 workers/ 目录无任何 hit/warm/rank 回执：插件加载但空转，计算路径与基线相同。

解读：该门测到的差异在协议固有噪声之内。这是解释，不是改判；门的处置需要维护者决定（第 8 节）。

## 5. 命中路径的 task-quality（全量）

目录 hypic-task-quality-graph-full-v1.KmvFvzuo（06:46Z 至 08:39Z，exit 0）。
清单 task_manifest_gsm8k_full_1024.json（1319 case，sha 1cfa08f5...）；协议 sha 47c20343...；source dae86ca2...。
native 1243/1319 = 94.238%，candidate 1249/1319 = 94.693%，Δ +0.455pp，CI [-0.313, +1.223]，不一致对 17 vs 11，p=0.34；338688 行回执；activation verified。
每 case 先 warm 再发 candidate，HYPIC 必然命中；两臂文本仅 264/1319 条相同，答案基本一致。结论：热路径的近似复算没有损害任务准确率（点估计为正）。结果文件 task_quality_graph_result.json（sha dbf48232da5e7c29634ad30ad598d9a23435068797b9c7c85160e288b2b64c66）。
注意：这是 prepared task 协议（v012 提示、gsm8k-marker scorer），准确率水平与 GSM8K 历史协议不可直接比较，只用于同 server 内两臂配对。

## 6. 历史对齐实验（协议变体，不是重跑）

- async 调度（历史服务条件，v2p2-async 家族，launcher 823834bf...）：资格轮 exit 0 verified；三对 +37.93 / +38.33 / +37.85%，均值 +38.03%，native 118.6 tok/s（TPOT 96-98ms），candidate 约 164 tok/s（TPOT 74-75ms），TTFT -47.7% 至 -49.2%，p95 e2e 186s 降至 121s。summary sha 9d736221c8267919f1aca7d55cb28b1cc179b326b93db3077cad6407f972ed2a。
- 基线关 APC（历史控制器条件，v2p2-apcoff2 家族）：负结果。30000 预算下只有 20/40 命中（首块边界随批内 decode 数漂移，切进片段），34816 预算下 32/40。verify_activation 报 missing receipt，资格轮 exit 1，三对未能开始。当前实现的命中资格依赖分块组成，在无原生前缀缓存的 32K 负载下无法让全部请求命中；要复现该条件需要插件侧新的工作，未在本轮继续。另有 driver 侧两处协议问题已修：/reset_prefix_cache 在 APC 关时不存在（404），screen 协议要求两臂都有前缀命中。
- 历史样例本身（Hypic v0.8.5 / Qwen3.5-27B / TP2 / 910C）无法在本机原样重放：代码与环境主机不可达，模型与硬件不同。

## 7. 对照表

| | 历史样例 | eager（已验收） | graph（本轮） | graph + async（对齐臂） |
|---|---|---|---|---|
| 吞吐 Δ | +36.07% | +13.07% | +35.13% | +38.03% |
| native TPOT | 89.9ms | 265ms | 107.6ms | 96-98ms |
| candidate TPOT | - | 239ms | 83.1ms | 74-75ms |
| TTFT Δ | -46.6% | -48% | -48.4% | -48% |

## 8. 需要维护者决定：GSM8K 两臂门的处置

规则未放宽，三个合规选项：
A. 维持 gate_fail：graph 家族记为性能达标、GSM8K 门未过（噪声底 0.53pp 大于效应），实验验收停留在 eager 的 +13.07%。
B. 并发 1 的确定性批重测（两臂同序同批形状），全量约 10-12 小时，结果可直接归因。
C. 以同 server 内配对的 task-quality 作为热路径质量裁决依据，把 C16 两臂门记为不具区分力；这是协议变更，需维护者认可。

## 9. 证据索引（均在续跑根下）

- pin-rebase-proof-20261215/、graph-family-provenance-20261215.json
- hypic-native-decode-graph-smoke-v1.o2mqZ2kX（exit 1，钉值拒绝）
- hypic-native-decode-graph-smoke-v2.7vixWXJx（exit 1，账本不变量，40x1024）
- hypic-native-decode-graph-diag-v1.ZwY1hngh（exit 1，indices 不稠密）
- hypic-native-decode-graph-diag-v2.9mlloGkv（exit 1，根因落盘）
- hypic-native-decode-graph-fix-v1.XXEFPz71、hypic-native-decode-graph-qual-v1.es9VQdrV（exit 0）
- hypic-native-decode-graph-three-pairs-g1.Xc1q7Qi4（exit 0，+35.13%）
- hypic-qc-gsm8k-graph-full-cand-v1.WRuagRD0、-native-v1.gQZeKs1R、-native2-v1.DOK0hKCh（exit 0）
- hypic-task-quality-graph-full-v1.KmvFvzuo（exit 0）
- hypic-graph-apcoff-qual-v1.soGthz0v（404）、-v2.4LuWhmtK（20/40）、-v3.N7PajFNd（32/40）、hypic-graph-apcoff-three-pairs-v1.s7yaLfBW（均 exit 1，负结果）
- hypic-graph-async-qual-v1.CyvJOW8w（exit 0）、hypic-graph-async-three-pairs-v1.orDrlR2X（exit 0，+38.03%）

经验已沉淀：.agents/skills/ascend-inference-tuning-loop/references/long-running-matched-ab-campaign.md、paper-to-ascend/references/real-world-lessons-20261209.md。

## 10. Option B retest (concurrency 1, 2026-12-16)

Pre-registered deterministic retest of the frozen GSM8K two-arm gate: same data, evaluator,
seed and verdict rule; only concurrency changed 16 -> 1 so both arms see identical batch
shapes. cand 15:50:24Z exit 0, native 20:41:26Z exit 0, both inside the 48h window.

Result (quality_gate_graph_c1_result.json): both arms 1268/1319 = 96.1334%;
1319/1319 responses byte-identical (response_sha256 match); co=no=0,
delta = 0.0000pp, CI [0.0000, 0.0000], McNemar p = 1.0 -> verdict gate_pass.

Plugin engagement: zero hit/warm receipts in the candidate arm (worker files empty,
replay receipts native-role startup proof only) -- same signature as the C16 gate.
The bit-identical outcome reflects the identical compute path plus C=1 determinism.
Hot-path quality evidence remains the paired task-quality run (+0.455pp).

Reading: combined with the C16 noise floor (-0.531pp between two same-config native
runs), the C16 gate_fail is attributable to batch-composition noise; at C1 the gate
passes exactly. Gate disposition options A/B/C are now resolved toward B's evidence;
the accepted-state decision remains with the maintainer.

## 11. Formal acceptance (2026-12-17)

Maintainer confirmed acceptance of the decode-graph family (v2p2). YAML stage flipped to
graph_family_accepted, decision graph_family_accepted_both_gates_positive_20261217.
Basis: performance gate +35.13% (no-async) / +38.03% (async alignment), deterministic
quality gate gate_pass (1319/1319 byte-identical, delta 0.0pp, CI [0,0]), hot-path
task-quality +0.455pp. The C16 gate_fail record and all negative results are retained
unchanged with noise attribution. Exclusive window extended to 2026-12-24T09:03Z
(continuation-7d-20261217T090302Z).

## 11. Formal acceptance (2026-12-17)

Maintainer confirmed acceptance of the decode-graph family (v2p2). YAML stage flipped to
graph_family_accepted, decision graph_family_accepted_both_gates_positive_20261217.
Basis: performance gate +35.13% (no-async) / +38.03% (async alignment), deterministic
quality gate gate_pass (1319/1319 byte-identical, delta 0.0pp, CI [0,0]), hot-path
task-quality +0.455pp. The C16 gate_fail record and all negative results are retained
unchanged with noise attribution. Exclusive window extended to 2026-12-24T09:03Z
(continuation-7d-20261217T090302Z).

## 11. Formal acceptance (2026-12-17)

Maintainer confirmed acceptance of the decode-graph family (v2p2). YAML stage flipped to
graph_family_accepted, decision graph_family_accepted_both_gates_positive_20261217.
Basis: performance gate +35.13% (no-async) / +38.03% (async alignment), deterministic
quality gate gate_pass (1319/1319 byte-identical, delta 0.0pp, CI [0,0]), hot-path
task-quality +0.455pp. The C16 gate_fail record and all negative results are retained
unchanged with noise attribution. Exclusive window extended to 2026-12-24T09:03Z
(continuation-7d-20261217T090302Z).

## 11. Formal acceptance (2026-12-17)

Maintainer confirmed acceptance of the decode-graph family (v2p2). YAML stage flipped to
graph_family_accepted, decision graph_family_accepted_both_gates_positive_20261217.
Basis: performance gate +35.13% (no-async) / +38.03% (async alignment), deterministic
quality gate gate_pass (1319/1319 byte-identical, delta 0.0pp, CI [0,0]), hot-path
task-quality +0.455pp. The C16 gate_fail record and all negative results are retained
unchanged with noise attribution. Exclusive window extended to 2026-12-24T09:03Z
(continuation-7d-20261217T090302Z).

## 11. Formal acceptance (2026-12-17)

Maintainer confirmed acceptance of the decode-graph family (v2p2). YAML stage flipped to
graph_family_accepted, decision graph_family_accepted_both_gates_positive_20261217.
Basis: performance gate +35.13% (no-async) / +38.03% (async alignment), deterministic
quality gate gate_pass (1319/1319 byte-identical, delta 0.0pp, CI [0,0]), hot-path
task-quality +0.455pp. The C16 gate_fail record and all negative results are retained
unchanged with noise attribution. Exclusive window extended to 2026-12-24T09:03Z
(continuation-7d-20261217T090302Z).

## 11. Formal acceptance (2026-12-17)

Maintainer confirmed acceptance of the decode-graph family (v2p2). YAML stage flipped to
graph_family_accepted, decision graph_family_accepted_both_gates_positive_20261217.
Basis: performance gate +35.13% (no-async) / +38.03% (async alignment), deterministic
quality gate gate_pass (1319/1319 byte-identical, delta 0.0pp, CI [0,0]), hot-path
task-quality +0.455pp. The C16 gate_fail record and all negative results are retained
unchanged with noise attribution. Exclusive window extended to 2026-12-24T09:03Z
(continuation-7d-20261217T090302Z).
