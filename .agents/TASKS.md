# 昇腾推理任务台账

本表保留该工作区已知的长期目标、未完成事项和已关闭分支。状态取自 2026-12-20 本轮现场与历史回执。进入新会话先核对 [交接](HANDOFF.md) 和最新回执，运行中标记须与同一作业的进程、启动标识或调度记录相符。台账不授予设备使用权。

| ID | 任务 | 状态 | 最新证据或暂停原因 | 下一步和恢复条件 |
|---|---|---|---|---|
| TARGET | 两档整模无损加速 | 进行中 | [本周目标](INFERENCE_GOAL.md) 2026-12-18 至 2026-12-20（北京时间周日结束），Qwen3.8-27B，vLLM-Ascend 0.30.0 原生 MTP1 | 各自做三轮正式配对，各自吞吐至少提升 30% 且精度无损。15% 仅为精度评测启动条件 |
| Q32 | 32K 输入、512 输出、BS32 | 三片直传加混合 GDN 直写单轮 +9.76%，未达标 | [原生 A](../projects/qwen36-paper-portfolio/tools/q38_monthly_20261218/README.md) 132.28 → [两片 + ALT](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/ALT.md) 139.12 → [三片 + ALT](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/MIXED21.md) 139.36 → [残差直传](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/INVARIANCE22.md) 142.84 → 直传加直写 145.20 token/s | 直传输入和原生同输入重算各 51,408 项通过，合并 13,440 项通过，组合自由计时 22/32，复用原生实到顺序独立生成 32/32、全部 16,384 个输出位置一致。独立原生重跑 20/32，预连 19/32，两片共同入队 32/32。[本轮复核](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER23.md)中，TASO 拆分 80,640 项逐位通过，单轮 144.83（+9.49%），较上轮 −0.25%，自由计时 25/32，不扩大。保留上轮组合，到 +30% 还需节省 17.568 秒。正式配对 0/3，下游精度未测 |
| Q64 | 64K 输入、512 输出、BS32 | 带保护三片直传加混合 GDN 直写单轮 +11.06%，未达标 | [原生 A](../projects/sparse-prefix-ascend/APC_HEADROOM_030.md) 37.82 → [两片 + ALT](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/ALT.md) 40.04 → [三片 + ALT](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/MIXED21.md) 40.75 → 直传 41.18 → 直传加直写 41.98 → [本轮复核](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER23.md)带保护 42.00 token/s | 组合投影实际输入和原生重算各 204,120 项通过，直写 53,184 次通过。组合自由计时 5/32，18+896 行未覆盖，组合按原生实际入队顺序独立生成 32/32、首步 logits 32/32。独立原生重跑 4/32，[两片及三片共同入队均 32/32](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/INVARIANCE22.md)。原三片按对侧首次出现顺序生成，双向均 32/32 全等。新保护版直写 54,528 次核验，投影边界 206,388 项通过。两种未知形状在同序复验中共回退 384 次，32/32、全部 16,384 个输出事件与首层 408 处均相同。自由计时 3/32，原判保留。到 +30% 还需节省 56.824 秒。正式配对 0/3，下游精度未测 |
| H-LONG | HYPIC 自动前缀长回答 | 八路固定成员通过 | [自然到达复核](../projects/hypic-paper-ascend-20261209/reports/HYPIC_FREE_030.md) 在线分离预填充及放行后重排行，两轮跨服务 15912/15912，A/A、B/B 各 8/8 | 双臂都改了执行条件。尚须验证不同成员、错峰及部署栈，保留无改动 A 对照 |
| H-WHEEL | 独立安装和多前缀 | 试验版 | [安装与约束](../projects/hypic-paper-ascend-20261209/HYPIC_AUTO_QUICKSTART.md) dev4 保留显式原生切块设置 | 独立 wheel 不安装诊断调度器，尚须处理部署基线 MTP1 与 APC 共存 |
| H-PAPER | 论文与参考报告复现 | 部分完成 | [共享前缀三轮](../projects/hypic-paper-ascend-20261209/reports/HYPIC_AUTOMATIC_PREFIX_030.md) 热前缀 +38.06%，完整序列 45/120 | 单独保留跨位置、非连续片段和边界修复问题，不能拿热前缀的吞吐代表完整论文或无损 |
| H-DEPLOY | HYPIC 原生 MTP1 与 APC 对照 | 有序通过，自由未过 | [混合批实测](../projects/qwen36-paper-portfolio/tools/mixed_q38_20261218/README.md) 同时放行计量仅 20/32 全等，首差 12 条均在纯解码且槽位变化。与有序组相同的 7 次 BA 整帧回退 | Q32 前缀外无跨样本 32-token 连续重复。保留自由调度问题，只在可复用工作量或新因果证据充分时重开 |
| MIXED | 混合批 Attention 与 GDN | 组件通过，整模未过 | [工程对照](../projects/qwen36-paper-portfolio/tools/mixed_q38_20261218/README.md) FIA v2 顺序反转，停止。GDN 固定布局局部耗时降低 10.19%，单独有序 34/34，同时放行计量 21/32，吞吐单轮 +1.11% | [叠加两片 ALT](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/MIXED21.md) 15,552 次逐位通过，跨服务计时 21/32，较 ALT 单轮低 0.30%，暂停扩大。[VTC 混合输出](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/INVARIANCE22.md)首版未命中，修订后 13,440 次全部通过，自由核验 20/32，单加直写 +9.21%，叠加直传 +9.76%。64K 组合 +11.01%，第 302 步新增 18+896 行，原判保留。25 种验证布局的保护模块已绑定，[本轮复核](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER23.md)未覆盖直写为零。32K 连续拆分未带来净收益。先追同分块异排位的 16 个首层 O 输入差异 |
| HA-NPU | GDN 布局动态规划 | §6 局部验证 | [布局规划](../projects/qwen36-paper-portfolio/tools/ha_npu_20261218/README.md) 37 个留出样本比固定布局慢 2.33% | 只按留出和固定布局对照判断增量，未实现完整片上融合 |
| TW | TokenWeave 双流流水 | 轻量版单轮 +3.46% 和 +3.70%，叠加 ALT 后 +5.17% 和 +5.87% | [双流与行排位实验](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/MEMORY.md) 降低预留和投影峰值，原生同一行跨区移动也会在 all-reduce 出现位差 | [ALT](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/ALT.md) 实跑 62 条内部残差连接。[三片、掩码与自由调度](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/MIXED21.md) 32K 预填充省 1.52 秒，纯解码多用 1.41 秒。原生返回首差的分差漂移提前至前 3 个 token，查预填充末尾。64K 三片较两片混合步合计少 7.79 秒。零命中自由首差 request-23，另两条首发 logits 相同但解码分歧。strict 原位不等，保留 true。原生四秩 BF16 归约树在 31 组留存排位预测全同，新增 7,312 行反例，K=64 公式在四个新宽度 8/8 通过。[本轮复核](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER23.md)两次原生换序同样出现 29 处归约首变和 288 处上游位差。真实候选的 345 个切分采样均保留分区签名。扩大前两片仅 1/4 形状符合下一轮留出条件，维持原切点。[省去残差拼接](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/INVARIANCE22.md)四帧 48/48 对更快，32K 整模比三片少 2.87 秒，纯解码波动占 1.59 秒。合并 Q、跨流恢复、权重预取未提速。另查[可叠加项](../projects/qwen36-paper-portfolio/TOKENWEAVE_COMPLEMENTS.md) |
| SPC | Sparse Prefix Caching 多深度选点 | 已完成离线筛选 | [既有离线回放](../projects/sparse-prefix-ascend/ALIGNED_030.md) 依赖顺序。[目标输入核算](../projects/sparse-prefix-ascend/APC_HEADROOM_030.md) Q32 上在原生 APC 后最多多省 1.54% 预填充行 | 不单独启动此配置三轮测速。保留真实多前缀负载的选点研究 |
| PPAS | P-PAS 压力下的预填充预算 | 本参数停止扩测 | [原生图与单插件单轮](../projects/qwen36-paper-portfolio/tools/q38_monthly_20261218/README.md) 在原生 MTP1 与 APC 上，吞吐 132.28 → 129.21，计量 25/32 完全一致 | 混合批从 70 增至 117 步，未减少总输入行。改测混合步实际成本，保持原生图 A |
| BOLE | BOLE 递推替代与动态调度 | 待恢复 | [接管和失败记录](workstreams/qwen36-damp-ascend-20261006/YYP_REPLAY_20261213.md) 曾有数值拒绝与部分接管 | 新实现先查同输入下真实替代比例、连续状态和设备耗时。保持原门槛，混合预填充走原生，复用已证实的 A |
| DELTA | DeltaLog 独立数值路径 | 等待新实现 | [N16 下界](workstreams/qwen36-damp-ascend-20261006/YYP_REPLAY_20261213.md) 0.00307437 超过 0.00303 | 仅在累积或状态实现有实质变化后比较第一处分歧。保持原返回类型和参考判据 |
| BD | BOLE 与 DeltaLog 联合接管 | 待恢复 | [逐版本复核](workstreams/qwen36-damp-ascend-20261006/YYP_REPLAY_20261213.md) 旧轻量版第 490 个 token 与其他版本失败分列 | 按具体版本定位首个分歧状态，严格版作正对照。通过长程且有增量空间再做配对 |
| GDN | 独立 GDN 图回放 | 已归档 | [独立结果](../projects/gdn-layer-replay-ascend-20261217/README.md) 三轮吞吐中位 +10.43%，未达到 15% | 有新的性能假设再恢复，单独记录，不归到 HYPIC |
| CARDS | yyp 资源轮转与跨会话协调 | 持续约束 | [调度入口](workstreams/qwen36-damp-ascend-20261006/yyp-device-admission/main_admit.py) 其他会话的算子优化独立负责 | 每次重新核对授权、时间与物理卡 2–5。共享组锁与物理卡锁，TP4 互斥轮转。结束释放，保留外部作业 |
| SKILL | 维护者技能与验证交接 | 持续约束 | [维护者规则](../AGENTS.md) 代码、报告和证据路径分开 | 每阶段更新成功和失败经验、当前版本、回执和下一步，验证后推送。原始张量、密钥和私有材料留原机 |
| BOLE-TIMER | 旧 BOLE 窗口到期提醒 | 已取消 | 用户已要求删除，历史卡片曾显示已删除 | 不从旧任务或旧窗口恢复定时器 |

## 接续约定

1. 新目标新增一行。变更只更新关联行，保留上轮失败和已关闭分支。只有明确取消才标取消。遇到插问先答，再接回仍在做的工作。
2. 准备、已排队、运行中、暂停、结束待验收、验收通过分开。只有实时句柄和进程能证明当前在跑。超时先按句柄查终态，不重复提交。
3. 每次阶段切换、提交或接续时检查所有未完成行有没有下一步。可并行的离线工作先开展。暂停原因解除就恢复，资源冲突时说明排队顺序。更新表格后运行 `python3 -B scripts/check-task-ledger.py`。
4. 新写算子时先按用户指定检查 `kernel-target-driven-rsi` 是否可用。不同论文和独立通用优化逐项计量。已有基线只在输入、栈、运行参数、负载、采样与计时口径一致且证据可核时复用。
