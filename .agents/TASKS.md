# 昇腾推理任务台账

本表保留该工作区已知的长期目标、未完成事项和已关闭分支。状态取自 2026-12-18 本轮现场与历史回执。进入新会话先核对 [交接](HANDOFF.md) 和最新回执，运行中标记须与同一作业的进程、启动标识或调度记录相符。台账不授予设备使用权。

| ID | 任务 | 状态 | 最新证据或暂停原因 | 下一步和恢复条件 |
|---|---|---|---|---|
| TARGET | 推理无损加速 | 进行中 | [基线与准入](skills/paper-to-ascend/references/independent-plugin-and-reuse.md) 按实际部署条件核算增量 | 先过长程，再做三轮正式配对，报告每轮吞吐、TTFT、TPOT、E2E 和中位数。对应路线吞吐达到 15% 再测任务精度 |
| H-LONG | HYPIC 自动前缀长回答 | 进行中 | [旧挑战](../projects/hypic-paper-ascend-20261209/reports/HYPIC_AUTOMATIC_QUALITY_030.md) 0/8 逐条完全相同。独立原生 16K 分块已解释题 30 第三个 token | 对照同调度原生逐项复核单请求与八路并发，独立列出自由调度结果 |
| H-WHEEL | 独立安装和多前缀 | 进行中 | [安装与约束](../projects/hypic-paper-ascend-20261209/HYPIC_AUTO_QUICKSTART.md) 旧版支持自动双槽和单开关 | 修复预算碎片造成的阻塞，按最终 wheel 摘要绑定设备验证。保留关闭开关的原生路径 |
| H-PAPER | 论文与参考报告复现 | 部分完成 | [共享前缀三轮](../projects/hypic-paper-ascend-20261209/reports/HYPIC_AUTOMATIC_PREFIX_030.md) 热前缀 +38.06%，完整序列 45/120 | 单独保留跨位置、非连续片段和边界修复问题，不能拿热前缀的吞吐代表完整论文或无损 |
| H-DEPLOY | HYPIC 原生 MTP1 与 APC 对照 | 待恢复 | [同顺序复验](../projects/hypic-paper-ascend-20261209/reports/HYPIC_BS32_ORDER_AND_BUDGET.md) 旧路径可复用空间不足 | 找到扣除原生 APC 后仍有增量的实现，再按 32K/512、BS32 同时放行协议验证。禁止用无 MTP 的实验替代 |
| SPC | Sparse Prefix Caching 多深度选点 | 暂停测速 | [真机首测](../projects/sparse-prefix-ascend/SPC_030.md) 34/34 短请求完全一致，学习策略在留出题少复用 768 个 token | 先用独立请求顺序比较相同字节预算下的在线选点、强固定策略和重建成本，出现净机会再上卡 |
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
