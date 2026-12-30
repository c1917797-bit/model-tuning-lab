# 昇腾推理任务台账

两档最终目标为 Qwen3.8-27B BF16、vLLM 与 vLLM-Ascend 0.30.0、TP4 原生 PC+MTP3，仅 B 加载独立插件。Q32、Q64 分别为 32K、64K 输入，固定输出 512，BS32 同时放行。两档各三轮正式配对，整模输出吞吐增益中位数要求 32K ≥10%、64K ≥15%。每档 LongBench v2 全量 503 题与达长子集分别比较答对数。A 为原生答对数，B 为插件答对数。两组均要求 A > 0，精度相对损失 (A−B)/A < 1%，按整数 100*(A−B) < A 判定。同时报告 B ≥ A 是否成立，争取逐题零回退。两档共用一个独立 monkeypatch wheel，全部通过后交付一份含两组完整命令的 HTML 报告。

保留原数值与状态门槛，分别报告同调度原生逐项重算、自由调度逐 token 差异、逐题回退、实际缓存和算法命中。MTP1 旧成绩按原协议留档，不纳入本轮。详见[两档验收表](INFERENCE_GOAL.md#两档分别验收)和[共同协议](INFERENCE_GOAL.md#共同协议)。

## 本轮工作

| ID | 任务 | 状态 | 最新证据或暂停原因 | 下一步和恢复条件 |
|---|---|---|---|---|
| TARGET | 两档整模加速与任务精度 | 0.3.1rc1 待验收 | [当前版本和证据](../projects/qwen36-paper-portfolio/README.md) | 两档最终目标为 Qwen3.8-27B BF16、vLLM 与 vLLM-Ascend 0.30.0、TP4 原生 PC+MTP3，仅 B 加载独立插件。Q32、Q64 分别为 32K、64K 输入，固定输出 512，BS32 同时放行。两档各三轮正式配对，整模输出吞吐增益中位数要求 32K ≥10%、64K ≥15%。每档 LongBench v2 全量 503 题与达长子集分别比较答对数。A 为原生答对数，B 为插件答对数。两组均要求 A > 0，精度相对损失 (A−B)/A < 1%，按整数 100*(A−B) < A 判定。同时报告 B ≥ A 是否成立，争取逐题零回退。两档共用一个独立 monkeypatch wheel，全部通过后交付一份含两组完整命令的 HTML 报告。 |
| Q32 | 32K 输入、512 输出、BS32 | mixed439 数值和三轮性能通过，+19.24% | [等容量和固定发送顺序复验](HANDOFF.md#3-recent-progress) | 按原始 0shot.txt 复核 503 题和 392 道达长题，128 题诊断已完成，旧版失分未稳定重现 |
| Q64 | 64K 输入、512 输出、BS32 | mixed439 三轮 +14.56%，低于 15% | [四卡数值与状态验证](HANDOFF.md#3-recent-progress) | zone515 先补 7202 行特定状态组合，再按原始 0shot.txt 复核 503 题和 321 道达长题。索引复用版单独计时 +14.92%，未过 |
| TW | TokenWeave、ALT 与 VTC | 0.3.1rc1 验证中 | [插件入口](../projects/qwen36-paper-portfolio/candidates/q38_weave/0.3.1rc1/plugin/src/q38_weave/__init__.py) · [历次单轮与限制](history/20261229/TASKS.md) | 仅按两档实际接管、整模配对及开源长上下文评测作结论 |
| CARDS | yyp 资源轮转与跨会话协调 | 持续约束 | [调度入口](workstreams/qwen36-damp-ascend-20261006/yyp-device-admission/main_admit.py) 其他会话的算子优化独立负责 | 每次重新核对授权、时间与物理卡 2–5。共享组锁与物理卡锁，TP4 互斥轮转。结束释放，保留外部作业 |
| SKILL | 维护者技能与验证交接 | 持续约束 | [维护者规则](../AGENTS.md) 代码、报告和证据路径分开 | 每阶段更新成功和失败经验、当前版本、回执和下一步，验证后推送。原始张量、密钥和私有材料留原机 |

## 其他工作与关闭项

下表保留恢复条件，不自动进入本轮设备队列。[以往任务记录](history/20261229/TASKS.md)

<details>
<summary>展开 13 项论文探索、独立实验和已关闭事项</summary>

| ID | 任务 | 状态 | 最新证据或暂停原因 | 下一步和恢复条件 |
|---|---|---|---|---|
| H-LONG | HYPIC 自动前缀长回答 | 八路固定成员通过 | [自然到达复核](../projects/hypic-paper-ascend-20261209/reports/HYPIC_FREE_030.md) 在线分离预填充及放行后重排行，两轮跨服务 15912/15912，A/A、B/B 各 8/8 | 双臂都改了执行条件。尚须验证不同成员、错峰及部署栈，保留无改动 A 对照 |
| H-WHEEL | 独立安装和多前缀 | 试验版 | [安装与约束](../projects/hypic-paper-ascend-20261209/HYPIC_AUTO_QUICKSTART.md) dev4 保留显式原生切块设置 | 独立 wheel 不安装诊断调度器，尚须处理部署基线 MTP1 与 APC 共存 |
| H-PAPER | 论文与参考报告复现 | 部分完成 | [共享前缀三轮](../projects/hypic-paper-ascend-20261209/reports/HYPIC_AUTOMATIC_PREFIX_030.md) 热前缀 +38.06%，完整序列 45/120 | 单独保留跨位置、非连续片段和边界修复问题，不能拿热前缀的吞吐代表完整论文或无损 |
| H-DEPLOY | HYPIC 原生 MTP1 与 APC 对照 | 有序通过，自由未过 | [混合批实测](../projects/qwen36-paper-portfolio/tools/mixed_q38_20261218/README.md) 同时放行计量仅 20/32 全等，首差 12 条均在纯解码且槽位变化。与有序组相同的 7 次 BA 整帧回退 | Q32 前缀外无跨样本 32-token 连续重复。保留自由调度问题，只在可复用工作量或新因果证据充分时重开 |
| MIXED | 混合批 Attention 与 GDN | 组件通过，整模未过 | [工程对照](../projects/qwen36-paper-portfolio/tools/mixed_q38_20261218/README.md) FIA v2 顺序反转，停止。GDN 固定布局局部耗时降低 10.19%，单独有序 34/34，同时放行计量 21/32，吞吐单轮 +1.11% | [叠加两片 ALT](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/MIXED21.md) 15,552 次逐位通过，跨服务计时 21/32，较 ALT 单轮低 0.30%，暂停扩大。[VTC 混合输出](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/INVARIANCE22.md)首版未命中，修订后 13,440 次全部通过，自由核验 20/32，单加直写 +9.21%，叠加直传 +9.76%。64K 组合 +11.01%，第 302 步新增 18+896 行，原判保留。25 种验证布局的保护模块已绑定，[本轮复核](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER23.md)未覆盖直写为零。32K 连续拆分未带来净收益。同分块异排位的 16 个首层 O 输入差异已向上游追踪。[首层分段干预](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER24.md)发现 GDN 改序的 24 次 BA 重建均失败。普通层四帧通过。HyperParallel 四帧局部提速，峰值多 12.28–14.44 MiB，未过预设门槛。[XY-Serve](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/smooth25.md)三臂 3,408 项通过，最优局部节省 0.089–0.137 ms。直接写回有 67,233 个不等元素，拒绝。单卡连续拼接 48 对局部计时更快。[连续写出与采样分差](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER26.md)中四卡整段两次核对通过。C 在相同 4 帧上的墙钟胜对数为 45/48 和 48/48，峰值持平。逐片复制四帧全慢，延迟第三片归约转移开销且裸段净负，都淘汰。新 C 在 32K、64K 单轮比父版高 0.72%、1.95%，尚无因果归因。[自由调度双向核查](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER27.md)中，首片缩小 384 行四帧快 0.081–0.104 ms，未过 0.261 ms。缩小 768/1152 行与合并 GateUp 均未过双钟和峰值门槛，保留 C。[GateUp 通信实验](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER28.md)强制等待 0/48，权重转置 43/48 但节省不足，保留重叠。第三片延后提交净省不足。NZ 初筛四帧通过，2,272 项逐位核对，墙钟省 0.378–0.418 ms。独立留出四帧各 12/12，整段省 0.349–0.367 ms。形状复核 3,888 项通过。 |
| HA-NPU | GDN 布局动态规划 | §6 局部验证 | [布局规划](../projects/qwen36-paper-portfolio/tools/ha_npu_20261218/README.md) 37 个留出样本比固定布局慢 2.33% | 只按留出和固定布局对照判断增量，未实现完整片上融合 |
| SPC | Sparse Prefix Caching 多深度选点 | 已完成离线筛选 | [既有离线回放](../projects/sparse-prefix-ascend/ALIGNED_030.md) 依赖顺序。[目标输入核算](../projects/sparse-prefix-ascend/APC_HEADROOM_030.md) Q32 上在原生 APC 后最多多省 1.54% 预填充行 | 不单独启动此配置三轮测速。保留真实多前缀负载的选点研究 |
| PPAS | P-PAS 压力下的预填充预算 | 本参数停止扩测 | [原生图与单插件单轮](../projects/qwen36-paper-portfolio/tools/q38_monthly_20261218/README.md) 在原生 MTP1 与 APC 上，吞吐 132.28 → 129.21，计量 25/32 完全一致 | 混合批从 70 增至 117 步，未减少总输入行。改测混合步实际成本，保持原生图 A |
| BOLE | BOLE 递推替代与动态调度 | 待恢复 | [接管和失败记录](workstreams/qwen36-damp-ascend-20261006/YYP_REPLAY_20261213.md) 曾有数值拒绝与部分接管 | 新实现先查同输入下真实替代比例、连续状态和设备耗时。保持原门槛，混合预填充走原生，复用已证实的 A |
| DELTA | DeltaLog 独立数值路径 | 等待新实现 | [N16 下界](workstreams/qwen36-damp-ascend-20261006/YYP_REPLAY_20261213.md) 0.00307437 超过 0.00303 | 仅在累积或状态实现有实质变化后比较第一处分歧。保持原返回类型和参考判据 |
| BD | BOLE 与 DeltaLog 联合接管 | 待恢复 | [逐版本复核](workstreams/qwen36-damp-ascend-20261006/YYP_REPLAY_20261213.md) 旧轻量版第 490 个 token 与其他版本失败分列 | 按具体版本定位首个分歧状态，严格版作正对照。通过长程且有增量空间再做配对 |
| GDN | 独立 GDN 图回放 | 已归档 | [独立结果](../projects/gdn-layer-replay-ascend-20261217/README.md) 三轮吞吐中位 +10.43%，未达到 15% | 有新的性能假设再恢复，单独记录，不归到 HYPIC |
| BOLE-TIMER | 旧 BOLE 窗口到期提醒 | 已取消 | 用户已要求删除，历史卡片曾显示已删除 | 不从旧任务或旧窗口恢复定时器 |

</details>

## 接续约定

1. 新目标新增一行。变更只更新关联行，保留上轮失败和已关闭分支。只有明确取消才标取消。遇到插问先答，再接回仍在做的工作。
2. 准备、已排队、运行中、暂停、结束待验收、验收通过分开。只有实时句柄和进程能证明当前在跑。超时先按句柄查终态，不重复提交。
3. 每次阶段切换、提交或接续时检查所有未完成行有没有下一步。可并行的离线工作先开展。暂停原因解除就恢复，资源冲突时说明排队顺序。更新表格后运行 `python3 -B scripts/check-task-ledger.py`。
4. 新写算子时先按用户指定检查 `kernel-target-driven-rsi` 是否可用。不同论文和独立通用优化逐项计量。已有基线只在输入、栈、运行参数、负载、采样与计时口径一致且证据可核时复用。
