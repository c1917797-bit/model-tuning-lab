# FlashInfer 调度候选的原生 FIA 瓶颈检查

在 yyp 的原生 Qwen3.8-27B、vLLM-Ascend 0.30、MTP1、TP4 历史设备记录中，纯解码 FIA 占五步设备跨度的中位数为 **19.39%**。用历史阶段占比估算，即便将这部分耗时减半，整模吞吐也仅约 **+2.38%**。因此不建议把纯解码 FIA 独立列为 15% 吞吐目标的主路径。这里没有运行 FlashInfer 候选、模型或正式配对。

## 复核结果

本次在 yyp 用系统 Python 只读汇总。两个独立回执的 SHA-256 及其引用的 12 个 CSV 的字节数和 SHA-256 均通过。每个 rank 对 FIA 区间取并集，和原独立回执相差不超过 1 µs。下表中的时长中位数按调用计，比例先按 rank 分别求 FIA 并集与各自记录跨度之比，再取四个 rank 的中位数。设备活动可以重叠，比例不等于可省的墙钟时间。

| 已记录调度 | 四秩 FIA 调用数 | 单次中位 µs | 占设备跨度中位数 | 四秩占比范围 |
|---|---:|---:|---:|---:|
| BS32 纯解码，每行 Q2，步 692–696 | 340 | 1,358.76 | 19.3921% | 19.2861%–19.4203% |
| 3,584 上下文 + 16 行 Q2 | 64 | 4,800.34 | 11.8236% | 11.7227%–12.2136% |
| 3,584 上下文 + 24 行 Q2 | 64 | 5,116.65 | 12.2650% | 12.1074%–12.5271% |

- 纯解码五步产出 318 个 token，每秩 FIA 区间并集合计 115.013–115.950 ms，折算每个实际产出 token 每秩约 362–365 µs。四秩并行处理同一批请求，不把产出数或耗时乘以四。
- 468 次调用的记录名均为 `aclnnFusedInferAttentionScoreV3_FusedInferAttentionScore_FusedInferAttentionScore`，执行类型均为 `MIX_AIC`，`Block Num` 为 20，`Mix Block Num` 为 40。Q/K/V 均为 BF16。这些记录可以确认原生融合调用与启动配置，无法唯一标识二进制、内部切块或各核完成时间。
- 纯解码 340 次的 `aic_mte2_ratio`、`aic_mac_ratio` 中位数分别为 0.925 和 0.094。流水线活动可重叠，不能由此推出 HBM 带宽利用率、尾核空耗或候选收益。8 个混合记录缺这组计数器。
- 另以只读模式查询 12 个相邻 profiler 数据库的 `COMPUTE_TASK_INFO`，同名 468 个任务未查到非空 `attrInfo` 字符串。这些库未绑定到独立回执哈希，仅用作判断元数据可见性的辅助证据。

## 是否值得继续

[交接记录](../../../../.agents/history/20261229/HANDOFF.md#L4068-L4085) 给出的原生同输入诊断为 129.016 s，其中上下文和混合阶段 98.137 s。假设五步代表全部 30.879 s 纯解码，FIA 时间均在关键路径且其余工作固定，可省秒数约为 `30.879 × 0.193921 × (1 − 1 / FIA加速倍数)`。FIA 快两倍约省 2.994 s，吞吐约增 2.38%。即使全部消去也仅约增 4.87%。五步样本和带 profiler 的片段不能给出全程实测收益。混合调度只有两种切片，不能将其中任何一个占比外推至完整 98.137 s。

下一项值得核查的是长上下文和混合批的逐核工作量差异。先取得与实装算子匹配的分块选择、各行有效 KV 长度与逐核结束时间，确认存在可重复的尾部拖延，再试只调整跨核任务分配且保持每行原归约次序的方案。若现有调度已均衡，应停止此分支。保留 [单次 FIA 与分段计算的既有数值反例](../../../../.agents/history/20261229/HANDOFF.md#L1380-L1413)，避免将原生共享、分段归约或工作区复用再次计作创新。候选仍须独立通过原数值门槛和长程检查，性能结论依赖关闭 profiling 的整模配对。

## 如何复跑

使用能读取原回执的用户，从本仓库根执行。下列方式将脚本通过标准输入送入 Python，工作目录切换到旧作业根，无需把脚本装入推理环境。也可在相同工作目录使用 AWMCP 的 Python `-I -B -c` 传入脚本全文。本次执行句柄为 `exec-000000000000069f`。

```sh
(
  cd /home/chicaihong/ascend/qwen36-resume.61jWrLqC/execution-20261202T131927Z || exit 1
  /usr/bin/python3 -I -B -
) < projects/qwen36-paper-portfolio/tools/flashinfer_030_20261218/audit_fia.py
```

两个回执均位于上述工作目录的 `yyp-dynamic-48h-20261204T132413Z.qOJ3MWZz/` 下。

- `renewal-48h-20261206T132903Z.6dlzkvbe/read-native-B32-real-five-frame-operator-partition.hqbqOFV7/INDEPENDENT.json`，SHA-256 为 `718725235de26220cc16935ccf3ac9a903d40a086237bb302dee250a925aa712`。
- `v030-native-stock-mixed-timeline-offline-recovery.pkKb1usx/v3/model-run/STOCK_MIXED_DEVICE_TIMELINE_INDEPENDENT.json`，SHA-256 为 `9b04ce87567bf30d4d2a72cfb0021587be7ad1a9432103ab1ef5ac0cdfa199b2`。

脚本只输出汇总 JSON。设备号和形状检查用于鉴别这组历史记录，与插件的可用卡号和输入范围无关。任一回执、表格校验或调度形状不符即停止。数据库缺失或同级有多个候选时跳过该库，见输出中的 `supplementary_db_count`。
