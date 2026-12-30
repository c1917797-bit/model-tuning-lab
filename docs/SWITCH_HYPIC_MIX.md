# 混合缓存命中与指定业务集的验收边界

[模型切换](../.agents/skills/ascend-inference-tuning-loop/references/switch-p0.md)的性能验收始终使用[原始 query_rewrite.jsonl 与四档协议](../benchmarks/query_rewrite/README.md)。先用下列命令检查文件、分组和报告入口。这里只读数据，不计时。

~~~sh
python -B -X utf8 scripts/switch_loop.py joint rewrite inspect
python -B -X utf8 scripts/switch_loop.py joint rewrite report --help
~~~

固定 Batch 1、5、8、16 各覆盖全部 357 行，保留重复行与顺序。每档先测 320 行，再补齐剩余 37 行。补位分别为 0、3、3、11 条，补位和补充组不能抬高主组收益。每个对照、每档、每组先预热一轮，再测三轮。先做新原生与新优化版对比，再重新运行新优化版与旧最优版对比。在线并发同档另测。原始答案为空，精度需要独立的有标注评测。

配置相同也可能执行不同的缓存实现。当前业务验收协议关闭前缀缓存，[预算模块](../scripts/switch_rewrite_budget.py)拒绝把它的预约挂到 HYPIC 专项筛选。选点、直接绑定、旧决策转入预算三个入口分别检查。历史筛选即使有正收益，也不能减少四份回执或替代原始业务集。检查[错配反例](../tests/switch_extras/switch_hypic_boundary_cases.py)。

## 先看真实覆盖率

[固定版本的记录](https://github.com/c1917797-bit/model-tuning-lab/blob/d2b6037277b54e53b6879a1257bd02e5f00fe376/.agents/experiments/exp-20261218-hypic-auto-030.yaml)与[汇总报告](https://github.com/c1917797-bit/model-tuning-lab/blob/d2b6037277b54e53b6879a1257bd02e5f00fe376/projects/hypic-paper-ascend-20261209/reports/HYPIC_AUTOMATIC_QUALITY_030.md)来自 Qwen3.8-27B、910B4、BF16、TP4、vLLM-Ascend 0.30.0、hypic-prefix 0.2.0.dev1。两臂关闭原生前缀缓存与 MTP。LongBench-v2 重建集的 127 题各重复三次，结论仅限历史汇总。

| 候选路径，按事后记录分组 | 计分次数 | 基线答对 | 候选答对 |
| --- | ---: | ---: | ---: |
| 原生旁路 | 28 | 8 | 9 |
| 构建缓存 | 351 | 157 | 163 |
| 恢复缓存 | 2 | 0 | 0 |
| 合计 | 381 | 165 | 172 |

- 分轮恢复次数为 2、0、0。请求命中率约 0.525%，复用 token 占 32768 / 8901843，约 0.368%。每个 Rank 连同两次预热共发布 353 次，累计约 98.04 GiB。峰值驻留量未知。
- 答错转答对 20 次，答对转答错 13 次。简单题从 63/129 降为 62/129，相对下降约 1.59%。另有强制命中挑战，8 对选项一致，完整序列相同为 0 对。无法证明精度无损，也不能将总净增 7 次归因于两次恢复。
- [审计器](../scripts/switch_hypic_history.py)从本地 Git 对象核对两份文件摘要和计数。缺对象会停止，不联网。没有逐题原件、逐 Rank 时序或配套计时。禁止倒推逐请求事件、构建费用或用作性能训练标签。与[另一版本的长输入实验](SWITCH_HYPIC_REPLAY.md)分开分析。

## 离线复现

~~~sh
python -B -X utf8 scripts/switch_hypic_history.py
python -B -X utf8 -m unittest discover -s tests/switch_extras -p "switch_hypic_*.py"
python -B -X utf8 -m unittest discover -s tests -p "test_switch_rewrite_contract.py"
~~~

下面使用 Bash 和新的输出目录。示例只借用长输入长度，指定一条构建、两条复用和十三条旁路，用于检查候选筛选与确定性回放。它与上表独立，也没有运行模型。

~~~sh
tmp=$(mktemp -d)
python -B -X utf8 scripts/switch_loop.py joint replay-budget --mixed-case > "$tmp/mix.json"
python -B -X utf8 scripts/switch_loop.py joint plan "$tmp/mix.json" examples/switch_profile/communication --adaptive-gp --full-lookahead --out "$tmp/run"
python -B -X utf8 scripts/switch_loop.py joint plan "$tmp/mix.json" examples/switch_profile/communication --adaptive-gp --full-lookahead --replay "$tmp/run"
~~~

## 如何复核新记录

1. 在 [v1](SWITCH_HYPIC_REPLAY.md) 的固定文本负载上将 `hypic_replay.schema` 设为 `switch-hypic-replay/v2`。每个负载提供 `routes`，一条输入对应一个 `id`、`path` 和 `prefix_sha256`。路径取 `build`、`replay` 或 `bypass`，旁路摘要为 null。两臂使用同一实现和计划。采集前，所有 ID 必须与已固定的参考输入集合一致。前缀摘要由采集端提供，离线验证只能检查身份一致性，无法从完整提示词摘要推导前缀内容。
2. 正式执行的每个 Rank 记录 `hypic_hits`，事件包含 `id`、`step`、`path`、`source_id`、`physical_tokens`、`restored_tokens`。构建与旁路分块之和必须覆盖整个输入，来源为 null。恢复必须引用同一轮、同一副本、更早步骤完成的同前缀构建。恢复量为共享长度减接缝长度，其余 token 必须单步放下。逐步校验序列数与 token 上限，逐副本核对 TP × PP 份记录。预热不给后续命中记功。
3. 包括预热在内，两个臂每次释放时都提交 `hypic_tail_ns`。每个 Rank 填末次响应之后尚未完成的额外耗时，确实没有才填 0。取并行 Rank 最大值加到响应窗口，乘用卡数计费，保留原始 TTFT、TPOT。报价与观测费用取高。采集器在释放后用 `hypic_observation_sha256` 绑定请求、负载、轮次、计时、输入输出与 Rank 事件。旧记录缺摘要要重新采集。内容摘要可发现错配，不能证明来源可信。
4. [路径复核](../scripts/switch_hypic_mix.py)按臂统计真实计时组的命中、恢复和旁路。缺记录或无效来源直接拒绝。声明的构建或复用退为旁路时保留该次费用与次数，不将其作为成功候选、GP 观测、迁移收益或复采依据。只有路径与计划一致才允许离线更新。物理工作量、生产者先于消费者的步数下界仅用于选点。

[合成费用反例](../tests/switch_extras/switch_hypic_mix_cases.py)中，两臂各 12 次计时请求，3 次复用只覆盖 360 / 16896 个输入 token。候选末次响应为 3 ms，基线为 6 ms。每次候选增加 40 ms 尾部开销，吞吐变化从 +100% 变为 −86.05%，双臂含预热费用从 0.288 变为 1.568 卡秒，超出 1 卡秒上限。若三次复用全部旁路，即使观察到 +100% 也排除该标签。这些数值只验证算法。实际 HYPIC 适配、设备开销、质量、激活和卸载重启均待独立授权与验收。
