# 原生 GDN 在分块边界附近的耗时

[长度诊断](../scripts/switch_gdn_lengths.py)只跟进一种已核实的动作。先回放[成对 CPU 研究](SWITCH_HYBRID_STUDY.md)、[原生 GDN 复采](SWITCH_GDN_PROFILE.md)及反馈任务日志。仅当 Prefill 主热点是 `chunk_gated_delta_rule`，且 [switch_improve](../scripts/switch_improve.py) 明确要求 `compare_lengths_around_chunk_boundary` 时，才允许新的采集。

## 运行

在仓库根使用已有的本地制品和新输出目录。下面的例子对应复用外部成对研究的反馈。如果原反馈自行采集了 `study/`，两条命令都省略 `--study`。

~~~sh
python -B -X utf8 scripts/switch_gdn_lengths.py --probe ../tiny-hybrid --study ../tiny-study --feedback ../feedback --out ../gdn-lengths
python -B -X utf8 scripts/switch_gdn_lengths.py --probe ../tiny-hybrid --study ../tiny-study --feedback ../feedback --replay ../gdn-lengths
~~~

`run(probe, feedback=feedback, study=study, out=path)` 返回与 `report.json` 相同的字典。`study=None` 复用反馈目录内的研究。将 `out` 换成 `replay` 后，按原始事件重建报告，不运行模型前向。实际采集的任务日志由上层工作流管理。

## 范围和顺序

**全部请求都是原生 CPU 的一次直接 Prefill。** 目标是同一个随机小型 Qwen3Next，单线程、FP32、批量 1。模型的 `max_position_embeddings` 是 128，示例服务配置的 `max_model_len` 是 64。长度 65、127、128 仅用于模型直接前向，标为 `exceeds_example_max_model_len=true`。脚本不改变服务配置，不启用候选算子，也不使用这批结果作服务证据。

- 循环重复 `[7, 99, 51, 6, 12]`，取各长度对应的公共前缀。每次从空缓存执行，读末位置 logits 并选择 token，不将其再次输入模型。
- 各长度先独立预热一次，留存该长度未经观察的原生状态摘要。五个 token 的输入还须匹配原制品的第一步轨迹。
- 正式窗口按升序、降序、升序、降序采四轮。每轮每个长度各调用第 0、2 层一次。每个长度共计八次分块函数调用。观察函数退出后，按降序重新核验全部长度。预热和恢复轮不参与计时。
- 所有轮次核对权重、输入、隐藏态、卷积及递归状态、KV、logits 和贪心输出摘要。不同长度各用自己的状态参考，不能要求不同前缀产生相同的模型输出。

| 输入 token 数 | 推算分块数 | 推算补齐位置数 |
|---:|---:|---:|
| 5 | 1 | 59 |
| 63 | 1 | 1 |
| 64 | 1 | 0 |
| 65 | 2 | 63 |
| 127 | 2 | 1 |
| 128 | 2 | 0 |

上表按冻结源码的默认块长 64 推算。补齐量本身无法证明耗时变化的原因。

## 回算与解读

`raw.json` 记录三阶段的顺序、调用标识和逐层状态指纹。测量轮另存 GDN 窗口、直接子调用的起止纳秒及实际形状。回放会核验顺序、路径、张量形状、时间边界和回退。原始记录和反馈来源的摘要绑定在报告中。

`report.json` 的 `profile` 按输入长度索引。`chunk_pair_ns` 依次列出四轮中两层 `chunk_gated_delta_rule` 独占纳秒数之和。`median_chunk_pair_ns` 汇总四轮，`median_forward_order_ns` 与 `median_reverse_order_ns` 分别汇总两个顺序。`median_ns_per_input_token` 以实际输入长度作分母。

`boundary` 列出同一轮较长输入与较短输入的耗时比值，分别检查 63→64、64→65、127→128。`median_paired_ratio` 为四个比值的中位数，另列正反顺序的中位数。比值大于 1 表示较长输入在这个函数窗口中耗时更多。四轮样本不能推断统计显著性、端到端时延、服务吞吐或设备性能。这里没有比较优化候选。

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_gdn_lengths_cases.py' -v
~~~

回归测试使用构造的纳秒值，核对反馈准入、前缀、边界、阶段顺序、状态恢复和回放拒绝。
