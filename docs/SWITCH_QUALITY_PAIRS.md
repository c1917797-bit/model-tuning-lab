# 三轮同题质量复核

[`switch_quality_pairs.py`](../scripts/switch_quality_pairs.py) 只复核一份冻结数据集的逐题布尔评分。
上游按[质量实验契约](../.agents/skills/ascend-model-quality-evaluation/references/quality-test-contract.md)
独立核对模型与服务身份、开关生效、数据与顺序、提示模板、分词器、预处理、评分器、原始明细和短样本确定性。
同一对照的两臂须采用相同生成配置。默认关闭思考时上限 1024，开启时思考和答案共用 2048，
均保留自然 EOS、seed 与 temperature 为 0、并发 32。不能混用配置或以性能测试替代质量测试。

## 冻结和复核

1. 运行前用 `validate(samples, gates)` 校验协议，成功返回 `None`。外层保存协议摘要和冻结时间。
   `samples` 为非空有序列表，每项仅有唯一的非零小写 SHA-256 `id` 和无首尾空白的非空类别名 `category`。
   `gates.overall` 与 `gates.categories[类别名]` 都须完整给出 `accuracy_bp` 和 `truncation_bp`，
   各为 0 至 10000 的整数基点。类别集合必须与清单一致。1 个百分点等于 100 基点。
2. 调用 `compare(samples, baseline, candidate, gates)`。两臂各提供三个完整轮次，每轮逐项按清单顺序给出
   `id`、布尔值 `correct` 和 `truncated`。命中输出长度限制与评分正确可以同时成立。
   缺轮、漏题、重复、错序或字段错误均抛出 `ValueError`。不得以缺失值填充失败样本。
3. 报告中的 `overall` 与每个 `categories[类别名]` 按同一规则计算。`sample_count` 为单轮题数。
   `rounds` 分列每轮两臂计数、比例、差值和配对胜负平。准确率由错转对为胜，截断由是转否为胜。
   汇总中的 `wins + losses + unchanged` 等于三倍单轮题数，同一题的三次观察不能当作三个独立样本。

## 精确比较

`accuracy` 与 `truncation` 分别给出两臂三轮的总计数、均值、极差和样本标准差。
基点比率用 `{numerator, denominator}` 表示，`delta_bp` 始终为候选减基线。
样本标准差以三轮计数的样本方差换算到基点，分母采用自由度 2，报告整数下界与上界。
判断直接用计数交叉相乘，避免先把比率取整。

| 三轮平均准确率下降或截断率上升 | 单项结论 |
|---|---|
| 未严格超过事前容差 | `within_limits` |
| 超过容差，但未严格超过该项基线三轮极差 | `inconclusive` |
| 同时严格超过容差和极差 | `regression` |

任何分项退化均优先于不确定，再优先于范围内。`reasons` 列出全部超容差项及其判定。
例如合成两类各两题，三轮每轮 A 类全对变全错、B 类全错变全对，总分持平，但零容差时 A 类仍退化。
若某类两题的基线正确数为 2、1、2，候选为 1、1、1，下降 10000/3 基点，
超出 3333 基点容差却落在 5000 基点的基线极差内，结论为不确定。
极差只是三轮观察的波动范围，无法代替统计置信区间。
该模块不认证运行来源、不签发质量通过或部署授权，两项证据与部署标志恒为假。

本地合成回归命令为 `python -B -X utf8 tests/switch_extras/switch_quality_pairs_cases.py -v`。
