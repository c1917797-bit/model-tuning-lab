# 换模决策回归与混合流量协议

现行筛选还需通过[逐请求与提交顺序分组的首字延迟复核](SWITCH_ARRIVAL_TAIL.md)。下文的旧版对照只保留当时能验证的结论。

[长期目标](SWITCH_GOAL.md) · [联合入口和三条复现路径](SWITCH_JOINT.md) · [迁移与校准](SWITCH_JOINT_TRANSFER.md)

对照版本为 `4a1f8b00c`。下列数字来自 CPU 构造反例、配置回放或算法预算估计，不构成真实服务性能、质量或换代收益。测试使用隔离台账，没有写入正式实验历史。

## 六个会影响决策的反例

| 反例 | 旧行为 | 现在的检查 |
|---|---|---|
| 只改检查点的 `_name_or_path` | 在结构不变且已重新审阅的用例中，从保留基线变成额外 5 个估计工时 | [路径与结构](../tests/switch_extras/switch_transition_cases.py)分开检查。保留完整身份摘要、运行时版本和未知字段的约束。 |
| 把门控源位置从第 16 行指到文件说明第 1 行 | 仍显示关键路径占比 62.5% | [位置反例](../tests/switch_extras/switch_attribution_cases.py)要求唯一、可静态解析的调用表达式。生成前再核对选中子图的文件与行号。 |
| 两类流量每轮每臂合计 5 个请求 | 需要 40 条却只执行 32 条，还能接受分批回执 | [混合执行](../tests/switch_extras/switch_arrivals_cases.py)在激活前拦截预算 32。预算 40 时，两臂合计 8 次激活，每次 5 个请求。固定批回执无法冒充混合流。 |
| 剩余 379.0336 卡秒，每次 344.576 卡秒 | 用两步前瞻选中单步过线概率为 0.09375 的候选 | [预算用例](../tests/switch_extras/switch_budget_cases.py)逐对检查后继成本。两次至少需要 689.152 卡秒，故降到单步，选中预测值 0.109375 的候选。两者只是模型内分数。 |
| 首字延迟从 2 ms 改善至 1.8 ms，上限 1 ms | 只看相对改善，候选通过筛选 | [绝对目标](../tests/switch_extras/switch_joint_cases.py)给出 0.8 ms 差距，保留相对改善，拒绝列入合格候选。 |
| 目标模型缺少精确观测，只有已审跨模型经验 | 排序阶段先验约 0.4843，目标校准阶段为空 | [迁移反例](../tests/switch_extras/switch_joint_cases.py)验证均值、方差、来源和单次更新。新增历史后禁止用新先验重解旧回执。 |

## 让长短请求真正交错执行

不提供 `traffic` 时，沿用 `joint-stream/v1`，每种负载按原始批量独立配对。显式提供时使用 `joint-arrivals/v1`。旧回执即便曾附有流量预测，也不能进入新协议。下面为 [CPU 用例](../tests/switch_extras/switch_arrivals_cases.py)的关键输入，需在冻结 case 和参考答案摘要前填写。

~~~python
from switch_trial import digest

case["workloads"] = [
    dict(input_tokens=4096, output_tokens=16, batch=1, weight=0.6),
    dict(input_tokens=512, output_tokens=256, batch=3, weight=0.4),
]
case["traffic"] = [
    dict(workload_sha256=digest(w), concurrency=len(ts),
         arrivals_ms=ts, cache_hit_rate=0.5)
    for w, ts in zip(case["workloads"], [[0, 24], [0, 8, 16]])
]
~~~

- 每组 `traffic.concurrency` 表示该组提交的请求总数，等于到达序列和参考答案的长度。各组共用一个时间原点。候选配置的 `concurrency` 控制所有组同时在途的上限。最长请求窗口 3,600 秒，最多 128 个工作线程。受信的流式回调还必须主动遵守截止时间和取消信号。
- [采集器](../scripts/switch_arrival_capture.py)按计划时间、工况下标和请求下标排序。单轮每臂只激活一次。时间从各自计划到达算起，TTFT 含调度等待，`dispatch_ms` 记录实际发出时刻。按到达至最后完成的墙钟窗口计算每组及全局吞吐。混合收益按两臂全局吞吐中位数之比减一计算。加权分组收益另列为 `weighted_class_gain`，不能掩盖任何工况退化。
- 流回调 `stream(i, key, sid, deadline, stop)` 结束事件需额外给出实际命中输入 token 数 `cached_tokens`。关闭前缀缓存时必须为零。开启后每个正式轮次对每类工况校验总命中 token 比例。策略 `cache_rate_tolerance` 是比例的绝对容差，默认 0，最多额外允许半个 token 的离散误差。目标与实测不符时停止。仍须由受信服务独立证明真实缓存状态。
- [流量估算](../scripts/switch_traffic.py)按全局 FIFO 预测组批等待。卡秒按实际请求数、声明速率、到达跨度、激活次数、预热与重复次数、两臂卡数计算。可选 `price.reprofile_s` 计入候选单次复采及其激活和释放时间，未设置时只计配对测试。实际卡时需由执行器计量。
- [审阅入口](../scripts/switch_memory.py)复核每轮工况窗口、缓存命中、排队、token 数、整轮吞吐和门槛。只保留各组时间范围、汇总指标与摘要。完整轨迹、参考答案与请求明细留在受控目录。伪造汇总时长同时改写吞吐也会因与工况时间窗矛盾而失败。独立原始证据审阅仍不可省略。

## 从筛选到下一轮

为 case 提供[逐工况绝对目标](SWITCH_TRANSITION.md)后，`relative_pass` 与 `absolute_pass` 分别说明相对和绝对性能是否满足要求。未提供绝对目标时后者为 null。高斯过程使用三项指标各自更严格的归一化余量，跨负载取最小值。精度或终止方式不合格时禁止继续筛选。筛选通过不授予部署许可。

`trial` 保留原对照决策以便审计。可比复采、配置筛选通过且仍有预算时，`next_preview` 用新对照、复采特征和剩余预算独立重新选点，旧分母的收益不会混入下一轮。命令行 `--after` 与此共用同一过程。涉及算子包、缺少配套事件或瓶颈不明时先复核。预览仅限离线，不继承服务授权。

## 本地复现

从仓库根执行，环境见 [CPU 专项检查](../tests/switch_extras/README.md)。

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_*.py' -k switch_arrival -k switch_traffic -k switch_budget -k switch_transition -k switch_attribution -k switch_joint -v
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_*.py'
python -B -X utf8 scripts/verify_main.py
python -B -X utf8 scripts/switch_memory.py --cross-model-holdout
~~~

## 本轮复核记录

仓库主检查 203 项、CPU 专项 172 项通过，Skill 路由 14/14。旧审阅记录仍有两项待审。三组本地回放一致，逐个核验了三个清单中的 37 个文件。下表给出同一检出环境的 `report.json` SHA-256。跨版本复核请使用产生报告的原始提交。

| 输入 | 回放结论 | SHA-256 |
|---|---|---|
| 留存的 Qwen3.6-27B 和 Qwen3.8-27B 配置 | 复用已匹配部分，模型及图接口仍需检查，不触发算子生成 | `18d34368262b136933e0e154515613f3f81bb972a10f9e53a875d7e565e0fb20` |
| 合成通信轨迹 | 仅提议配置变更 | `c03421a759824f83ea5554f633aac016c6eefc73f7b8847671d087f0b6940494` |
| 合成计算轨迹 | CPU 示例插件激活与回退通过，不具备设备放行条件 | `2e7e0958ce69051bfd3ab75a29cbac89bee37ce4cdcc72863e1cd6b26b49b4a3` |

下一步优先验证已完成的框架适配如何携带可核验凭证返回规划器，以及跨模型联合策略在有可比数据时相对零迁移与最近邻的表现。本次跨模型留出 8 条全部弃权，无法估计误差。模型权重核验、真机采集、端到端性能、独立质量和卸载恢复仍须另获授权。
