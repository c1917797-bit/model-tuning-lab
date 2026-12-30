# 在剩余预算内选择下一套公开精度实验

[选择器](../scripts/switch_ascend_quality_queue.py)读取[上下文预检](SWITCH_ASCEND_CONTEXT.md)的单候选报告。即使 LongBench-v2 有超长题，其他完整题集仍可独立检查。选择器仅做本地规划，不申请设备或执行判题。分开执行的结果只能作单套证据，不能拼接成四套正式验收通过。

## 如何调用

[运行器](../scripts/switch_ascend_host.py)在性能四段通过且业务标签仍缺时调用[公开集派发器](../scripts/switch_ascend_quality_dispatch.py)。整份可执行时仍共用一份合同。若整份因容量或预算受限、至少有两套有效输入且没有外部锁定的整份合同，则转入分套模式。预检自身无法核实、合同摘要变化或审核方指定了整份合同时，不能自行改变合同范围。

1. 从私有目录读取原报价和逐题预检报告，复核摘要、候选、输入、缺失项及超时。只读模式只给出下一套建议，不申请资源。
2. 每次最多派发一整套。重新冻结相同采样、模板、评分门槛和原题，授权请求同时携带整份和单套合同摘要、预检摘要、墙钟和卡时估算。授权前后均复查余额，运行期间仍受调度硬截止限制。
3. 在原合同目录下按题集保存原始证据，调度端独立保存结果摘要。若已有启动记录却没有完整结果，先核账。恢复时核对原审批和结果，避免重测。即使后续预算足够，也继续只选未完成套件。已采集但判题失败的题集保留失败原因，不能自动重试。
4. `independent_suites` 保存单套比较，`queue.pending` 列出其他题集未运行的原因。任何有效回归都进入配置否决历史。单套结果不能解除业务精度待验，也不能共同签发正式四套通过结论。

宿主为每个候选分别准备完整报告、剩余预算及历史。只传入相同模型、模板、采样、运行配置、环境和题集版本下的历史。必须先核对报告来源与冻结摘要。配置变更后重新预检。

~~~python
import switch_ascend_quality_queue as queue

choice = queue.select(
    report,
    wall_ns=remaining_wall_ns,
    card_ns=remaining_card_ns,
    completed=("gsm8k",),
    blocked={"longbenchv2": "previous_timeout"},
)
~~~

`completed` 仅表示三臂完整采集并完成结算，不要求分数达标。低分仍须保留。失败项传给 `blocked`，可用名称集合或名称到脱敏原因的映射。禁止依据分数筛题或重新挑轮次。多候选时对 `inspect_entries` 返回的每份报告单独调用，不能跨候选复用完成清单或合并预算。

## 如何读结果

- `next_dataset` 是下一整套的名称，`estimated_wall_ns` 和 `estimated_card_ns` 仅对应这一套。没有可选项时返回 `None` 和两个零。此时仍需查看未完成项。
- `coverage` 是当前估算下可完整运行的剩余套数，含下一套。`preflight_sha256` 绑定本次输入报告。
- `pending` 保留每个未选项的原因。可查到具体臂的上下文、分词、整轮超时或配对问题。缺数据、缺隔离判题器、上次失败、墙钟或卡时不足均单列。`queued` 表示本次组合内待排，`deferred_budget` 表示单套可运行但未进入最优组合。
- 每次结算后用真实剩余时间、卡时和更新后的历史重新选择。宿主仍须独立核对现场授权、硬截止、释放、原始题集和评分合同。选择器的 `public_quality_pass` 始终为 `False`。

## 计时和排序

1. 每套均要求 `new_native`、`new_optimized`、`old_best` 三臂完整覆盖。保留原题、原评分、输出上限和三轮重复。每臂每轮所有分段估时之和必须严格小于整轮超时。不可拆题、截断或放宽门槛。
2. 单套单臂按 `startup_ns + 3 × round_ns + release_ns` 计墙钟，再乘该臂的设备数计卡时。分别对三臂求和。原预检整份报价共用一次启动与释放，分套调用必须逐套加回。报价未含的审核、判题或其他开销由宿主预留，估算不可当作实际账单。
3. 枚举至多四套的全部组合。墙钟总和须严格小于调用方预算与报告剩余窗口的较小值，卡时总和允许恰好用完。先最大化完整套数，再最小化卡时、墙钟。相同时按 GSM8K、LongBench-v2、MMLU、HumanEval 的固定顺序裁决。只派生下一套建议，不预支后续预算。

## 本地复验

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_ascend_quality_queue_cases.py' -v
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_ascend_quality_dispatch_cases.py' -v
~~~

测试使用本地微型分词器和合成价格。反例中最短单套耗时 15、卡时 42，另外两套各耗时 18、卡时 27。在墙钟 37、卡时 54 的预算内，先选最短项只能覆盖一套，组合搜索能覆盖两套。以上数值只验证算法。
