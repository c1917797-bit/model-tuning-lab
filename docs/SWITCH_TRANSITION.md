# 换模前先判断是否需要改动

在 [联合规划](../scripts/switch_joint.py) 前调用 `switch_transition.assess(case, source, target, catalog, baseline=None, *, integration=None, implementation_effort=None, before=None)`。
两个路径同时指向本地 HF 配置文件时，仅作配置分析。提供目录时两端都要提供完整文件和[已审版本摘要](SWITCH_CHECKPOINT.md)。实现目录沿用 [switch_arch](../scripts/switch_arch.py) 的契约，按原始配置字节的 SHA-256 绑定新旧版本。不导入模型代码。

配置身份和组件签名分开检查。原始字节有任何变化，都要在实现目录中重新绑定两端摘要，目标 case 和基线审阅记录也要与新版本一致。比较组件签名时，仅忽略根配置及其直接 `text_config` 中字符串类型的 `_name_or_path`，避免模型迁移路径触发额外开发。`transformers_version`、未知字段、嵌套厂商对象和非字符串值继续参与 model 和 graph 签名。即使只有路径变化，也不能据此复用旧基线证据。

1. 核对目标配置摘要、model_type 和全部结构特征。纯配置路径只检查权重索引摘要格式。目录路径还会校验权重、分词器和关键文本矩阵。参阅[组件签名的依赖关系](SWITCH_SIGNATURE.md)。
2. 过滤签名已变的复用项。对目标节点做最小工时精确覆盖，每个节点恰好覆盖一次，同时计入成对交互成本和互斥条件。总工时相等时优先复用，随后依次考虑配置调整、接口适配、新组件和新算子。只用被选中的实现决定后续步骤。
3. 复用路径先检查目标硬件和基线布局是否可行。选中配置或上游接口适配时，输出 `integration-request.json`。通过[接入核验](SWITCH_ADAPTATION.md)后，保留原方案并重新判断基线。每个冻结工况都要通过质量与性能要求。

传入[原始工单与已审人时](SWITCH_ONBOARDING.md)时，先校准费用再求解。目录按候选 ID 排序，确保 JSON 对象重排不改变求解器列序。启用 [state_probe](SWITCH_STATE.md) 时，在请求中按目标配置冻结完整层序，不能从各类层数推断排列。只有汇总摘要的旧接入记录限离线诊断。

将报价和成对费用统一到整数单位，优先最小化总工时。假定有 N 个组件，将新算子、新组件、接口适配和配置改动所覆盖的组件数依次放在 N+1 进制的四个低位，复用计零。求解器按 12 位分段保留可能的进位，每段都重新检查整数解、约束和已处理的费用前缀。没有标签的通用图仍沿用工时目标。算子图匹配时也要传入干预等级，避免平价时由目录顺序决定是否开发算子。[小图穷举对照](../tests/switch_extras/switch_cover_order_cases.py)及[同价与进位反例](SWITCH_PLANNER_ORACLE.md)核对互斥、多组件和极小差额。这套优先顺序无法证明各实现的运行性能或节省的实际人时。

| 返回的 action | 后续处理 |
|---|---|
| reject | 核对目标身份、目录、不可行覆盖或证据错误，停止。 |
| review_checkpoint | 复核两端的[辅助分支](SWITCH_AUXILIARY.md)、未分类张量或独立实现参考。仅有配置时不能用基线代替分支核验。 |
| review_tokenizer | 分词器、模板或处理器发生变化，重建目标工况的参考答案与摘要。 |
| review_integration | 用 `--integration` 提交原方案相符的接入材料。新增组件、移除项及本地插件须走各自的独立复核。 |
| review_quality | 先定位基线质量问题，停止性能搜索。 |
| keep_baseline | 全部目标已满足，保留现有配置，跳过 Profiling、调优和算子生成。 |
| profile_and_tune | 基线质量通过但有未达目标的工况。没有基线时 diagnostic_only 为 true，仅用于离线诊断。 |

目录中 `mode=adapt` 配合 `kind=configuration` 表示配置调整，其余适配项进入接口复核。
`mode=new` 默认进入组件复核。只有明确声明 `kind=operator` 才标记算子复核。所有返回值均不授权修改算子、访问设备或部署。

## 冻结目标和基线证据

使用 [switch_trial.digest](../scripts/switch_trial.py) 计算结构化摘要。先将 `baseline_goals` 写入目标 case，再计算整个 case 的摘要。
下列字段按 `case.workloads` 原顺序排列，每行的 workload_sha256 覆盖输入、输出、批量与权重。

| 位置 | 必填内容 |
|---|---|
| case.baseline_goals 每行 | workload_sha256、max_ttft_ms、max_tpot_ms、min_throughput_tps |
| baseline 顶层 | schema 取 switch-baseline/v2，scope 取 service，case_sha256、admission_sha256、review_sha256、runtime_sha256、reviewed、comparable、cells |
| baseline.cells 每行 | workload_sha256、evidence_sha256、quality_pass、ttft_ms、tpot_ms、throughput_tps |

TTFT 和 TPOT 用毫秒，吞吐用每秒输出 token 数。实测值与门槛必须为有限正数，等于门槛算通过。每个工况的质量结果必须是布尔值。禁止以加权平均掩盖单个工况不达标。

独立审阅人需核实运行时、模型权重、服务配置、冻结输入与参考答案、计时口径及原始证据，再提供 reviewed 和 comparable 均为 true 的记录。运行时、审阅材料与各工况证据摘要须各自独立。
即使全部复用，也需先在不传基线的情况下读取 `transition.json` 中的 `admission_sha256`。它关联本次输入、目录、最小覆盖方案和接入结果。旧 v1 记录缺少这个关联，需重审原始证据，不能仅修改版本号。使用接入材料时，只有同运行时的 service 记录可进入基线复核，离线结果仅供诊断。
程序检查摘要格式、唯一性、目标绑定及逐工况门槛，无法仅凭摘要认证外部材料。不得把夹具、模拟数据或旧模型测试填作新模型的服务基线。

本地回归用例使用临时配置与构造的反例，无设备请求。

```sh
python -B -m unittest discover -s tests/switch_extras -p switch_transition_cases.py -v
```
