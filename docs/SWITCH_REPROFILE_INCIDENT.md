# 单次复采失败的证据核对

在联合筛选已结束、独立复采中断时，原始筛选流只能证明筛选过程。以提交 `5f1f42db1` 的四 Rank 合成夹具为例，模拟采集器导出异常后，原件记录 `stage=export`，没有配对回执。单独重放原筛选流仍返回 `screening_pass`，已登记的 40,000,000,000,000 卡纳秒仅覆盖原筛选。该数值来自合成时钟，不能作为硬件测量。

[单次失败记录](../scripts/switch_reprofile_incident.py) 使用 `switch-reprofile-incident/v1`。一次失败仅建立一份私有记录。若保留了[跨副本时间错位](SWITCH_PROFILE_SYNC.md)的失败帧，布局中含租约和授权摘要。收费与审核决定仍由独立账本提供，失败原件本身不授予重新执行权限。

## 绑定的输入

- `build(request, receipt, run_id, phase, stage, error_type, released, collector=None)` 接收已核验的筛选请求、去掉后续标记的原始筛选流和可选的 `switch_reprofile.collect` 原件。请求和筛选流分别以 `request_sha256`、`stream_sha256` 绑定。原始问题、回答和异常消息不写入记录。
- `step` 沿用请求中的筛选序号。所有工作负载、预热和重复测量的双臂必须使用同一个 `runtime_sha256`。按 AB、BA 顺序检查每轮激活、释放、样本及 Rank 凭证。候选配置摘要与 `treatment_sha256` 一致，`devices` 是候选的 TP × PP × DP。两臂卡数不同时不可用对照臂替代。
- `run_id` 限制为 1 至 80 位英文字母、数字、下划线或连字符。使用不含敏感信息的独立运行编号。`reprofile_phase` 是本次关注的 `prefill` 或 `decode`，与采集器实际失败阶段分别保留。`released` 仅记录调用方观察到的释放状态，不能替代独立的释放凭证。
- `error_type` 只保存有界错误类别。未知外层类别降为 `Exception`。原件中的错误字段必须已经是可接受的类别，含异常消息或附加日志的原件会被拒绝。保留原始摘要时不能擅自改写原件。

| 外层失败阶段 | 允许的采集器原件 |
|---|---|
| `activation` | 尚未生成原件 |
| `collect`、`release` | 无原件、采集失败或已采集。释放失败时允许记录 `released=false` |
| `compare`、`attribution` | 需要采集成功的原件和确认释放的状态 |

`collector_sha256` 等于采集原件中去掉自身摘要字段后计算的 `receipt_sha256`。无原件时两项均为空。采集器的运行编号、运行时、候选摘要和 Rank 数必须与本次失败一致。失败原件按预热、启动、预填充、解码、导出和分析的先后检查 `completed_steps`。采集器追加窗口后还会检查该窗口，因此失败步骤本身可能已计入。导出及分析失败要求已完成全部步骤。

成功采集后的异常会保留已生成的采集原件。核对脚本和解析器身份、各 Rank 时钟、阶段及 token 数，按原采集器格式重新生成内存中的 `steps.csv` 并核对文件摘要。嵌入记录不能独立证明原始 Rank CSV 内容真实。若需核验导出文件本身，仍须在受控目录中重放原始采集结果。合成采集结果不可绑定服务筛选流。

## 核验与去重

`verify(incident, request_sha256, receipt=None)` 重新计算 `incident_sha256` 并检查内部约束。传入原始筛选流时还会重算其完整摘要和运行时、候选及拓扑。未提供流时只能核验已记录的摘要和内部一致性。调用方需独立核对请求中的 `step`，并保留外部固定的原件摘要。仅凭可重算的内容摘要无法认证原件来源。

核验后，`identities(incident)` 提供失败记录摘要、运行编号摘要、可用的采集原件摘要以及已采集时的分析证据摘要。外层应拒绝与已登记身份重叠的记录。多个中断可引用同一个原始筛选请求，但每次运行必须使用新编号。修改错误分类不能使同一次运行成为新的独立样本。

```sh
python -B -X utf8 tests/switch_extras/switch_reprofile_incident_cases.py -v
```

专项使用本地合成 CSV 和固定批、混合到达流夹具，不访问设备。
