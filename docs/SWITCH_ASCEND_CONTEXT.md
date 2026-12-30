# 公开精度的上下文与时限预检

在申请第一段资源前，用[预检器](../scripts/switch_ascend_context.py)读取已经冻结的候选配置、分词器和[公开题集](SWITCH_ASCEND_PUBLIC_QUALITY.md)。它只在本地编码，不加载模型权重、不启动推理、不申请设备。报告中的输入长度来自实际题面编码。时间和卡时都是估算，不能作为实测、账单或授权。

## 调用和审核

离线渲染识别 `{% generation %}…{% endgeneration %}`。它在隔离作用域中执行一次正文，保留原始空白控制、条件分支和消息内容，不生成助手掩码。模板导入、缺失结束标签、未知标签或摘要漂移仍会阻止预检。可运行 [模板反例](../tests/switch_extras/switch_ascend_generation_cases.py) 核对渲染和回解。遇到单独题集超限时，按[分套准入规则](SWITCH_ASCEND_QUALITY_QUEUE.md)核实其余题集。

以下变量由受信任的本地宿主提供。`entries` 取自 `switch_large_dispatch.prepare(... )["reserves"]["entries"]`。每条含已审查的 `plan` 和 `price`。多条报价必须使用同一对模型输入，编一次即可分别核算候选配置。

~~~python
import switch_ascend_context as context
import switch_ascend_public_quality as public
from switch_trial import digest

roots = dict(source=old_directory, target=new_directory)
request = public.prepare(
    public_paths, environment_sha256=digest(image), model_roots=roots
)
reports = context.inspect_entries(
    entries, request, roots=roots, timeout_s=round_timeout_s, sandbox=judge
)
review_pins = [digest(r) for r in reports]
~~~

选定配置后，可用 `context.inspect_plan(plan, request, roots=roots, price=price, timeout_s=round_timeout_s, sandbox=judge, available_ns=remaining_wall_ns)` 在质量授权前复核。若使用授权剩余时间，传入从当前时刻到截止时间的**墙钟纳秒**。卡时另看 `estimated_card_ns`。保留完整报告及独立摘要，运行中仍须核对模板、有效输入 ID、计时、释放和实际费用。更换题集、模板、采样、运行配置或报价后重新生成报告。

| 状态 | 如何处理 |
|---|---|
| `ready` | 四套输入在当前估算下可运行，继续独立审核和授权 |
| `ready_subset` | 仅现有完整题集可运行。缺项在 `pending` 保留，无法凭子集判定四套通过 |
| `no_runnable_datasets` | 没有可运行题集。`missing_dataset` 表示未提供题集，`missing_sandbox` 表示缺少 HumanEval 隔离判题器 |
| `unverifiable` | 缺少本地运行库、无法渲染受支持模板、原题丢失、回解有损或 MMLU 选项不符合单 token 约束，先核实输入 |
| `capacity_exceeded` | 查看超限行号、上下文与调度预算，调整并重新审核配置。禁止删题、改题、截断或缩小生成上限 |
| `insufficient_time` | 单轮估算触及截止时间或全部估算触及剩余窗口，须复核时限与资源。不能把未跑完的一轮算作完成 |

价格、模型、分词器、模板或原件绑定不一致会直接报错。已有题集发生变更时，不会自动跳过。只有前两种状态允许对当前可运行集继续审核。预检不判定模型质量、业务精度或部署资格。

## 核算口径

- [本地输入模块](../scripts/switch_ascend_context_inputs.py)核对固定批预检绑定的模型配置、分词器文件、特殊 token、版本和模板，分别调用已审核的普通或共享 BOS/EOS 编码器。只使用本地 `tokenizers` 和不可变的 Jinja 沙箱。禁止模板导入或文件加载，不按模型目录的 Python 类名或远程映射导入代码。对宿主另行提供的可信同步编码器，可传 `encoders={"source": old, "target": new}`。每个对象须提供 `tokenizer_bundle_sha256`、`chat_template`、`encode` 和所需的 `apply_chat_template`。输出 ID 要与本地编码器逐题一致。
- GSM8K 和 LongBench-v2 复用已固定内容摘要的 HYPIC 构题逻辑，按每个模型的模板渲染一次。MMLU 使用原始五例前缀及单 token 上限。HumanEval 仅编码代码前缀。无安全判题器时不把 HumanEval 计入运行预算。预检不会调用判题器、执行测试代码或运行生成程序。这里的输入检查不能代替实际引擎输出的渲染记录。
- `arms[运行臂].datasets[题集]` 保留完整题数、最长题序号、超限题数与序号、所需最小上下文、分词回解和输入顺序摘要。行号从 1 开始。每题所需长度按实际输入加完整输出上限和 MTP 宽度计算。与 `max_model_len` 和模型位置上限中较小者比较。另查未分块预填充预算、KV 缓存和显存估算。未能估算的显存字段保持空值。
- 既有四档报价取各阶段最低 token 吞吐和最高固定开销。对每次提交按实际行序和尾批列出 `segments`。按不超过 16 且不超过调度槽位的分组计价，分别向上取整预填充、完整输出和全部候选草稿耗时。分组用于估算，不改变 32 并发的原采集协议。三臂逐一处理。每臂只计一次启动和释放，每套完整执行三轮。
- `timeout_s` 是一臂一套数据的整轮时限，非单条或单批。因到达截止时刻就会中止，`required_timeout_s` 是严格大于最慢一轮估算的最小整数秒。`round_ns`、`estimated_wall_ns` 和 `estimated_card_ns` 未单独拟合运行时编译、预热探针、编码、审计和隔离评分成本。固定批报价外推到长上下文和新并发会有偏差，需留余量，授权截止时间和真实结算仍独立生效。

[专项测试](../tests/switch_extras/switch_ascend_context_cases.py)使用本地可逆小分词器、独立模板和合成题面，覆盖位置超限、分块预算、整轮超时、缺集、缺少安全判题器、模板导入拒绝和重复候选。测试不产生真实模型性能或质量结果。
