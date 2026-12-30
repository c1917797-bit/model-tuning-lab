# 接入固定批引擎

[适配器](../scripts/switch_rewrite_engine.py)供已经取得授权的本地引擎调用。调用一次仅采集[整项预算](SWITCH_REWRITE_TASK.md)核准的下一段，返回原有格式的回执。它不负责申请卡、登录、加载插件或提供具体的设备后端。一次离线引擎实验也不能代替在线服务验收。

## 调用

先完成[三臂预检](SWITCH_REWRITE_PREFLIGHT.md)，检查 `scope=offline_engine`、`engine_inputs_checked=true`。准备[采集契约](SWITCH_REWRITE_CAPTURE.md)所列的 `plan`、`price`、`limit_ns`、`task_manifest`、`task_sha256` 和已有回执、账本等参数。正式引擎不能用 CPU 诊断记录替换。这段代码在已审核的运行器内部执行。

~~~python
from switch_rewrite_engine import collect_next

receipt = collect_next(factory=open_handle, audit=save_private_record, **inputs)
~~~

`inputs` 沿用 `switch_rewrite_budget.collect_next` 除 `activate` 外的参数。预算或任务校验失败时不调用工厂。四段顺序为新原生与新优化的主测、补测，再做旧最优与重新运行的新优化的主测、补测。每段都按 Batch 1、5、8、16 单独采集。完成一段并核实现场释放后，将回执、租约原件和独立摘要追加到账本，再决定是否继续。

## 运行器接口

`open_handle(name, sample_sha256)` 返回尚未激活的独立句柄。工厂只收到臂名和本次样本编号。启动前由调用方核对授权窗口、独占权、统一时钟、取消能力、代码版本和回退条件。句柄必须在 `start()` 中激活，启动中途失败时 `release()` 也必须能清理。只操作本任务的资源。

1. `start()` 清空残留请求并返回同一个实时状态字典。运行器独立读取实际生效的参数。适配器用计划校验，禁止把计划复制成实测。字段如下。

   | 字段 | 实收值 |
   |---|---|
   | `arm` | 与预检臂同结构的模型、分词器、运行时、硬件、卡数及适用的附加身份 |
   | `config`、`chunked_prefill` | 完整生效配置和独立布尔开关。按 `switch_rewrite_preflight.settings(config, chunked_prefill)` 计算设置摘要 |
   | `sample_sha256`、`measurement_purpose` | 本次编号及 `benchmark` |
   | `prefix_cache`、`apply_chat_template`、`add_special_tokens`、`profiling`、`released` | 均为布尔假 |
   | `quiescent` | 激活和批间为真，仅允许生成期间为假 |
   | `ranks` | 按全局 Rank 编号排列，含所有 DP、PP、TP 参与者 |
   | `activation_sha256` | 运行器对上面全部字段用 `switch_trial.digest` 计算的值，供逐组执行轨迹绑定 |

   每个 Rank 上报 `rank`、`replica`、`stage`、`lane`、`quiescent=true`、`sample_sha256`、`arm_sha256`、`settings_sha256`、`before_sha256` 和 `activation_sha256`。臂摘要由实际身份按 `digest(arm)` 计算。最后两项分别为切换前可恢复状态的摘要和该 Rank 独立激活原件的摘要。后者需要绑定本次激活，不能复用静态模型或运行时摘要。

2. `generate(texts, options, deadline_ns)` 同步提交完整一批，返回[逐 token 事件和完成事件](SWITCH_REWRITE_CAPTURE.md#引擎回调契约)的实时迭代器。完成事件包含实际送入模型的无填充输入 ID。引擎负责遵守绝对截止时间和取消阻塞调用。生成失败时适配器关闭可关闭的流，并进入释放流程。采集器使用自身单调时钟，时延包含逐事件状态复核开销。

3. `read_execution(index)` 从 0 开始按组读取真实的[调度轨迹](SWITCH_REWRITE_EXECUTION.md)。每组绑定本次样本和激活，Rank 拓扑与启动一致。读取也须遵守当前批的截止时间。不得按预期分块或令牌数补造调度步骤。

4. `release()` 排空流、恢复原状态并释放本臂，返回含 `sample_sha256`、`activation_sha256`、`quiescent=true`、`released=true` 和 `ranks` 的独立字典。每个 Rank 按原顺序返回 `rank`、本次 `activation_sha256`、`released=true`、实测 `peak_bytes`、释放原件 `release_sha256` 和恢复后的 `after_sha256`。后者必须等于启动前的 `before_sha256`。证据缺失、峰值无效或回退不一致时中止后续采集。

5. `save_private_record(record)` 在每次有效激活及释放校验后持久保留 `start`、`end`、臂名、适配器与任务摘要和该臂的 `completed`。已激活但采集中断且成功释放时也写入，标记为假。写入失败会停止采集。启动或释放证明本身无效时，运行器必须另存原始错误与释放记录，按失败账本核算，不能继续占卡重试。

摘要只能核对一致性。调用方须独立保存并核验各进程原件、真实输入与调度来源、租约和释放状态。涉及本地运行时改动时另按 [Monkeypatch 交付协议](../.agents/skills/runtime-monkeypatch-delivery/SKILL.md)验证关闭、激活、精度、性能和卸载回退。

## 同步本地 vLLM 的生成回调

当已审核的运行器提供同步逐步接口时，可以在句柄的 `start()` 中调用[生成适配器](../scripts/switch_rewrite_vllm.py)。只替换该句柄的 `generate` 方法，正式试验仍从上面的 `collect_next` 启动。下面的变量由受信运行器提供。代码不导入 vLLM，不创建模型或服务。

~~~python
from switch_rewrite_vllm import bind

self.generate = bind(
    engine, sampling_factory,
    encode=tokenizer.encode,
    sample_sha256=sample_sha256,
    stop_ids=actual_stop_ids,
)
~~~

- `actual_stop_ids` 应从已加载的模型和分词器核对。若运行臂有 `stop_contract`，先对照其 `stop_ids`。使用 `encode(text, add_special_tokens=False)` 的 ID 序列或结果的 `.ids`，直接提交 `{"prompt_token_ids": ids}`，不重套模板。每个物理行号保留独立请求，原文相同也不合并。
- `sampling_factory` 接受关键字参数 `n=1`、`seed=0`、`temperature=0.0`、`min_tokens=0`、`max_tokens`、`ignore_eos=False`、`detokenize=True`、`stop_token_ids`。采样对象须能读回上述字段，`stop` 为空且 `output_kind` 的名称为 `CUMULATIVE`。运行器独立核查内部实际采样状态，特别是引擎自行复制、改写参数时。
- 独占引擎以 `has_unfinished_requests()` 返回布尔状态。所有槽位经 `add_request(request_id, prompt, params)` 提交后才首次调用 `step()`。请求编号由本次样本 SHA-256、批次随机值、物理行请求 SHA-256 用冒号相连，可据此关联实际运行轨迹。引擎必须保留该编号。适配器不生成任何 Rank 记录。
- `step()` 每次返回列表或元组，允许无输出的预填充步。每个 `request_id` 每步最多出现一次，须报告实际 `prompt_token_ids`、`num_cached_tokens=0`、布尔 `finished` 和一个 `outputs[0]`。序列索引为零，累积 `token_ids` 每次恰好新增一枚，`text` 为本次可见文本。自然结束须有 `finish_reason="stop"` 和终止 ID。触顶的 `"length"` 单独保留。一次返回多个新 token、仅提供最终文本、隐藏终止 ID 或缺失实收输入的后端不适用此受限路径。
- 关闭流、超时或异常时，逐个调用 `abort_request(request_id)`，只取消本批仍待处理的请求。取消失败仍尝试余下请求并报错，外层句柄继续负责释放与核验。同步阻塞调用的强制超时须由实际运行器或任务所有者保障。

该接口未在指定版本的 vLLM 或物理设备上实测。它只负责按步生成和核对事件，无法证明底层没有缓冲或已同步入批。实际接入还须检查调用签名、逐步事件可见性、句柄实时状态、逐 Rank `read_execution` 以及独立退出证明。生成适配器的源文件摘要应随运行时身份一并审核。

## 离线回归

运行 `python -B -X utf8 tests/switch_extras/switch_rewrite_engine_cases.py -v`。测试用内存句柄接入原有单臂采集器，隔离预算准入，另测拒绝路径。运行 `python -B -X utf8 tests/switch_extras/switch_rewrite_vllm_cases.py -v` 核对同步逐步接口、输入与采样漂移、缓冲拒绝和取消范围。两组测试均不生成正式结果。
