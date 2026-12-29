# Query Rewrite 固定批配对采集

按[逐事件校验约定](SWITCH_REWRITE_WORKER_GUARD.md)对四档逐一复核。生成期间也要保持采样设置、缓存、运行臂和实际读取器一致。已过期的任务不能再读取新的事件或 Rank 步骤。重新预检并重测两臂，避免把不同版本采集器的开销混入对照。

[采集器](../scripts/switch_rewrite_capture.py)只接受调用方显式传入的可信本地引擎。它不读插件路径、不加载模型、不分配设备、不发网络请求。离线引擎的逐 token 测量和 CPU 回调测试分开报告，都不能代替在线服务验收。

## 接入方式

引擎采集使用[核对过分词、权重与容量的计划](SWITCH_REWRITE_PREFLIGHT.md)。普通 `plan.json` 只能用于规划。采集前在独立的可用性检查中确认每个后端都能提供真实的输入 ID 和逐 token 事件。

~~~python
from switch_query_rewrite import collect, report

front = collect(plan, activate, timeout_s=120)
tail = collect(plan, activate, section="coverage")
if report(plan, front, tail)["ready_for_old_best"]:
    prior = dict(prior=front, prior_coverage=tail)
    comparison = collect(plan, activate, **prior)
    comparison_tail = collect(plan, activate, section="coverage", **prior)
    comparison_report = report(plan, comparison, comparison_tail, **prior)
~~~

[统一入口](../benchmarks/query_rewrite/README.md)从仓内原文件重建完整的 `request_sha256 → question` 映射。逐条对原始字符串的 UTF-8 字节计算 SHA-256，与 `plan.prompts` 核对。保留所有空格、换行和 ChatML 边界，禁止再次套用聊天模板。两个请求即使原文相同，也按计划中的独立请求编号处理。

对于 357 条原文，主测选取能被 1、5、8、16 同时整除的 320 条，四档分别为 320、64、40、20 个完整批次。其余 37 条单独使用 `coverage`，四档分别补入 0、3、3、11 条主测前缀请求。补位保持调度宽度，但不能并入主测或算作新样本。实际顺序由冻结计划决定，采集器不会重新抽样。

每档按计划先预热再独立重复，预热与实测都保留明细。第一轮 `new_native` 在前、`new_optimized` 在后，下一轮反转，按轮交替。每臂每轮有独立激活和释放。第二阶段传入完整的第一阶段主测和补测回执，采集前重新验证门槛，通过后才允许以 `old_best` 对照 `new_optimized`。补测不能单独解锁第二阶段。建议两阶段在同一采集进程执行，保持单调时钟的共同时间原点。重启后时间原点变化的回执不能靠手工平移时间戳拼接。

## 引擎回调契约

`activate(name, arm_spec, sample_sha256)` 返回上下文管理器，进入时提供 `(proof, generate)`。调用方负责加载匹配的引擎或切换至已就绪的运行实例，独占该臂的请求通道，复核生效参数，清空在途请求，禁用前缀缓存，必要时同步引擎。关闭阶段必须排空流并释放该臂，即使校验异常也要执行清理。若每次重启会丢失编译状态，单独记录该影响，不能将计入首次编译的批次称为稳态。

| `proof` 字段 | 说明 |
|---|---|
| `arm_sha256` | 按实际生效的运行参数核实并返回 `switch_trial.digest(arm_spec)` |
| `settings_sha256` | 经过预检时必填。用实际生效的 14 轴配置和分块开关调用 `switch_rewrite_preflight.settings(cfg, chunked_prefill)`。进入、每批后与释放时须一致 |
| `sample_sha256` | 回传本次采集器创建的唯一编号 |
| `measurement_purpose` | 带执行轨迹时必填。核对实际采集状态，正式计时固定为 `benchmark`，[另采的诊断](SWITCH_REWRITE_MSPROF.md)固定为 `msprof`。进入、每批后与释放时须一致 |
| `activation_sha256` | 本次独立激活报告的非零摘要，不得复用模型、样本或历史激活身份 |
| `quiescent` | 进入、每批结束和退出时均为真，保证无外部流量和残留排队 |
| `prefix_cache`、`apply_chat_template`、`add_special_tokens` | 均为假，避免二次添加边界标记 |
| `released` | 进入时为假，完整释放后在同一个字典中改为真 |
| `peak_bytes` | 退出前写入各卡峰值字节数列表。仅 `cpu_diagnostic` 填 `None` |
| `read_execution` | 正式引擎在激活时提供的函数。按组号从 0 开始读取已冻结的[逐步证据](SWITCH_REWRITE_EXECUTION.md)，不得用计划重建 |

带执行轨迹时，采集器用运行臂摘要、用途和一次性 `sample_nonce` 重算样本标识，逐组执行证据也绑定该标识。实际回调应独立确认采样器状态。摘要只检查一致性，不能证明引擎自报属实。历史回执缺少用途、轨迹或预检版本不符时，用原版本保留复核结论，重新预检后另行采集，不补写字段。

`generate(texts, options, deadline_ns)` 在一次调用中接收整批原始字符串元组，按槽位 0 起编号。必须作为一批同时提交，有足够并发容量，不以逐条同步请求或错峰工作队列代替固定批。参数为计划的 `max_tokens`、`temperature=0`、`seed=0`、`ignore_eos=False`。不能修改选项。截止时间为 `time.perf_counter_ns()` 的绝对纳秒数，超时按批计算。阻塞调用必须由引擎自己遵守截止时间和取消协议，采集器不能强制中断不返回的调用。

开启轨迹核对时，`options["request_sha256"]` 额外给出本批按槽位排列的请求标识元组，用于关联引擎内部调度，不传入采样参数。采集器从自己的时钟为每枚输出记下 `visible_ns`。读取轨迹在收到最后一个结束事件后进行，仍须遵守同一批次的截止时间。轨迹核验不计入整批生成时延，其占用的时间由外层租约覆盖。

生成器实时迭代两类事件，批内可以交错，单个槽位只能结束一次。

~~~python
yield {"index": i, "token_id": token_id}
yield {
    "index": i,
    "prompt_sha256": actual_prompt_sha256,
    "input_ids": actual_unpadded_input_ids,
    "input_tokens": actual_input_count,
    "finish": "stop",
    "empty": False,
    "cached_tokens": 0,
}
~~~

逐 token 返回非负整数 ID。结束时提供实际输入摘要和引擎计得的输入长度，`empty` 标记可见回答是否为空，`cached_tokens` 必须为整数零。正常结束用 `stop`，达到上限用 `length`。未产生任何输出而终止的请求用 `prefill`，错误用 `error`，保留已经产生的 token。无 token 的请求须标为空，首末 token 时间留空。主动只做预填充不属于该工作负载。

提供经过预检的计划时，每条结束事件都要返回该槽位在模型输入处的真实 `input_ids`，去掉纯填充，保留所有实际特殊标记。不能按原文重新分词来替代实收序列。采集器在收到事件时留取副本，批次计时结束后核对词表边界和完整 ID 摘要，回执只保留摘要。无预检的旧 CPU 诊断契约不传此字段和 `settings_sha256`。达到生成上限的回答即使标成 `stop` 也单列触顶，不按自然结束放行。

## 时钟、隐私和核验

从每批提交之前的单调时钟起算。采集器在收到首 token、末 token 和结束事件时记录同一时钟的绝对纳秒值。只有一个 token 时首末时间相等。引擎激活、释放及输出 ID 摘要计算位于本批计时之外，输入分词和流事件传递开销在计时内。收到全量结果后再拆成事件会使首 token 时间失真，因此拒绝直接返回缓冲数组，调用方还须确认迭代器真正实时。计时反映本地引擎端到端观察值，无法据此拆出设备算子时间。

采集完成后调用[独立回放校验](../scripts/switch_rewrite_metrics.py)，仅返回通过结构检查的回执。回执含身份摘要、长度、计时、终止状态及峰值，不保存原文、答案或逐 token ID。保留显式错误事件。超时、流不完整、缓存命中、身份变化、激活或释放失败会整体中止，不自动重试或丢掉不利轮次。引擎异常可能夹带原文，采集器向外返回通用错误，诊断日志由受信任的运行方私下保管。

仅用记录无法独立证明真实设备、模型、调度、激活和禁缓存。实际使用需另行查验生效报告与原始执行证据。此处没有服务吞吐、质量或部署结论。

## CPU 回归

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_rewrite_capture_cases.py' -v
~~~

[测试](../tests/switch_extras/switch_rewrite_capture_cases.py)使用 80 条合成主测输入和补测输入，由本机 CPU 回调对字节执行确定性计算。测试读取真实单调时钟，保留预热、重复、交错和释放过程，检查伪造时间、错配、超时、缓存、错误终止和释放失败。该回调没有加载推理模型，其耗时只用于检查采集协议。
