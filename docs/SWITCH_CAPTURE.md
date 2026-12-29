# Batch 16 流式请求采样

`scripts/switch_capture.py` 把调用方提供的流式请求和激活证据转换为 `paired-stream-v1` 回执，沿用 `switch_tuning.evaluate` 和 `switch_tuning.plan`。模块没有网络客户端、设备发现、模型加载、服务管理或自动取卡代码。运行以下测试只会在 CPU 上创建线程并传递本地整数事件。

```sh
python -B tests/switch_extras/switch_capture_cases.py -v
```

## 接入方式

由可信控制器直接提供两个 Python 回调。不从配置、历史报告或下载的脚本动态加载函数。调用方负责核验设备归属、批准的运行时、实际权重与分词器、完整输入输出协议、激活证据、回退和独立超时保护。

```python
from switch_capture import collect, verify_capture
from switch_tuning import plan

decision = plan(case, history)
if decision["next_action"] == "screen":
    name = decision["selected"]
    receipt = collect(case, name, reference, activate, stream,
                      history=history, timeout_s=30, max_requests=4096)
    result = verify_capture(case, name, receipt)
    next_decision = plan(case, [*history, receipt])
```

真实任务首先从本次批次的参考文件建立 `case`，不得把 CPU 样例的测量改名导入。协议必须为 `paired-stream-v1`，`target.batch` 固定为 16，`target.input_tokens` 是逐请求输入长度，`target.output_tokens` 是输出上限。模型、架构、TP、设备、框架、工作负载、参数空间和质量下限见 `switch_tuning.check_case`。运行时摘要由独立核验得到。控制器检查 `plan` 选中项和试验预算，先使用全部同域历史回执进行复核。因失败未形成回执的尝试须由外层任务日志另行计数，采样器不会自动重试。

`reference` 是按冻结顺序排列的 16 个字典，每个只含唯一 `id`、`prompt_sha256`、`answer_sha256`。使用 `switch_trial.digest` 对参考答案的完整输出 token ID 整数列表取摘要，对参考列表取摘要填入 `case["dataset_sha256"]`。输入摘要使用调用方冻结的规范化规则，流式请求回执必须从实际提交的输入计算。参考答案不得从当前候选返回值反推。

## 激活和单请求流

- `activate(arm, config, sample_id)` 返回上下文管理器。进入时应用本次参数并验证激活，退出时负责撤销及释放，异常也须恢复。返回字典包括 `sample_id`、`activation`、`runtime_sha256`、`proof_sha256`。其中 activation 必须是实际生效的四项配置，proof 是包含本次 sample_id 的独立激活报告的 SHA-256。回执不保存原始报告。采样器检查绑定字段、摘要格式及重复使用，不能独立证明报告真实性或物理执行。
- `stream(request_id, sample_id, deadline_ns, cancel)` 由 16 个工作线程并发调用。它按 request_id 选择已冻结的实际输入。每生成一个可单独计时的 token，产出一个 `{"token_id": 42}` 形式的字典，值为非负整数。最后只产出一个含 `id`、`sample_id`、`input_tokens`、`prompt_sha256`、`finish` 的终止事件，然后结束迭代。不要把一个合并的文本块拆成虚假的逐 token 到达事件。只有块级时间时请另设协议。
- `deadline_ns` 基于本机 `time.perf_counter_ns()`，不是 UTC 时刻。请求实现应使用剩余时间约束自己的阻塞 I/O，并响应 `cancel.is_set()`。有线程失败或超时，控制器会设置取消标志，等待全部回调退出，再交还外层服务控制权。Python 线程无法强止不合作的调用，须对真实服务另设进程级超时。激活和回退也由外层控制器限时。

## 计时与判定

每组 16 个线程通过同一个栅栏同时放行，放行瞬间取一次单调时钟。逐请求记录从该时刻到首个 token、最后一个 token 和终止事件的毫秒数。线程调度等待计入首 token 时延。回执按原请求顺序排列，因此即使请求乱序完成，也能逐条比对。

| 指标 | 统计口径 |
|---|---|
| TTFT | 16 条请求的首 token 时延最近秩 p95，即本批最大值 |
| TPOT | 每条先算 `(last_ms-first_ms)/(tokens-1)`，再取批内最近秩 p95 |
| 吞吐 | 全批输出 token 总数除以最晚结束请求的 `end_ms/1000` |
| 质量 | 完整答案 token ID 与冻结参考摘要完全一致的比例 |

对照与候选按 AB、BA 轮换，先做一组完整预热对，再做 `repeats` 对。性能统计排除预热，最终取各批指标的中位数。质量和终止检查包含预热。每次收集最多 `2 × 16 × (1 + repeats)` 个请求，默认上限 4096。例如三次重复合计 128 个请求。

少于两个 token、缺失完成事件、计数越界、重复终止、输入错位、超时或激活不符均中止，不形成可评分的半批回执。正常停止使用 `stop`，达到长度上限保留 `length`。长度截断、参考质量失败、输出或长度漂移会进入 `hard_failures`，不会为优化器提供数值标签。持久化时保留回执及独立激活报告的受控引用。重新导入先执行 `verify_capture`，通用 `evaluate` 仅检查共用的性能与质量契约。该结果不授予部署许可。
