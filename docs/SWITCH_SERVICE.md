# 在已核验的 cch910 专用服务上做请求级筛查

`scripts/switch_service.py` 只向已运行的本机 vLLM 端点发送固定的短算术题。它不启停服务，不读取密钥，不绑定或释放 NPU，不调整框架和算子。只在已确认归属的专用服务上运行。独立的投影算子实验不能替代服务实验。

## 先冻结工作负载和选择范围

在完整的 `mode=service` 案例中加入下列 `service` 字段。示例中的别名、端口和路径都需要用本次任务的值替换。准入文件应位于仓库外，先在案例里固定其绝对路径，再生成计划。

```json
{
  "service": {
    "base_url": "http://127.0.0.1:8000",
    "model": "qwen-switch-canary",
    "runtime_sha256": "<现场运行栈记录的64位小写摘要>",
    "active_implementations": ["<已核实的实现标识>"],
    "knob": "max_tokens",
    "control": 64,
    "candidates": [32, 48, 96],
    "repeats": 3,
    "timeout": 30,
    "max_ttft_ratio": 1.05,
    "max_tpot_ratio": 1.05,
    "min_gain": 0.02,
    "admission": "/approved/task-01.switch-admission.json"
  }
}
```

- 仅允许 HTTP、显式端口、字面地址 `127.0.0.1` 或 `[::1]`，可附带 `/v1`。不处理重定向、代理或认证。模型必须与服务别名完全一致。
- 冻结现场运行栈摘要和全部已激活的实现标识，与架构覆盖结果逐项核对。实际激活的实现和选中的覆盖方案不同则不得运行。切换镜像、设备拓扑、模型权重、缓存策略或实现后要重新确认摘要，不能沿用原实验历史。
- 每轮只改变一项。默认 `max_tokens` 取 1–128，`top_k` 取 -1。改用 `top_k` 时可取 -1 或 1–128，`max_tokens` 固定为 64。候选列表须有 1–16 个不同的整数，均不同于对照。归一化特征为 `max(0, value)/128`。
- 每组一次预热和 3–5 次实测，串行无重试，默认 3 次、单次超时 30 秒，至多 120 秒。固定种子 0、温度 0、显式请求关闭思考，按自然终止评分。单个请求的 `max_tokens` 是输出上限，贪心解码可能忽略 `top_k`。如需证明参数实际生效或解释加速原因，须另取运行时证据。

在仓库根目录规划，保留控制台输出的计划摘要和计划中从 0 开始的 `index`。若下轮修改案例，须新建计划和准入文件。

```sh
python -B scripts/switch_loop.py plan CASE.json --out PLAN.json
```

## 确认授权和现场证据

执行前须由操作人核实并提供非密钥准入文件。**运行会在批准的专用服务上先测对照，再测单个候选。默认最多 8 次生成，另有服务身份查询。** 不得使用共享业务服务，不得填入 AWMCP 的验证值。查阅[主机维护](../.agents/skills/chicaihong01-host-maintenance/SKILL.md)和[环境核验](../.agents/skills/ascend-npu-environment-orientation/SKILL.md)，确认 cch910/ma 的直连身份、当前占用、进程到物理设备的对应、服务模型与目标权重、受控请求的设备侧事件和授权窗口。保留可复核的脱敏原始凭据。先核对历史基线是否可比，本协议要求同时段对照。

由操作人在已授权的执行环境提供 `*.switch-admission.json` 常规文件。须为 UTF-8 JSON，最多 8192 字节，不允许符号链接。填满下表全部字段，不得增添其他字段。

| 字段 | 值或来源 |
|---|---|
| `schema`、`node` | `switch-admission/v1`、`cch910/ma` |
| `approved`、`dedicated`、`physical_verified` | 三项均由操作人核实，JSON 布尔值 true |
| `hostname`、`devices` | Linux 执行环境的 `platform.node()` 与实际物理卡号组成的整数数组 |
| `base_url`、`model` | 与计划完全一致 |
| `plan_sha256`、`selected_index` | 计划摘要及本次获准的候选下标 |
| `runtime_sha256` | 与计划一致的已复核环境记录摘要，包含镜像、源码、实际权重及分词器版本、服务设置、设备绑定和缓存状态 |
| `active_implementations` | 与计划 `schedule.active_implementations` 相同的已激活实现列表，按标识排序 |
| `physical_evidence_sha256` | 本次已核验的设备执行凭据摘要 |
| `model_card_sha256` | 经审查的服务模型卡摘要，计算方式见下文 |
| `valid_from`、`valid_until` | 带时区的 ISO 8601 时间，如 `2026-12-29T15:00:00+08:00`，有效期最长一小时 |

摘要均使用 64 位小写十六进制 SHA-256。经操作人授权，在专用端点执行以下只读查询获取模型卡摘要。它只覆盖别名、根路径、父模型和上下文上限，不能证明权重版本或设备执行。每组开始前会核对该摘要，并要求剩余窗口至少为 `(repeats + 4) × timeout` 秒。

```sh
cd scripts
python -B -c "import switch_probe as p; print(p.request(p.endpoint('http://127.0.0.1:8000'),30,'qwen-switch-canary'))"
cd ..
```

## 执行与复核

在经过批准的主机上执行，输出文件名不可重复。回放需要原计划、同一案例及完全相同的已审准入内容。保留计划与回执的独立摘要；文件来自可信受控路径这一点须由操作人核实。回放检查内容和时间一致性，不能为伪造的批准文件或回执提供真实性证明。

```sh
python -B scripts/switch_loop.py service-run CASE.json PLAN.json --out RECEIPT.json
python -B scripts/switch_loop.py observe CASE.json PLAN.json RECEIPT.json --out UPDATE.json
```

`service_result` 返回回执摘要 `evidence`、判定 `status`、原因和数值。两组必须在授权窗口内串行完成，模型卡、输入输出长度、回复摘要等均匹配。质量筛查为去除首尾空白后与参考值完全一致且正常停止。预热排除在性能统计外。TTFT、TPOT 取实测最近秩 p95；TTFT 从请求开始到首个可见内容块，TPOT 取首末可见内容块的时间差除以生成 token 数减一。两者受流式分块和网络缓冲影响。吞吐用生成 token 总数除以串行请求总耗时。

`gain` 为候选相对对照的吞吐提升比例。`margins` 依次为 TTFT 上限比减实测比、TPOT 上限比减实测比、吞吐增益减目标值、正确率减 1。四项非负才可记作 `accepted`。触发质量或指标阈值为 `rejected`，通信或协议错误为 `failed`，不可比时为 `inconclusive`。缺少可比数据时两个数值字段均为空，不应用零填充。无论结论为何，`deployment_permitted` 恒为 false。

一个固定短题的请求筛查不能证明模型质量、NPU 端到端加速、服务稳定性或跨代换模效率。后续须分别执行[性能证据协议](../.agents/skills/ascend-benchmark-evidence/SKILL.md)和[完整质量协议](../.agents/skills/ascend-model-quality-evaluation/SKILL.md)。
