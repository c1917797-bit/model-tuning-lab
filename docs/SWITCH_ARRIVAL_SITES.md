# 首字慢请求的源码定位与算子筛选

[首字依赖回放](SWITCH_ARRIVAL_PATH.md) · [用户指定的四档验收](../benchmarks/query_rewrite/README.md) · [当前证据](SWITCH_READINESS.md)

先区分两个问题。原生实现的算子是否值得做替换实验？同一个算子是否解释了候选变慢？即使原生的首字耗时主要落在该算子上，也要独立检查第二个问题。以下流程只适用于带逐请求时钟的离线诊断。它不能填入固定 Batch 1、5、8、16 的正式成绩，也不会把插桩耗时或合成数据写进预测和迁移记录。

## 从计时回执追到实际调用

1. 按[原协议](SWITCH_ARRIVAL_PATH.md)保留独立的 `screen` 与 `instrumented`。计时通过原决策流程核对计划、轮次、请求顺序和输出。只在第二次 [collect](../scripts/switch_joint_evidence.py) 调用传入 `arrival_profile_root` 和 `arrival_site_source`。后者由操作者指定本地 Python 源文件。禁用插桩时沿用原接口。
2. 用 [SiteRecorder](../scripts/switch_rewrite_site_capture.py) 观察已加载的 eager 函数。在真实 CPU launch 内绑定函数和实例。要求同一行的 SiLU 结果确实送入 Mul。记录模型内部张量的形状与类型。把已核实的任务关联交给 `link` 和 `export`。调用时间使用与 host 相同的时间原点和单位。没有直接关联时停止，不能用附近的同名任务猜测。调度器负责同步各 rank、导出任务、提供请求槽以及显式边。观察器不推断设备时间。
3. 每次释放前后由激活持有方整理 `proof["arrival_path"]["site_calls"]`。每项含 `launch_id, observed_ns, label, sha256, line, shape, dtype, device_ids`。只支持 `silu_mul`。在私有回放包顶层添加 `site = switch_rewrite_sites.freeze("silu_mul", model_source)`。源文件按 UTF-8 读取并统一 CRLF。禁止从回执指定的路径加载代码。
4. [核验器](../scripts/switch_arrival_sites.py)按原始 CSV 的设备时间排序索引取回元数据，核对源文件摘要、AST 行、launch 时间、任务直接依赖、形状、类型、物理 rank 和执行步。拆分执行须有 SiLU 到 Mul 的数据边。launch 的请求槽必须与整步一致。漏记非目标请求的门控任务、预热时错行或把另一个 rank 的 Mul 接过来都会拒绝整份回执。文件和时钟仍由采集方负责真实性。

~~~sh
python -B -X utf8 scripts/switch_loop.py joint arrival-path private/bundle.json --exports private/msprof --model-source private/modeling.py
~~~

## 什么时候继续调配置

仅保留目标请求派发到首字的完整依赖。每次逻辑调用计一次，单列设备分段数、每轮调用数和共享调用数。令签名为源码摘要、行号、形状和类型。对每个签名单独把相关任务权重置零，再计算最长路径。竞争路径、其他签名、通信和调度始终保留。记原路径长度为 L，置零后为 R，时钟误差上界为 E。依赖模型内完全消除这些任务的缩短下界为 `max(0, L − R − 2E)`。真实替代实现也有执行成本，不能将此值当作预期提速。超过 32 种签名时只报告计数，撤销界限与推荐。

- `critical_fraction` 以派发后首字窗口为分母。`ttft_fraction` 还包括派发前等待。分别给出上下界。多个 TP rank 同时占用的时间不累加。共享步骤仅报告包含共享时间的结果。
- 两臂每个正式轮次都须以计算为主，所有活跃步都有调用，同一 TP 组的签名计数一致。目标路径须覆盖全部 rank，只有一个兼容签名，且全程为拆分执行。下界还必须超过未解释时间上界。任一臂已融合、多形状、共享、缺证、存在掩盖或时钟不确定性过大，先检查配置与证据。此保守筛选可能跳过正常的多副本或多形状请求。
- 再检查每轮候选贡献下界减去对照贡献上界及对照未解释时间上界。只有三者之差逐轮为正，且首字延迟、关键路径和计算类别增长都复现，才提示 `repeated_site_growth`。这只提供复查线索，仍须单变量对照。

## 复用优先与可撤销交付

只读诊断默认不产生文件。若明确提供已审核的代价目录和全新输出目录，可在本地 CPU 复核候选。

~~~sh
python -B -X utf8 scripts/switch_loop.py joint arrival-path private/bundle.json --exports private/msprof --model-source private/modeling.py --catalog private/catalog.json --operator-out private/cpu-review
~~~

复用[最小代价覆盖](../scripts/switch_graph.py)。若现有实现已能以更低代价覆盖，输出 `review_existing_cover`，不生成算子。只在唯一缺口与已核实的源码位置和输入完全一致时调用[现有生成与回退检查](../scripts/switch_joint.py)。普通模型止于 CPU 参考实现与 `review_patch_binding`。仅仓内已固定摘要的合成小模型可以在此入口构建示例 Monkeypatch，默认关闭，唯一开关为 `MST_GATE_PATCH_ENABLE`。示例缺少生产镜像身份，不能部署。

## 本地复验

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p "switch_arrival_site*.py"
~~~

[测试](../tests/switch_extras/switch_arrival_sites_cases.py)在 CPU 上实际观察小模型的第 16 行。外层输入为 16×8，门控张量为 16×64，打开观察器前后的输出一致。其余时钟、TP 任务和工作负载均由[合成夹具](../tests/switch_extras/switch_arrival_site_fixtures.py)提供。每臂预热一次，三轮正式采集共 120 次调用。目标请求只涉及 24 次，含 48 个计算分段，每轮 8 次调用。

| 合成情形 | 观察与处理 |
|---|---|
| 拆分执行 | 每轮 2 ms 首字中有 1.6796 ms 落在该签名，候选相对对照的增量下界为 −0.1934 ms。可复核原生替换，不能归咎于此调用 |
| 两种形状 | 分别计 12 次，保留各自的路径贡献，停止生成 |
| 通信与计算等长并行 | 去除全部目标任务后通信仍占满该路径，可缩短时间为零 |
| 两臂已融合或仅候选已融合 | 保留执行方式差异，停止重复融合 |
| 候选计算增加 | 每轮候选派发后耗时增加 0.60 ms，已知路径增加 0.55 ms，扣除对照空档后该签名的增量下界为 0.3566 ms |

[反例](../tests/switch_extras/switch_arrival_site_adversarial_cases.py)在重算摘要后仍应被拒绝。旧 APC 汇总缺少这些时钟和关联，不能回填。上线前仍需真实模型与硬件身份、独立的性能和精度对照、各进程激活、禁用、卸载重启及资源释放验证。以上操作均待另行授权。
