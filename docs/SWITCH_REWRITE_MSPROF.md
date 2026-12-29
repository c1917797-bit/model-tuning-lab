# 用固定批原始请求复核换模前后的热点

每次换模都要按[四档协议](../benchmarks/query_rewrite/README.md)跑原始 `query_rewrite.jsonl`。正式计时覆盖每臂、每阶段、每档的全部 357 行。这里的额外采样只用于解释变化。只拿到采样结果时，四档正式验收都填“未测”。

## 分开预留和采集

1. 用 [inspect 和预检](SWITCH_REWRITE_PREFLIGHT.md)核对原文件、权重、分词器、配置和硬件，再创建[完整验收预留](SWITCH_REWRITE_BUDGET.md)。冻结的三个运行臂都不能启用 Profiling。带 `instrumented=true`、`profiling=true` 或 `mode=msprof` 的普通计划会被拒绝。
2. 另为新模型原生版和优化版定出诊断预算。以下卡纳秒数字仅用于说明参数，实际值取自已审预算和费率。`--overhead-ns` 是每次激活额外预留的采样与导出卡纳秒，`--limit-ns` 是整次诊断上限。不能占用正式验证预留。路径位于私有目录，命令只生成文件。

~~~sh
python -B -X utf8 scripts/switch_loop.py joint rewrite inspect
python -B -X utf8 scripts/switch_loop.py joint rewrite profile-plan ../private/checked.json ../private/price.json --overhead-ns 1000000000 --limit-ns 100000000000000 --out ../private/probe.json
~~~

默认按每档主测**整批**输入 token 总量选最短、下中位和最长组。补测另选含最长单条的组和总量最大的组，去重并保留补位。先冻结位置再看两臂，预热与计量均按轮交替先后。`--mode all` 另采全部 497 组。按默认预热 1 轮、计量 3 轮和两臂计算，共 3,976 次整批调用。正式验收两组对照仍需独立完成。

3. 只有经过另行授权、具备真实引擎和资源硬限额时，调用方才能以 [collect](../scripts/switch_rewrite_probe.py) 接入现有适配器。采集器没有服务发现或启动命令。切换采集方式须重新激活，禁止在正式计时中打开采样。

~~~python
from switch_rewrite_probe import collect

bundle, cost = collect(request, directory, activate, export, timeout_s=120)
~~~

`request` 是上述私有计划对象。`activate` 遵守[引擎契约](SWITCH_REWRITE_CAPTURE.md)，实际状态须独立核实为 `measurement_purpose=msprof`。每次关闭并释放后，`export(sample_sha256, activation_sha256)` 返回同名两个标识、[逐 Rank 文件清单 files](SWITCH_REWRITE_EXPORT.md) 和按 Rank 排列的[校时记录 clocks](SWITCH_REWRITE_CLOCK.md)。保存 `bundle` 为私有目录下的 `rewrite-msprof.json`，CSV 使用相对于该目录的路径。每个激活的导出须覆盖全部被测窗口，不能重复使用活跃导出。校时误差可能跨步、无归属、活跃步无任务、输出漂移、激活不匹配或余款不足均阻止继续。

按每次报价和从激活前到释放后的时长乘卡数取大值，再求和。此项不能证明实际租约、故障或导出全部费用。调用方负责外部超时、硬限额、独立记账和失败留档。文件摘要只能验证一致性。缺少原始导出、时钟证明或可信适配器时，不能推断实际执行。

## 回放与配置选择

~~~sh
python -B -X utf8 scripts/switch_loop.py joint rewrite profile ../private/capture --out ../private/summary.json
python -B -X utf8 scripts/switch_loop.py joint plan ../private/case.json ../private/capture --out ../private/review
python -B -X utf8 scripts/switch_loop.py joint plan ../private/case.json ../private/capture --replay ../private/review
~~~

第一条命令输出的 `rewrite_profile_sha256` 要写到案例顶层，再执行后两条。案例须匹配模型、原生配置、硬件与限制。若案例还绑定预算，两次均追加 `--rewrite-reserves` 及报价册路径。原生运行、输入与分词、权重、批次规则、计量和预热轮数均须匹配。启用该模式的联合计划仍会显示 `fixed_batch_benchmark.validation_complete=false`。不能据此签发服务验收、采纳记录或算子补丁。

- 回放逐次核对预热，计量时剔除预热。主测、补测和四档分别查看两臂的[互斥时间与重叠窗口](SWITCH_REWRITE_EXPOSURE.md)。只有独占时间扣除误差后仍过半，且所有活跃 Rank 一致，才报告主导类型。无法归类的任务、不同批宽冲突或预算超支都会使自动方向选择暂停。移动数据的窗口只能提供访存线索。空档不能直接认定为 CPU 下发开销。
- 可在第一条命令另加 `--sources SITES.json --model MODEL.py`。提供静态映射数组，路径用 `@model`。核对标签、形状、类型和源文件指纹。运行时调用关系、端到端关键路径和可节省时间仍需独立证据。
- 选点仅用新模型原生版的四档主测诊断。每档增加 6 个与并行、KV 缓存、分块、混合调度和 MTP 相关的交互特征。冷启动优先有正向机制或可信正收益先验的配置。没有候选时要求复核。积累两次独立筛选观测后，沿用多任务预测和两步前瞻。优化版与原生版的诊断差异仅用于复盘。

## 离线反例

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_*.py' -k switch_rewrite_msprof -k switch_rewrite_clock -k switch_rewrite_export -k switch_rewrite_exposure -k switch_rewrite_execution -k switch_rewrite_budget
~~~

[测试场景](../tests/switch_extras/switch_rewrite_msprof_cases.py)使用仓内原文、本地微型权重、字节词表、合成调度时钟与 CSV。每臂每轮选 18 组。主测计量每臂 36 组。原生侧 588 个任务段相加 529,200 ns，整批窗口只有 181,740 ns，计算独占 164,700 ns。优化侧通信独占 253,800 ns，窗口 280,740 ns。多 Rank 任务时长相加会夸大占比。上述数字只验证合成时钟守恒。

只交换两臂 CSV 类型，计算主导时选出 8192 的分块候选。通信主导时，旧逻辑会按并列顺序选择无关分块。修正后返回 `profile_review`，要求复核 TP、DP、PP。另有反例验证采样回执改用途标签、重新使用正式回执、换原生运行环境、改批次、丢失文件以及用静态调用位置冒充关键路径均无法通过相应核验。真实采集适配、设备校时、硬限额与实际提速仍待验证。
