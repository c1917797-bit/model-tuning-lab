# 用固定批原始请求复核换模前后的热点

每次换模都要按[四档协议](../benchmarks/query_rewrite/README.md)跑原始 `query_rewrite.jsonl`。正式计时覆盖每臂、每阶段、每档的全部 357 行。这里的额外采样只用于解释变化。只拿到采样结果时，四档正式验收都填“未测”。

## 分开预留和采集

把采样结果送入联合筛选时，保留用于回放的原始目录和摘要。四档验收按[三类记录核对](SWITCH_REWRITE_SEPARATION.md)追溯前序失败、完整诊断及正式回执。即使为同次执行换了用途标记，也须检查原始随机标识和逐组执行记录。

以下不含 `--budget-sha256` 的示例只供估价和离线复核。真实采集前必须按[同一额度跨次核账](SWITCH_REWRITE_PROFILE_SERIES.md)重新生成绑定预算的请求，执行 `profile-balance` 并独立确认历史。此前版本的计划和回执需在原版本下回放。更新采集脚本后须重新预检。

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

bundle, cost = collect(request, directory, activate, export, timeout_s=120,
                       clock_sha256=verified_clock_sha256,
                       history_sha256=independently_checked_history_sha256)
~~~

`request` 是上述私有计划对象。`activate` 遵守[引擎契约](SWITCH_REWRITE_CAPTURE.md)，实际状态须独立核实为 `measurement_purpose=msprof`。每次关闭并释放后，`export(sample_sha256, activation_sha256)` 返回同名两个标识、[逐 Rank 文件清单 files](SWITCH_REWRITE_EXPORT.md) 和按 Rank 排列的[校时记录 clocks](SWITCH_REWRITE_CLOCK.md)。保存 `bundle` 为私有目录下的 `rewrite-msprof.json`，CSV 使用相对于该目录的路径。每个激活的导出须覆盖全部被测窗口，不能重复使用活跃导出。校时误差可能跨步、无归属、活跃步无任务、输出漂移、激活不匹配或余款不足均阻止继续。

每次使用独立私有目录，在首次激活前保存计划。采集器按每次报价和从激活前到释放后的时长乘卡数取大值。无论成功或中止，按[独立采样核账](SWITCH_REWRITE_PROBE_USAGE.md)复核日志、实际租期及清理费用。完整包需保留 `journal`，真实采样用于选点前必须同时提供 `leases`。超支、缺失或中断都不自动授权重试。调用方仍负责外部超时、硬限额、历史扣费和独立资源账单。文件摘要只能验证一致性。

## 同一激活的主机依赖

建议在调用方能够取得真实下发关联、工作线程时钟和逐请求完成依赖时，额外声明 `--host-events`。示例数字仅用于说明参数，真实额度须另行审批，包含额外采集成本。

~~~sh
python -B -X utf8 scripts/switch_loop.py joint rewrite profile-plan ../private/checked.json ../private/price.json --host-events --overhead-ns 1000000000 --limit-ns 100000000000000 --out ../private/host-probe.json
~~~

采集调用方用[同进程记录器](SWITCH_REWRITE_HOST_CAPTURE.md)记录各组真实的排队、下发、调度、编译、同步以及边。另一个进程或节点的时钟需要独立证明已与该单调时钟对齐。按[依赖校验契约](SWITCH_REWRITE_HOST.md)取得每个物理 Rank 在本次激活的排序索引。重名或无法区分的事件不能按邻近时间分配。异步执行中下发调用返回前设备可能已启动，不能把完整调用区间硬接成前驱。缺少能证明提交时刻的更细记录时，保留未归因状态。

在 `export` 回调中，先建立原有的采样和激活标识、文件清单及校时记录组成的 `spec`。由实际运行方按组提供 `recorders` 和独立验证过的 `correlations`。调用方和采集器都要核对合成标识。下面的片段没有启动引擎的功能。

~~~python
from switch_rewrite_chain import bind

assert len(recorders) == len(correlations)
groups = [rec.export(ids) for rec, ids in zip(recorders, correlations)]
spec["dependencies"] = bind(spec, groups, synthetic=synthetic)
~~~

`joint rewrite profile` 与 `joint plan` 仍使用下方的回放入口。新计划会冻结 `host_events`、依赖校验器和采集器版本。历史计划应在原版本复核。禁止为了通过新版本的检查给旧事件补写依赖。启用该选项后，任何一次预热或补测缺失依赖、设备事件重复认领、时钟误差下边可能逆序、请求提前结束，都会停止复核。未启用时只报告设备暴露时间，主机时间保持未知。

- `host_events_checked` 表示逐组一致性检查完成。查看 `device_dominant` 与 `chain.dominant` 分别了解设备窗口和依赖图的主导项。每个激活只在本组窗口内计算[所有并列关键路径的时间边界](SWITCH_CHAIN_BOUNDS.md)。各组串行，独立累加上下界。组间等待、预热与补测不进入主测。
- `chain.by_kind` 给出各类时间范围、计时误差和移除该类后重新求解的假设缩短量。给最强竞争者加上全部未解释时间与误差后，领先者下界仍严格更高才采纳。存在未知设备任务时停止自动归因。各类别的下界不能当作唯一一条可加总路径。两臂按 `change.chain_delta` 比较，范围重叠时保留 `unresolved`。算子名称与静态源码匹配仍不能证明该行被执行。
- 主测四档一致时，每档再把下发、图编译、调度、队列及同步与图模式、并行和分块交叉编码。原生侧下发主导时可试开启 Graph，图编译主导时可试关闭，调度主导时可试更大的分块或令牌预算。只有队列或同步线索时需复核流量和等待对象。独立观测仍由筛选流程提供。不会由这些事件直接触发算子生成或部署。
- [集成反例](../tests/switch_extras/switch_rewrite_chain_cases.py)保留同一批原文、同一批设备事件。仅看设备时两臂均无法确定主因。加入合成依赖后，原生臂主测 901,740 ns 中下发为 716,400 ns，另一臂 1,000,740 ns 中调度为 716,400 ns。选点仅改 Graph。该反例验证诊断方向和未知时的处理，数字没有真实性能含义。

## 运行时调用点与显存等待

有完整的主机下发证据后，可按实际问题分别添加 `--runtime-site silu_mul --model MODEL.py` 或 `--allocations`，也可同时使用。两者都要求 `--host-events`，默认关闭。计划只冻结选项和源码摘要。下方首行在采集前执行，后两行用于另行授权采集后的复核。示例卡纳秒仅展示参数。真实费率须覆盖打点开销。

~~~sh
python -B -X utf8 scripts/switch_loop.py joint rewrite profile-plan ../private/checked.json ../private/price.json --host-events --runtime-site silu_mul --model ../private/MODEL.py --allocations --limit-ns 100000000000000 --overhead-ns 1000000000 --out ../private/runtime-plan.json
python -B -X utf8 scripts/switch_loop.py joint rewrite profile ../private/capture --model ../private/MODEL.py --out ../private/runtime-report.json
python -B -X utf8 scripts/switch_loop.py joint plan ../private/case.json ../private/capture --model ../private/MODEL.py --catalog ../private/catalog.json --out ../private/runtime-review
~~~

采集调用方将同一个本地文件作为 `collect(..., model_path=path)` 的参数。采集器只读取源码，不按文件名导入模型。冻结和回放都需原始 `MODEL.py`。核对回放摘要后，将 `rewrite_profile_sha256` 写到案例顶层。每次复核原始文件。不要把汇总、源码片段或设备编号作为独立的运行凭证。

- **定位调用行**。使用[线程局部观察器](SWITCH_REWRITE_SITE_CAPTURE.md)记录实际门控调用。每组在封存主机图后写入 `group["site_calls"] = sites.export(group)`。无目标调用时显式提供空列表。触及目标的所有设备段都要有对应记录。真实输入形状和类型、源码行、源码指纹、同一物理 Rank、步骤、唯一直接下发和观察时钟全部匹配才计入。缺少原生侧主测样本会拒绝整份回放。保留调用次数和设备段数，按 Prefill、Decode 和混合步分别统计。
- **区分融合标签与分离执行**。已有明确的 SiluMul 标签时按设备段核对。若设备分别执行 SiLU 和 Mul，除以上条件，还要有实际 SiLU → Mul 数据依赖。SiLU 为一元输入，Mul 的两个操作数须同形同类型。两段计作一次逻辑调用，原始设备时间和两条物理事件都保留。任何孤立的 SiLU 都需要额外排查，不能按相邻时刻或相同形状拼接。
- **复用现有代码生成器**。只有四档原生主测都支持同一明确热点，各档可缩短链长的保守下界均大于零，且源码、图节点和目录匹配时才进入算子候选检查。检查点不同、形状混杂、存在并列替代路径或预算超支时保留人工复核。缺少目录时只输出定位和待审项。只有仓内精确匹配的合成门控样例会自动生成 CPU Monkeypatch 包并跨进程测试。其他匹配项可生成 CPU 参考算子，保留绑定审核。独立诊断禁止通过 `--binding` 或策略把补丁直接列入运行候选。
- **确认显存阻塞**。使用[分配账本](SWITCH_REWRITE_ALLOCATION.md)，在每组原始图上附加 `allocation_waits` 数组。只有覆盖整个同步区间的分配阻塞、当时活跃字节不足、实际释放、重试成功、同卡消费及账本连续性都通过检查，才将这段时间从 `sync` 改为 `capacity`。空数组保持普通同步，冲突记录被拒绝。读取 `max_shortfall_bytes` 与 `critical_lower_ns`，不能将各卡累计等待直接作为整批收益。冷启动按相对原生版的预测余量增量与最大单笔缺口比较，候选仍需通过配置和 KV 容量校验。这项假设无法代替实机重试。

建议在仓库根目录运行以下本地反例。测试使用原文和小型测试词表，设备导出和分配时钟均为人工构造。[自动化用例](../tests/switch_extras/switch_rewrite_sites_cases.py)还覆盖临界链阻断、错误源码、跨步关联、重复申请、遗漏回执和禁用恢复。

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_*.py' -k switch_rewrite_sites -k switch_rewrite_site_capture -k switch_rewrite_allocation -k switch_attribution
~~~

## 回放与配置选择

~~~sh
python -B -X utf8 scripts/switch_loop.py joint rewrite profile ../private/capture --out ../private/summary.json
python -B -X utf8 scripts/switch_loop.py joint plan ../private/case.json ../private/capture --out ../private/review
python -B -X utf8 scripts/switch_loop.py joint plan ../private/case.json ../private/capture --replay ../private/review
~~~

第一条命令输出的 `rewrite_profile_sha256` 要写到案例顶层，再执行后两条。案例须匹配模型、原生配置、硬件与限制。若案例还绑定预算，两次均追加 `--rewrite-reserves` 及报价册路径。原生运行、输入与分词、权重、批次规则、计量和预热轮数均须匹配。启用该模式的联合计划仍会显示 `fixed_batch_benchmark.validation_complete=false`。不能据此签发服务验收、采纳记录或算子补丁。

- 回放逐次核对预热，计量时剔除预热。主测、补测和四档分别查看两臂的[互斥时间与重叠窗口](SWITCH_REWRITE_EXPOSURE.md)。仅看设备时，只有独占时间扣除误差后仍过半，且所有活跃 Rank 一致，才报告主导类型。无法归类的任务、不同批宽冲突或预算超支都会使自动方向选择暂停。移动数据的窗口只能提供访存线索。空档不能直接认定为 CPU 下发开销。
- 可在第一条命令另加 `--sources SITES.json --model MODEL.py`。提供静态映射数组，路径用 `@model`。核对标签、形状、类型和源文件指纹。运行时调用关系、端到端关键路径和可节省时间仍需独立证据。
- 选点仅用新模型原生版的四档主测诊断。每档增加 6 个与并行、KV 缓存、分块、混合调度和 MTP 相关的交互特征。冷启动优先有正向机制或可信正收益先验的配置。没有候选时要求复核。积累两次独立筛选观测后，沿用多任务预测和两步前瞻。优化版与原生版的诊断差异仅用于复盘。

## 分块和解码如何进入选点

[分析器](../scripts/switch_rewrite_diagnosis.py)从新原生臂的独立采样取数。对每档主测先把[逻辑工作量](SWITCH_REWRITE_TIMING.md)分别求和，再算比例。预热、补尾、优化臂和正式计时都不进入该先验。`overlap` 仅用于墙钟分区。混合步若完全与另一副本重叠，独占时间可以为零，该步的调度工作仍然计入一次。

| 每档原生统计 | 共同编码的候选参数 |
|---|---|
| 后续输入块位置数占全部输入位置的比例 | 生效的分块大小 |
| 混合步解码调度量占全部解码调度量的比例 | DP、分块大小、单步 token 预算、最大序列数 |
| 存在草稿时，未提交解码位置占解码调度量的比例 | MTP 宽度 |

没有解码或没有草稿时，相应比例为 `null`，不给该项方向信号。候选特征沿用原有校时置信度与批宽权重，进入多任务预测和两步前瞻。配对报告用 `work_fraction_delta` 单列变化，任一侧无对应观测则弃权。禁止按 token 比例分摊混合时长或直接宣称提速。[独立诊断批](SWITCH_PROFILE_SYNC.md)支持同步分块调度，其原文和时钟独立，不能替代此处的逐步固定批采样。

## 离线反例

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_*.py' -k switch_rewrite_msprof -k switch_rewrite_clock -k switch_rewrite_export -k switch_rewrite_exposure -k switch_rewrite_execution -k switch_rewrite_budget -k switch_rewrite_host -k switch_rewrite_chain -k switch_chain_bounds -k switch_attribution
~~~

[测试场景](../tests/switch_extras/switch_rewrite_msprof_cases.py)使用仓内原文、本地微型权重、字节词表、合成调度时钟与 CSV。每臂每轮选 18 组。主测计量每臂 36 组。原生侧 588 个任务段相加 529,200 ns，整批窗口只有 181,740 ns，计算独占 164,700 ns。优化侧通信独占 253,800 ns，窗口 280,740 ns。多 Rank 任务时长相加会夸大占比。上述数字只验证合成时钟守恒。

只交换两臂 CSV 类型，计算主导时选出 8192 的分块候选。通信主导时，旧逻辑会按并列顺序选择无关分块。修正后返回 `profile_review`，要求复核 TP、DP、PP。另有反例验证采样回执改用途标签、重新使用正式回执、换原生运行环境、改批次、丢失文件以及用静态调用位置冒充关键路径均无法通过相应核验。真实采集适配、设备校时、硬限额与实际提速仍待验证。
