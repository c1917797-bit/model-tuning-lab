# 首字慢请求的源码定位与算子筛选

确认瓶颈变化后，可用[下一轮离线选点](SWITCH_ARRIVAL_GUIDANCE.md)将诊断接回联合规划。检查轴相对上一轮候选的实际变化，避免将新增 GDN 误读成 Graph 试验。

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

## 两次采集是否执行同一份工作

[回放入口](../scripts/switch_arrival_path.py)逐臂、逐轮核对同步轨迹，包括预热。计时和插桩允许使用不同的真实时钟，以下条件必须相同。

- 物理 rank 与 DP 副本、PP 阶段、TP 通道的对应关系及输入摘要。
- 每个执行步内的请求顺序、分块 token 数、草稿宽度和输出 token 数。

例如，计时按 512、512、1024 分块，插桩时按 1024、1024 分块，两次处理的都是 2048 个 token。两份回执单独检查均有效，但不能据此把计时变化归因到某个调用点，必须按同一调度重新采集。改变布局的对照实验仍可进行，各臂只与自己的独立采集核对。若两臂的阶段、通道、槽位及签名工作量不同，暂停算子增量归因。

`site_review` 第 2 版按每次实际调度计算 `path_replicas` 和 `participating_ranks`。以 TP2、DP2 为例，目标请求每轮只在所属副本上执行。核对该副本所有 PP 阶段和 TP 通道，允许不同轮次切换副本。仍核验其他副本的每个活跃步，按 TP 组比较形状、类型和调用数。非目标路径调用计入 `other_calls`，不给目标请求增加时间。预热缺项可以否决生成，预热耗时不进入贡献计算。

## 什么时候继续调配置

仅保留目标请求派发到首字的完整依赖。每次逻辑调用计一次，单列设备分段数、每轮调用数和共享调用数。令签名为源码摘要、行号、形状和类型。对每个签名单独把相关任务权重置零，再计算最长路径。竞争路径、其他签名、通信和调度始终保留。记原路径长度为 L，置零后为 R，时钟误差上界为 E。依赖模型内完全消除这些任务的缩短下界为 `max(0, L − R − 2E)`。真实替代实现也有执行成本，不能将此值当作预期提速。超过 32 种签名时只报告计数，撤销界限与推荐。

- `critical_fraction` 以派发后首字窗口为分母。`ttft_fraction` 还包括派发前等待。分别给出上下界。多个 TP rank 同时占用的时间不累加。含共享调用的结果单列。计算 `exclusive_removable_lower_ns` 时只把独占步骤中的目标调用置零，共享调用保留原权重。两份界限不可相加。
- 两臂每个正式轮次都须以计算为主，所有活跃步都有调用，同一 TP 组的签名计数一致。目标路径须覆盖所属副本的全部相关阶段、通道与步骤。任一臂已融合、目标路径共享、覆盖不全或完全被掩盖时停止生成。
- 多形状时使用每轮独占可缩短下界选主形状。它必须在每轮都领先，且下界严格大于最强竞争形状的可缩短上界加未解释时间上界。竞争上界取该形状的路径时间上界与 L − R 加两倍误差中的较小值。每个候选都要核对全部预热、正式轮和其他副本出现的形状。超过 32 种、跨类型或无法验证原生回退时暂缓。
- 再检查每轮候选贡献下界减去对照贡献上界及对照未解释时间上界。只有三者之差逐轮为正，且首字延迟、关键路径和计算类别增长都复现，才提示 `repeated_site_growth`。这只提供复查线索，仍须单变量对照。

若门控耗时下降，同时另一类耗时增加，即使首字总时长不变，仍可检查瓶颈是否转移。每轮均以原门控下界减去候选门控上界和候选未解释时间，再以候选新类别下界减去对照同类上界和对照未解释时间。两项每轮都为正、主导类别逐轮稳定且工作量匹配时才给出 `handoff.inspect_axes`。它与延迟退化的 `change.review_axes` 独立。建议只决定下次检查方向，不写回性能标签。

出现明确转移时，查看同一报告中的 `next_search`。它按原始计时回执生成的下一轮候选名单复核检查方向，以该轮对照配置为基准。同步保留剩余次数、已有卡时余额和请求摘要，未报价时余额为空。不会重排候选、改写 GP 或覆盖预算与质量决定。

| 状态 | 如何处理 |
|---|---|
| `axes_not_open` | 当前搜索空间未开放相关参数。先核对硬件约束，再决定是否扩展配置 |
| `absent_from_shortlist` | 相关参数可选，但当前候选名单未覆盖。检查已试项、失败约束、费用和截断原因 |
| `ranked_but_not_selected` | 有相关候选，但优化器优先选了其他配置。检查收益和不确定性 |
| `axes_only` 或 `joint_change` | 已选中相关参数。后者还改变其他参数，不能直接归因 |
| `planner_stop` | 服从已有停止决定，不从诊断结果发起实验 |

这两条瓶颈转移样例只开放 Graph 和 GDN。第一轮改变 Graph，剩余三次筛选时，第二轮都选 GDN。通信样例提示并行参数没有开放，下发样例指出含 Graph 的候选已经进入名单但未选中。下一步才是结合预算和两步前瞻复核候选优先级。

## 复用优先与可撤销交付

只读诊断默认不产生文件。若明确提供已审核的代价目录和全新输出目录，可在本地 CPU 复核候选。

~~~sh
python -B -X utf8 scripts/switch_loop.py joint arrival-path private/bundle.json --exports private/msprof --model-source private/modeling.py --catalog private/catalog.json --operator-out private/cpu-review
~~~

复用[最小代价覆盖](../scripts/switch_graph.py)。先确认最小代价目录中的 SiLU → Mul 数据边、源码行、形状和类型与实际调用一致。即使走复用路径也不能使用另一种形状的报价。若现有实现已能以更低代价覆盖，输出 `review_existing_cover`，不生成算子。只在唯一缺口与已核实的源码位置和输入完全一致时调用[现有生成与回退检查](../scripts/switch_joint.py)。普通模型止于 CPU 参考实现与 `review_patch_binding`。仅仓内已固定摘要的合成小模型可以在此入口构建示例 Monkeypatch，默认关闭，唯一开关为 `MST_GATE_PATCH_ENABLE`。示例缺少生产镜像身份，不能部署。

仅对已固定摘要的 CPU 示例开放部分形状覆盖。主签名为 FP32 的 16×64，其他形状限定为同类型的 n×64，1 ≤ n ≤ 4096。明确提供生成选项后，[回退复验](../scripts/switch_arrival_fallback.py)核对目录与 ZIP 字节，从受信模板在临时目录重建并单独启动 CPU 进程。在两次主形状调用之间插入所有其他形状，逐次观察原函数调用，回退结果须与原生逐值相等。撤销后复核方法身份和全部输出。任一不符，不能把生成目录当作通过。只读建议中的 `fallback_shapes` 是待验证清单，生成后的 `operator.fallback_check` 才是该包的 CPU 验证记录。

## 本地复验

在仓库根目录运行。第一条命令按[验收状态](SWITCH_READINESS.md)中的顺序打印 12 组只读摘要。第二条还会构建临时 CPU 示例包，检查触发与回退。

~~~sh
python -B -X utf8 tests/switch_extras/replay_arrival_sites.py
python -B -X utf8 -m unittest discover -s tests/switch_extras -p "switch_arrival*.py"
~~~

[测试](../tests/switch_extras/switch_arrival_sites_cases.py)在 CPU 上实际观察小模型的第 16 行。外层输入为 16×8，门控张量为 16×64，打开观察器前后的输出一致。其余时钟、TP 任务和工作负载均由[合成夹具](../tests/switch_extras/switch_arrival_site_fixtures.py)提供。每臂预热一次，三轮正式采集共 120 次调用。目标请求只涉及 24 次，含 48 个计算分段，每轮 8 次调用。

| 合成情形 | 观察与处理 |
|---|---|
| 拆分执行 | 每轮 2 ms 首字中有 1.6796 ms 落在该签名，候选相对对照的增量下界为 −0.1934 ms。可复核原生替换，不能归咎于此调用 |
| 两种形状 | 两种形状各 12 次，两者每轮只相差 0.12 ms，未解释时间 0.1934 ms，停止生成 |
| 通信与计算等长并行 | 去除全部目标任务后通信仍占满该路径，可缩短时间为零 |
| 两臂已融合或仅候选已融合 | 保留执行方式差异，停止重复融合 |
| 候选计算增加 | 每轮候选派发后耗时增加 0.60 ms，已知路径增加 0.55 ms，扣除对照空档后该签名的增量下界为 0.3566 ms |

[布局与分块反例](../tests/switch_extras/switch_arrival_scope_cases.py)和[形状竞争与瓶颈转移](../tests/switch_extras/switch_arrival_shape_cases.py)分别核对调度一致性和逐轮决策。另有以下三组对照。

| 合成情形 | 观察与处理 |
|---|---|
| 两个数据副本 | 目标请求每轮在 2 个 rank 上各执行 2 次。3 轮合计 12 次，其他 48 次不计入目标。轮换副本后界限不变 |
| 主签名明确 | 两个签名每轮分别为 1.2998 和 0.3798 ms。仅使用第一项，第二项要求原生回退 |
| 计算转移至通信或 CPU 下发 | 每轮首字派发后时长保持不变，扣除空档后门控下降下界为 1.15028 ms。通信场景检查 TP、DP、PP，下发场景检查 Graph |

[反例](../tests/switch_extras/switch_arrival_site_adversarial_cases.py)在重算摘要后仍应被拒绝。旧 APC 汇总缺少这些时钟和关联，不能回填。上线前仍需真实模型与硬件身份、独立的性能和精度对照、各进程激活、禁用、卸载重启及资源释放验证。以上操作均待另行授权。
