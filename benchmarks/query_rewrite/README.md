# 换模后固定批量性能验证

每次模型切换都要使用仓内的[原始 query_rewrite.jsonl](query_rewrite.jsonl)。新模型先与自己的原生版本配对，通过筛选后再与老模型最优版本配对。每一阶段、每一臂、每一档都覆盖 357 行。不能用并发测试、历史摘要、合成输入或同名规范化文件代替。该约定由[性能验收 Skill](../../.agents/skills/ascend-benchmark-evidence/SKILL.md)和[换模流程](../../.agents/skills/ascend-inference-tuning-loop/references/switch-p0.md)共同使用。

另用[同一批原文测在线并发](../../docs/SWITCH_CONCURRENT.md)。用 `joint rewrite concurrent inspect` 核对并发 1、5、8、16 每臂每轮 357 条的独立工作量。预热和计时分开，每条请求完成即补下一条，末尾不填充。

## 先核对输入

新克隆仓库先运行 `python -B -X utf8 scripts/switch_loop.py joint rewrite inspect`。这一步只依赖 Python 标准库，在安装 NumPy、框架或分词器前就能执行。也可加 `-S -E` 隔离第三方包与 Python 环境变量。核对原件时使用文件字节摘要和物理行号。357 行含 335 种不同提示词，不去重。四档各有两组对照，首次检查的八个状态都应为 `unmeasured`。文件缺失或字节变化时停止，不用其他工作负载替代。检查不会启动模型，实际计时和验证仍需相应依赖与授权。

两组对照的每档主测都要查看[合并吞吐与逐轮退化](../../docs/SWITCH_PAIRED_THROUGHPUT.md)。保留每轮结果，分别检查两臂中位数之比和全部正式请求数除以总计时的比值。相同分词器还要核对输出 token 吞吐。中位数合格但合并吞吐下降时，报告增加 `pooled_regression.<指标>`。首阶段出现这种退化会停止换代对照。补测与预热继续单列。

固定 Batch 1、5、8、16 还须分别复核[合并延迟 P95](../../docs/SWITCH_ARRIVAL_TAIL.md)。每档按原顺序执行 357 行。主测前 320 行，默认每臂 3 轮共 960 次正式请求，按请求重算首字和端到端 P95。分词器相同时还要比较有效的每输出 token 时延。两组对照都检查。补测 37 行与为保持固定宽度而填入的请求不进入主测。另测在线并发时，不能把提交序号分组当作固定 Batch 结果。

在维护者 Skill 中说“用给定数据集进行性能测试”即可找到这套流程。用下列命令离线检查两个入口和原始数据约束。

~~~sh
python -B -X utf8 scripts/check_skill_acceptance.py --route "用给定数据集进行性能测试" --path benchmarks/query_rewrite/query_rewrite.jsonl
python -B -X utf8 scripts/skill_evolution.py --task "用给定数据集进行性能测试" --claim reuse
python -B -X utf8 -m unittest discover -s tests -p "test_switch_rewrite_contract.py"
~~~

已有实验只供[核对适用条件和失败原因](../../docs/SWITCH_QUALITY_VETO.md)。旧实验即使批量相同也不能代填本次成绩。若只修改了性能门槛，先检查同一执行条件下是否已有答案不符的记录。

[离线切分复测](../../docs/SWITCH_FEASIBLE.md)也会从本文件对应的原始数据重建四档表，验证数据和排批约定。即使 CPU 复测选出了候选，两个对照列的八个单元格仍须保持 `unmeasured`。仅在授权后，按以下流程采集正式结果。

“用 query_rewrite 验证换模后 Batch 1/5/8/16”也执行本协议。[性能优化 Skill](../../.agents/skills/ascend-performance-optimization/references/optimization-contract.md)在只改配置、复用框架或[算子超限后改用已有实现](../../docs/SWITCH_GRAPH.md)时保留四档。回退后应重新核对实际运行配置和配对对照，不能沿用旧实现的计时。字节长度压力检查只用于发现算法边界。

在仓库根目录运行 `python -B scripts/verify_main.py` 时，默认检查会核对原文件字节、357 条请求、两份维护者 Skill 和可复制的长期目标。也可以单独运行以下命令。它只需要仓库基础检查环境，无需模型、分词器或设备。

~~~sh
python -B -X utf8 -m unittest discover -s tests -p 'test_switch_rewrite_contract.py'
~~~

“用我给定的数据集做性能测试”和“换模后跑固定 Batch 1/5/8/16”都应找到性能验收 Skill 并提醒使用这份原文。只做精度测试、分词或在线并发时，不能把结果填入下方固定批量表。默认检查直接调用正式计划使用的[排批函数](../../scripts/switch_rewrite_dataset.py)。检查每一档的行号、批宽和尾批补位，并拒绝遗漏行或用已有行号冒充缺行。相同文本出现在不同行时要分别执行。缺档拒绝和回执复算由文末专项测试验证。

| 固定 Batch | 320 行主测批数 | 37 行补测批数 | 末批补位来源 |
|---|---|---|---|
| 1 | 320 | 37 | 无 |
| 5 | 64 | 8 | 第 1 至 3 行 |
| 8 | 40 | 5 | 第 1 至 3 行 |
| 16 | 20 | 3 | 第 1 至 11 行 |

上表按每一臂、每一轮列出。两组对照分别执行。即便调优期间已有通过性能筛选或获得[净收益复核建议](../../docs/SWITCH_TARGET_NOISE.md)的配置，固定批量结果也必须从本次四份原始回执复算。

换模流程收到“用我给定的数据集进行性能测试”时，从这里开始。共享预算下，[每次选点前复核已用卡时](../../docs/SWITCH_SCREEN_PREFIX.md)。保留两组完整对照的额度。资源不足时报告缺口，不删除低吞吐批次、重复行或尾部请求。任务结束后按[任务时间线](../../docs/SWITCH_TASK_TIMELINE.md)核对占用。

先读 `inspect` 的 `fixed_batch_matrix`。固定 Batch 1、5、8、16 各占一行。两列 `new_native` 和 `old_best` 表示各自的对照，候选都是本轮独立计时的 `new_optimized`。两列初始均为 `unmeasured`。每次 `report` 只从已复核的成对原始回执填表，第二次须携带第一次的两份原件。数值为主测各项指标的轮间中位数、最大最小比和各卡峰值，补测问题单列。用过筛选或独立 Profiling 时，按[跨用途核对流程](../../docs/SWITCH_REWRITE_SEPARATION.md)一并复核。禁止手填缺失成绩或把已计时直接判成达标。

在仓库根目录执行以下命令。检查不加载模型、不分配设备。缺少文件、文件内容或换行变化都会使检查失败。

~~~sh
python -B -X utf8 scripts/switch_loop.py joint rewrite inspect
python -B -X utf8 scripts/switch_loop.py joint rewrite tokenize NEW_DIR
python -B -X utf8 scripts/switch_loop.py joint rewrite tokenize OLD_DIR
~~~

原文件为 3,305,726 字节，SHA-256 为 `a7a1c93be3a64843d2a4e316f39fbe1bd2c9d4bc7b8bb28776d121e0154b056e`。按物理行保留 357 条原始请求，其中 335 种不同文本。用文件摘要和行号标识请求，保留顺序和重复权重。读取 `question` 的完整 ChatML，保留末尾 assistant 标记，不补换行、不重复套模板、不自动添加特殊 token。关闭前缀缓存。若目标分词器不能正确解释原格式，报告不兼容。任何转换另建协议，对照和候选一起重测。

四个批宽的最小公倍数为 80。前 320 行是可在四档整批执行的最大公共前缀。余下 37 行每档必测，最后一批从开头按顺序补足，保留原行号。主表只用前 320 行，尾部计时和异常单列。补位不算新增样本。

| 固定 Batch | 每臂每轮主测批数 | 补测批数 | 补位行数 | 原始行数 |
|---:|---:|---:|---:|---:|
| 1 | 320 | 37 | 0 | 357 |
| 5 | 64 | 8 | 3 | 357 |
| 8 | 40 | 5 | 3 | 357 |
| 16 | 20 | 3 | 11 | 357 |

同一分词器下，357 行请求应保留 335 种不同的输入序列。[预检与回放](../../docs/SWITCH_REWRITE_PREFLIGHT.md)会同时核对原文、输入长度和序列摘要。如果不同原文对应同一串 token，即使行号齐全也要停止并检查分词。22 条重复请求照原顺序执行。新旧分词器分别核对。

## 冻结可比条件

先核对实际权重、分词器、运行配置、插件版本和硬件拓扑。准备本地 `arms.json`，顶层为 `new_native`、`new_optimized`、`old_best` 三个对象。每个对象都要有真实的 `model_sha256`、`tokenizer_sha256`、`runtime_sha256`、`hardware_sha256` 和正整数 `devices`。三臂硬件与卡数相同，新模型两臂的权重和分词器相同，运行摘要覆盖实际生效参数且能区分优化。老模型必须有不同的权重身份。无可信制品时保留缺件状态，禁止填虚拟摘要当作实测。

~~~sh
python -B -X utf8 scripts/switch_loop.py joint rewrite plan --arms arms.json --out plan.json --warmups 1 --repeats 3 --max-tokens 512
~~~

默认每档预热一轮，实测三轮，交替对照与候选顺序。温度 0，种子 0，自然 EOS。默认输出上限 512，按业务需要在开始前统一冻结。触顶、空输出、错误或输出漂移不能直接通过筛选。不得挑选较快轮次。主测报告逐轮 TTFT、TPOT、端到端时延分位数、输出 token/s、请求/s、稳定性和各卡峰值显存。分词器不同时跨模型只比较请求吞吐与可比时延。单独保留卡时、环境和回收证据。

## 先核对分词和整批容量

按[预检指南](../../docs/SWITCH_REWRITE_PREFLIGHT.md)准备 `profiles.json`。每臂的 `model_sha256` 要对应实际权重的 `weights_sha256`，`tokenizer_sha256` 对应 `tokenizer_bundle_sha256`。生成初始计划只冻结请求和三臂身份。只有通过本地检查的输入才能用于后续引擎采集。目录仅含配置及分词器时可省略 `--verify-weights` 做容量诊断，诊断结果不会放行执行。

~~~sh
python -B -X utf8 scripts/switch_loop.py joint rewrite preflight plan.json --profiles profiles.json --new NEW_DIR --old OLD_DIR --verify-weights --out checked.json
~~~

检查 `engine_inputs_checked`、四档失败原因、尾部最长请求和 `configuration_review` 建议。若无法整批推进，须重新审查配置、更新运行时身份并冻结新的对照。原计划、补测和失败记录都保留。不得在采集中静默改小批量、截断或更改分词。核对引擎的实际输入 ID 和计划中的逐行摘要。同一模型和提示的所有重复行都要保持输出一致。

## 筛选前预留完整测试预算

按[预算与分段复核](../../docs/SWITCH_REWRITE_BUDGET.md)把通过预检的方案和四档费率交给 `joint rewrite reserves`。用 `--rewrite-reserves` 联合筛选，再用 `joint rewrite budget` 核对剩余额度。两阶段默认共 7,952 组整批调用，含 23,120 个请求位置，其中 272 个是补位。该数字包括预热与重复，原始数据仍为 357 行。缺少任一批宽、任何一组补测或可用预算时，报告验收缺口。

## 授权后的执行与回放

如做过独立诊断，先核对[失败诊断的末次复核与历史执行凭据](../../docs/SWITCH_DIAGNOSTIC_REVIEW.md)。若最后一次诊断失败且已复核，原始尝试和完整复核记录分别绑定。已占用租约即使未生成首个 token 也须保留开销。

按[四段检查表](../../docs/SWITCH_REWRITE_CAPTURE.md#激活前的四段检查)核对顺序。每档 320 行主测结束后，仍须做 37 行补测。只有首阶段两份原始回执都通过，才能启动老模型对照。第二阶段单独测量优化版。缺少一份原件时保留缺口，禁止将未测项写成零耗时或已通过。

正式引擎必须提供[逐 Rank 的实际调度轨迹](../../docs/SWITCH_REWRITE_EXECUTION.md)。每个组都要核对首步准入、真实输入摘要、逐步槽位、草稿、提交数和全部 token 交付时刻。旧记录缺轨迹时保留原结论与缺口，不得将批提交或输出一致视为整批执行的证明。若测试中止，按[失败租约规则](../../docs/SWITCH_REWRITE_ABORT.md)单独保存已释放的开销。

仅在另行授权、已核实环境且独立正确性检查通过后，按[引擎回调契约](../../docs/SWITCH_REWRITE_CAPTURE.md)接入调用方持有的引擎。整批同时提交、逐 token 实时返回。计划和回放命令不会启动服务。示例中的 `plan` 是通过复核的 `checked.json` 对象，`activate` 是授权运行方提供的适配器。将四份原始回执分别保存到仓外的私有目录，不要用汇总报告替代原始回执。

每次启动前复核[完整任务账本](../../docs/SWITCH_REWRITE_TASK.md)。授权调用方通过 `switch_rewrite_budget.collect_next` 每次只采一段，完成释放并取得新清单后再核算下一段。先提交新模型的主测和补测，通过全部门槛后再提交老模型对照的主测和补测。筛选已扣费用只算一次，补位、空闲、失败和多占用的卡都计入。

按顺序采集并保持同一单调时钟。以下命令只复算已有私有回执。进入下一阶段还需向 `report` 提供累计账本与独立清单，参数见[总账示例](../../docs/SWITCH_REWRITE_TASK.md)。

~~~sh
python -B -X utf8 scripts/switch_loop.py joint rewrite report checked.json first.json first-tail.json
python -B -X utf8 scripts/switch_loop.py joint rewrite report checked.json second.json second-tail.json --prior first.json --prior-coverage first-tail.json
~~~

[逐请求校验和指标口径](../../docs/SWITCH_REWRITE_METRICS.md)说明可比性及拒绝原因。单份 `verify` 只能诊断当前记录。完整报告缺档、缺补测或复用激活标识时应失败。检查每档失败原因，保留退化、超时和未测项。`ready_for_old_best` 只决定能否进入第二阶段。`coverage.full_chain` 只说明四份回执完成关联复核。两者均不代表换代提速、精度通过或设备授权。

## 交付四档验收表

逐行查看 `fixed_batch_matrix` 的 `new_native.main_reasons` 和 `old_best.main_reasons`。两列均会标记可比指标的退化。[合成回放](../../docs/SWITCH_REWRITE_METRICS.md)中 Batch 16 的主测请求吞吐比为 0.5，正式表仍为未测。若正式表的 `old_best.candidate_over_control.requests_per_s` 出现同样的数值，表示新优化版请求吞吐只有老模型最优版的一半。此时应同时列出 `regression.requests_per_s`，不得因另三档更快或四份回执已齐而略去。补测只查覆盖和异常，不能为主测补分。

每次模型切换都附下表。第一组比较新模型优化版与原生版，第二组比较新模型优化版与老模型最优版。下表是执行前模板。授权执行后逐格填写实测覆盖行数、两臂指标、差值、失败原因及回执摘要。第二阶段被阻止时说明第一阶段卡在哪一档。主测和补测分别报告，保留每轮结果与退化项。

| 固定 Batch | 每臂每轮应测原始行 | 优化版与原生版 | 优化版与老模型最优版 | TTFT、TPOT、端到端时延、吞吐、显存峰值 |
|---:|---|---|---|---|
| 1 | 320 + 37 | 未测 | 未测 | 未测 |
| 5 | 320 + 37 | 未测 | 未测 | 未测 |
| 8 | 320 + 37 | 未测 | 未测 | 未测 |
| 16 | 320 + 37 | 未测 | 未测 | 未测 |

正式计时用 `measurement_purpose=benchmark`。按[独立诊断流程](../../docs/SWITCH_REWRITE_MSPROF.md)取得的 msprof 回执，即使覆盖全部行也不能填入上表。抽样诊断、在线并发、质量与回退另列。缺失或失效的回执不允许推算补齐。

## 把本轮结果带到下一次离线选点

复盘换模四档预算时，先按[日期和时钟](../../docs/SWITCH_REWRITE_CUTOFF.md)排除发生顺序冲突的记录。再用[后续独立账本](../../docs/SWITCH_REWRITE_IMPACT.md)逐段核对原报价是否足够，保留缺测和已知缺口。后续实际测量不能改变当时的推荐。

从 `joint rewrite budget` 的 `cost_variance` 查看四档主测和补测各自的低估及高估。若有同一计划已复核的分段费用，可[在选点前复算每段剩余预算](../../docs/SWITCH_REWRITE_RESERVE.md)。换模型、换分词器或调整配置后要重新报价。任何费用记录都不能填入性能表。

若四档计时均正常，但独立精度检查发现退化，先在有标注的数据上[复算新模型原生版和优化版的三轮回答](../../docs/SWITCH_REWRITE_QUALITY.md)。即使总体准确率相同，仍需检查业务敏感类别和 LongBench-v2 难度分组。单独的摘要不能否决方案。用历史数据回放选点时，先[按实验和审核日期筛选](../../docs/SWITCH_REWRITE_CUTOFF.md)，避免用后来才知道的结果影响早期决策。

从两份或四份原始回执及完整任务总账[生成待审核的固定批量记录](../../docs/SWITCH_REWRITE_HISTORY.md)。只有独立复核明确暂缓、且计划完全相同时才排除候选。若所有候选均被暂缓，列明对应批宽和原因，等待复核。计划变化时重新评估。不得把固定批量结果当成在线并发收益，也不能按旧结果填写本轮四档成绩。

## 证据边界

所有 `answer` 为空，只能核对输出一致性，不能评业务准确率。继续按[质量和服务验收](../../docs/SWITCH_P0.md)独立评估数据集和业务敏感集，分别测试在线并发 1、5、8、16，复核激活与回退。仓内 CPU 回归使用原文和字节回调，覆盖真实输入的排批、计时采集与证据校验，不产生模型推理性能结论。

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_*.py' -k switch_query_rewrite -k switch_rewrite
~~~
