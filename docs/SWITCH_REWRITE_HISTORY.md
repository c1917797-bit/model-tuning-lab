# 用已复核的固定批结果安排下一轮换模

当同一份 `query_rewrite` 计划已经出现可复核的退化时，可暂缓该计划，让离线筛选先试其他方案。默认不读取历史。下列命令只回放本地原件、核账和选点，不上卡，不训练服务 GP，不授予质量通过或部署资格。

## 1. 从原始回执导出一条待审记录

每组比较都要覆盖固定 Batch 1、5、8、16。每档 320 行主测、37 行补测，补位单列。只有主测提供性能比值，补测参与覆盖及输出核对。先完成[预检](SWITCH_REWRITE_PREFLIGHT.md)，按[指标口径](SWITCH_REWRITE_METRICS.md)保存每组的主测和补测回执。

在仓库根目录执行。示例中的文件均为私有材料，替换为实际路径。把 `BENCHMARK_NS` 换成本次正式子账的卡纳秒额度，`PIN_2` 或 `PIN_4` 换成与当前回执前缀对应的[任务清单摘要](SWITCH_REWRITE_TASK.md)。若有前置筛选、诊断或失败，须同时提供相应的决策、筛选租约、诊断或失败账。输出路径必须尚不存在。

**第一组性能未通过。** 比较 `new_native` 与 `new_optimized`。保留主测和补测两份原件，即使只有一个批量退化也不能省略补测。第一组未通过时停止，不启动旧模型对照。

~~~sh
python -B -X utf8 scripts/switch_loop.py joint rewrite report checked.json first.json first-tail.json --price price.json --limit-ns BENCHMARK_NS --ledger leases-2.json --task-manifest task-2.json --task-sha256 PIN_2 --history-out observation.json
~~~

**第一组通过且已完成第二组。** 按 `ready_for_old_best` 核对进入第二组的条件。比较 `old_best` 与 `new_optimized`，主参数传第二组的两份原件，用 `--prior` 和 `--prior-coverage` 补齐第一组。记录的退化指标来自第二组。新优化版慢于旧模型最优版，不能据此推断它也慢于新模型原生版。

~~~sh
python -B -X utf8 scripts/switch_loop.py joint rewrite report checked.json second.json second-tail.json --prior first.json --prior-coverage first-tail.json --price price.json --limit-ns BENCHMARK_NS --ledger leases-4.json --task-manifest task-4.json --task-sha256 PIN_4 --history-out observation.json
~~~

两条命令按实际进度选用。完整四份已包含第一组，不要把相同首轮另作一条独立历史。仅有汇总报告、缺少 Rank 步骤、缺释放凭证或有预算缺口时均不能导出。输出无效时即使能保留失败记录，也不能据此判定性能退化。

## 2. 独立审核并固定摘要

新版记录中的 `section_costs` 从同一份总账复算。复核每段已结算的正式费用、失败费用与其余用途费用之和等于 `charged_ns`。它可用于[下一轮同计划的费用预留](SWITCH_REWRITE_RESERVE.md)。旧记录只支持原有的历史筛选，不能由总额拆出四段花费。需要新版凭证时从原件重新生成，重新审核，保留旧件和审核摘要。

`--history-out` 写出 `switch-rewrite-observation/v1`，标准输出报告附 `observation_sha256`。审核方应核对原始回执、实际执行身份和整项清单，另交一份 `review.json`。前四项必填，末两项成对提供。若要纳入按日留出的回放，两项日期都必须提供。

| 字段 | 填法 |
|---|---|
| `observation_sha256` | 上一步待审记录的对象摘要 |
| `reviewer_sha256` | 由外部审核流程核实的审核者身份摘要 |
| `disposition` | `retain` 保留记录且不排除候选，或 `defer` 暂缓相同计划 |
| `quality_rejection_sha256` | 无独立质量否决时填 JSON `null`，否则填[逐题复算凭证](SWITCH_REWRITE_QUALITY.md)的对象摘要，建册时另附 `--quality PROOF` |
| `observed_on` | 本次性能观测日期，格式为 `YYYY-MM-DD` |
| `reviewed_on` | 独立审核日期，不早于实验日。若有质量复核，复核日须在两者之间，含首尾 |

摘要用非全零的 64 位小写十六进制。审核方另经可信渠道提供整份审核对象的 `REVIEW_SHA256`。可用仓库的 [switch_trial.digest](../scripts/switch_trial.py) 复核 JSON 对象，文件缩进、键顺序和换行不影响结果。

~~~sh
python -B -X utf8 -c "import sys; sys.path.insert(0,'scripts'); from pathlib import Path; from switch_query_rewrite import _load; from switch_trial import digest; print(digest(_load(Path('review.json'))))"
~~~

只有摘要时，系统拒绝导入质量否决。先对新模型原生版和优化版分别按冻结的评分器复算，随后导入时再依据压缩记录重算[三轮配对统计](SWITCH_QUALITY_PAIRS.md)。只有明确退化才可据此暂缓方案。旧审核如仅有质量摘要，须用原件重新复核。摘要无法鉴别签发人或恢复原件，请保留独立审核和私有原始回答。

`defer` 至少需要一项独立质量否决，或在输出有效时某一档稳定、可比的主测指标退化。候选与对照的吞吐比小于 1，或延迟比大于 1，才计为退化。分词器不同只比较请求吞吐、TTFT P95 和端到端延迟 P95。没有退化的通过记录可用 `retain` 留存，不直接提升候选分数。

### 为什么质量否决要另行审核

仓内已有一个可重放的反例。运行 `python -B -X utf8 scripts/replay_skill_workflows.py --json`，查看 `results.ascend-model-quality-evaluation`。历史 HYPIC R19 的 GSM8K 从 3838/3957 到 3840/3957，落在基线范围内。LongBench 从 227/381 到 219/381，下降约 2.10 个百分点，其中 23 次由对变错，15 次由错变对。原审核结论保留为 `REJECT_OR_QUALIFY`。一个数据集通过不能覆盖另一个数据集的退化。

这是[已有证据的重放](../scripts/replay_skill_workflows.py)，没有重新给原始回答打分，也没有绑定本次换模的模型和运行身份。不得把该历史结论直接填入其他方案的 `quality_rejection_sha256`。要依据[独立质量验收](../.agents/skills/ascend-model-quality-evaluation/SKILL.md)核实具体模型、数据、评分器、模式与基线波动。

## 3. 带入下一轮离线选点

先按[预算流程](SWITCH_REWRITE_BUDGET.md)准备候选计划和报价。每个 `--history` 依次传入待审记录、独立审核文件和外部固定的审核摘要，可重复传入 1 至 128 条。

~~~sh
python -B -X utf8 scripts/switch_loop.py joint rewrite reserves --entry a-checked.json a-price.json --entry b-checked.json b-price.json --history observation.json review.json REVIEW_SHA256 --out reserves.json
~~~

把输出的 `rewrite_reserves_sha256` 写入下一轮 `case.json` 同名字段，再生成与该 case 绑定的离线策略。保留私有 `reserves.json`。

~~~sh
python -B -X utf8 scripts/switch_loop.py joint plan case.json profile --rewrite-reserves reserves.json --out round-0
~~~

查看 `decision.rewrite_recall.records` 和 `held`。只有完整预检计划的摘要精确命中且经审核暂缓，才在冷启动、预算筛选和两步前瞻之前排除。两个对照、优化臂、权重、分词器、运行时、拓扑或配置改变导致计划摘要变更时，显示 `different_plan`。单独更新外部报价和额度不会改变原计划摘要。数据集摘要或历史脚本版本不符会直接拒绝导入。没有其他可行候选时检查停止原因，不自动重试。

仅允许 `policy.scope=offline`。[按日期留出](SWITCH_REWRITE_CUTOFF.md)时，建册和规划使用相同的 `--before YYYY-MM-DD`。实验日和审核日均须早于该日，缺少日期的旧审核不进入回放。`fixture` 的合成时钟仅检验回放流程，不能与 `offline_engine` 混用，也不能作为真机成绩。`cpu_diagnostic` 不进入历史。

## 4. 交接时拒绝重复执行

如果胜出决策使用了历史，后续每次 `joint rewrite budget` 和带账本的 `joint rewrite report` 都要传原来的 `--history-reserves reserves.json`、胜出决策和相应筛选租约。例如核对第一组时，使用胜出计划和本轮新取得的两份回执。

~~~sh
python -B -X utf8 scripts/switch_loop.py joint rewrite report winner-checked.json first.json first-tail.json --decision winner/decision.json --history-reserves reserves.json --screen-ledger screens.json --price winner-price.json --limit-ns BENCHMARK_NS --ledger leases-2.json --task-manifest task-2.json --task-sha256 PIN_2
~~~

未使用历史的决策不要附加该参数。系统重新核对每步绑定、胜出计划和暂缓清单。审核包内重复的回执、任务、执行凭据或分组会被拒绝。新一轮筛选和[诊断、正式测量](SWITCH_REWRITE_SEPARATION.md)也要核对历史执行指纹，不能把同一次执行换名后当作新证据。历史费用只供查看，不重复扣入新一轮。

## 5. 验证两步前瞻会不会再次选中退化配置

对已有的筛选序列，启用[按日同预算回放](SWITCH_REWRITE_IMPACT.md)。系统用同一组实际已核验的观测分别计算带审核过滤和不带过滤的选择，保留各自的预测校准和续步门槛。两种选择一旦分叉，就停止对照。独立复测原件只能用于事后评分。

[六个候选的离线对照](../tests/switch_extras/switch_rewrite_history_cases.py)为两种审核结论分别冻结策略并生成合成筛选回执。两边先后试用 Prefill 分块 128、256，进入两步前瞻时都只有两条筛选观测，按各自的合成时钟均累计 174.08 卡秒。保留 2048 时下一项仍选它。若经复核暂缓 2048，剩余的 512、1024、3072 均可选。旧估计优先选 512。[共享并集估计](SWITCH_ACQUISITION.md)下三个两步值均为 1/128，首轮估计分别为 0、0、1/128，故优先选 3072。抽样零命中不证明其余配置不可行。两个策略均没有借用另一方的原始回执。该结果只验证选点，不说明任一配置的真实性能。

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_rewrite_history_cases.py' -v
~~~
