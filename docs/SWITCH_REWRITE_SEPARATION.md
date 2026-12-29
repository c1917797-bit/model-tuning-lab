# 指定数据集的四档验收与重复记录检查

每次换模都先从[仓内原始文件](../benchmarks/query_rewrite/README.md)出发。保留全部 357 行，包括相同提示出现的每一次。固定 Batch 1、5、8、16 是四项独立要求，另测的在线并发和 Batch 16 调度专项不能替代任何一档。检查、核账和回放均只读本地文件，不启动模型或服务。

## 一张表看两组对照

~~~sh
python -B -X utf8 scripts/switch_loop.py joint rewrite inspect
~~~

`fixed_batch_matrix` 按固定批宽给出主测、补测、补位和两列对照。原文件摘要不符时命令失败。未测、核验失败和性能下降要分开报告。

| 字段 | 解释 |
|---|---|
| `required_main`、`required_tail`、`padding` | 计划的 320 行、37 行及各档补位 0、3、3、11。补位消耗资源，不能增加覆盖数 |
| `new_native` | 第一阶段，新模型优化版和同模型原生版配对 |
| `old_best` | 第二阶段，新模型优化版重新计时，与老模型最优版配对 |
| `status` | 计划、CPU 回调及构造数据保持 `unmeasured`。引擎回执重算后 `measured` 仅代表有计时数据 |
| `arms` | 各自的主测 TTFT、TPOT、端到端延迟 P95 的轮间中位数，输出 token/s、请求/s 的轮间中位数，逐项最大最小比和各卡峰值字节数 |
| `candidate_over_control` | 主测候选除以对照。分词器不同的 token 相关比值留空，无法计算的指标保留空值，不能填零 |
| `main_reasons`、`tail_reasons` | 主测和补测分别保留异常。补测详情和补位开销见原报告的 `coverage`，不得混入主表 |

`report` 只接受原始回执，不能用汇总表作输入。第二阶段必须传入前两份回执，重新验证后才会出现两列计时。缺少任何必测档、补测或逐 Rank 记录时，报告核验失败，交付时注明“回执无效”和缺件。第一阶段的 `ready_for_old_best` 只用于判断后续对照条件。质量、服务、部署和设备授权需另行确认。原文件没有参考答案。

## 筛选、独立诊断与正式计时分开

先从原始样本重放联合决策并核对外部留存的文件摘要。用过[联合筛选](SWITCH_REWRITE_BUDGET.md)就保留 `--decision`。若该决策依赖[独立采样](SWITCH_REWRITE_MSPROF.md)，必须同时提供 `--diagnostic` 指向原始目录，不能只交诊断摘要。预算核对与报告使用相同输入。示例中 LIMIT_NS 为筛选后一次冻结的正式额度，文件名代表私有目录中的原件。

~~~sh
python -B -X utf8 scripts/switch_loop.py joint rewrite budget checked.json price.json --decision winner/decision.json --diagnostic profiles/pass2 --limit-ns LIMIT_NS --out budget-0.json
python -B -X utf8 scripts/switch_loop.py joint rewrite report checked.json first.json first-tail.json --price price.json --limit-ns LIMIT_NS --ledger leases-2.json --decision winner/decision.json --diagnostic profiles/pass2
python -B -X utf8 scripts/switch_loop.py joint rewrite report checked.json second.json second-tail.json --prior first.json --prior-coverage first-tail.json --price price.json --limit-ns LIMIT_NS --ledger leases-4.json --decision winner/decision.json --diagnostic profiles/pass2
~~~

- 按[累计计费流程](SWITCH_REWRITE_BUDGET.md)逐份追加原始回执、关闭的租约和前次核账文件。发生正式测试中止时附 `--failures` 指向累计失败账本。诊断与正式引擎一同复核时，每个已完成或中止的正式租约须提供独立的 `release_sha256`。不准以激活标识、时钟或另一租约的释放凭据替代。
- 诊断没有参与选点时，显式传 `--diagnostic DIR --diagnostic-sha256 PIN`。完整采样使用 `bundle_sha256`，失败且未产生完整文件的尝试使用 `profile-usage` 已核账的 `attempt_sha256`。保留父目录的 `probe.json` 和连续的 `pass1` 至当前目录。所有历史失败均须能[重新验证](SWITCH_REWRITE_PROFILE_SERIES.md)。需要模型源码映射时另传 `--diagnostic-model`。失败采样不得用于引导筛选。
- 从未做筛选或诊断时可略去对应选项。只给两份或四份原始回执可以单独复算性能，此时 `separation=null`，没有跨用途核账结论。给任一核账参数时，`report` 必须同时收到 `--price`、`--limit-ns` 和 `--ledger`。核对 `budget_reasons`、`shortfall_ns` 及各项比较是否实际执行。

## 核验范围和边界

末次失败已经复核时，按[跨用途复核步骤](SWITCH_DIAGNOSTIC_REVIEW.md)核对原始尝试和完整复核记录的两个摘要。每次失败从末次释放到复核完成均须保留等待区间。历史样本和激活身份在新请求发出前检查，整批轨迹在本批完成后检查。

[检查实现](../scripts/switch_rewrite_separation.py)复核每轮筛选请求的历史、样本、各秩证明及激活数，包括未入选轮次和预热。独立诊断重新读取原始 CSV、日志和可用的历史租约。正式计时从成功和中止记录提取执行凭据。相同输入、权重和硬件可以共用，执行凭据必须独立。

若改了用途标签仍沿用同一随机标识，会被拒绝。即使中止记录只留下目的绑定的样本摘要，也会按另一用途重新计算核对。有逐组记录时，比较开始时刻、请求交付和各秩执行内容。有同设备租约时，要求时钟来源相同且半开区间不重叠，允许首尾相接。报告中的 `compared_execution_groups` 和 `compared_lease_windows` 仅描述实际可比的部分。

以上命令只核对各阶段原件。再按[完整任务清单](SWITCH_REWRITE_TASK.md)与资源管理方的独立记录核对，附上[筛选租约](SWITCH_SCREEN_LEASES.md)后才能核对筛选时钟并给出 `screen_lease_verified=true`。缺少总账时不能据此启动下一段。核验器无法发现签发方也遗漏的活动，不能凭摘要认证签发方。旧版本的决策或计划缺少新绑定时，回原版本复现旧结果，当前版本重新生成计划和筛选证据。禁止给旧摘要补造字段。

## 离线复现

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_query_rewrite_cases.py'
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_rewrite_separation_cases.py'
~~~

[回归用例](../tests/switch_extras/switch_rewrite_separation_cases.py)使用仓内原文、测试用词表和合成时钟。旧版本能接受筛选样本与正式主测共用凭据的反例。当前版本拒绝该输入，独立样本与首尾相接的租约仍可核账。没有设备或业务性能结论。
