# 先核对末次诊断复核，再占用下一段预算

适用于换模流程中的[独立 Profiling](SWITCH_REWRITE_MSPROF.md)、[筛选](SWITCH_SCREEN_PREFIX.md)和[正式性能测试总账](SWITCH_REWRITE_TASK.md)。原始工作负载仍为 [query_rewrite.jsonl](../benchmarks/query_rewrite/README.md) 的 357 行。固定 Batch 1、5、8、16，每档每臂保留 320 行主测、37 行补测。性能回执、失败开销和诊断证据各自登记。

## 交接时保留什么

| 末次独立采样状态 | `diagnostic_sha256` | `diagnostic_review_sha256` | 下一步 |
|---|---|---|---|
| 未做采样 | `null` | 省略 | 继续核对其他准入条件 |
| 成功且完整 | `bundle_sha256` | 省略 | 从原始导出与账本复算，前序失败也要核对 |
| 失败，已结账但未复核 | `attempt_sha256` | 省略 | 总账记录费用及待审原因，暂停后续采集 |
| 失败且已复核 | 同一份 `attempt_sha256` | **完整复核记录的摘要** | 按已关闭租期核对余额。失败记录不能用于预测性能 |

在[失败记录所在的私有目录](SWITCH_REWRITE_PROFILE_SERIES.md)保留原始日志、独立账单 `leases.json` 和独立复核材料 `review.json`。以最后一次失败为例，先复算占用，再由负责人提供复核材料，最后复核整份记录。下列命令在本地执行，不会启动引擎。路径用本次实际目录替换。输出文件使用新名称。

~~~sh
python -B -X utf8 scripts/switch_loop.py joint rewrite profile-usage ../private/probe.json ../private/pass1 --leases ../private/pass1/leases.json --out ../private/pass1-usage.json
python -B -X utf8 scripts/switch_loop.py joint rewrite profile-usage ../private/probe.json ../private/pass1 --leases ../private/pass1/leases.json --reviewed --out ../private/pass1-reviewed.json
~~~

`--reviewed` 复查前序尝试、本次请求、完整日志、账单与复核时钟。当前 `review.json` 包含 `attempt_sha256`、独立复核凭据 `review_sha256`、复核时间 `reviewed_ns`。复核必须严格晚于最终释放与故障观测。输出的 `diagnostic_review_sha256` 采用 `switch_trial.digest` 对完整 JSON 对象计算，单独使用凭据或尝试摘要都会漏掉复核时间。

1. 失败已复核时，将两个诊断摘要同时写入筛选额度的 `header` 和正式任务清单，分别独立封存。生成筛选计划时提供 `--screen-diagnostic`。与正式账本交接时继续提供 `--diagnostic` 和 `--diagnostic-sha256`。后一个参数使用原始尝试摘要。无末次失败复核时，不要给新字段填 `null`。
2. 正式核账还未启动后续采集时，可以为原先待审的同一次失败首次补交复核。保留原始租约、额度、尝试和上次总账，提交新清单和新摘要。复核本身不再收费。已经提交的复核不能移除、换证或改时间。若此前的筛选额度已冻结，不能拿新复核沿用旧决策。
3. 每次失败从末次释放到复核完成，两个端点都不能启动筛选或中断尝试。未用于选点的独立诊断可以在先前筛选结束后开始。用作选点依据或共同结算的诊断必须在相应筛选之前结束。重试成功后仍会检查每一段历史等待区间。正式阶段同时核对前序筛选、诊断和自身失败的释放与复核。
4. 缺少 `done` 的中断日志只用于核对费用。即使最后一个导出已经验收，也不生成已完成的诊断结果或再次采集资格。旧版材料回到相应版本复现，不能仅按新字段要求给旧凭据补写历史。摘要只能核对一致性，不能判断签发者身份和物理时钟是否真实。

## 在下发前核对历史执行记录

若本轮使用经过审核的[历史报价册](SWITCH_REWRITE_HISTORY.md)，`collect_next` 复核既有的实测、质量及任务账本，再把已核实的历史身份交给采集器。此前的样本随机标识、两种用途的样本身份在进入激活回调前核对。激活凭据只能在进入回调后取得，发生冲突时退出上下文并在第一次生成前停止。整批执行身份依赖完成后的请求时间和逐 Rank 记录，出现重复时在派发下一批前停止。回放继续独立复核全部账本。

生成前被拦截也可能已经占用资源。若已启动租约，按[正式中断核账](SWITCH_REWRITE_ABORT.md)保留实际释放、失败和占用证据。不能据此认定节省了固定卡时。

## 离线反例

在 `57f088c74` 上，末次失败收费为 46,485,600,000 卡纳秒的合成用例，复核时间从 60 改成 61 后，旧清单和旧筛选额度仍可通过，尽管最早许可时刻从 61 改到了 62。单独替换复核凭据也能沿用原账。本轮两种改变都要求重新核对，原有结账不能被覆盖。首次复核的新增扣款仍为 0。

筛选时间反例采用合成租约，释放为 70，复核为 100。在 70、80、100 发起筛选均被拒绝，101 可以继续检查。另测两次失败后成功封存、前序筛选已结束和中断重试场景。历史激活复用反例中，原先可以进入一次生成，修复后生成次数为 0 且释放回调执行。以上仅验证控制流程，不证明模型精度、吞吐或实际卡时改善。

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_rewrite_*_cases.py' -k diagnostic_review -k review_window -k prior_guard -k profile_series
~~~
