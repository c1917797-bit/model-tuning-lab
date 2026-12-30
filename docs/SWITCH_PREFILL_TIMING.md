# 缓存续接切分的配对计时

同样处理 17 个 token，少调用几次模型能否节省时间？先用[逐层对照](SWITCH_PREFILL_STATE.md)排除错误的切分，再在每个批量和上限下单独比较总时延。结论只用于这份微型 CPU 模型的候选筛选。输出 `review_patch` 时仍需审核，插件保持默认关闭。

## 复现步骤

使用固定种子 719、Transformers 4.57.6、PyTorch 2.8.0+cpu、FP32 单线程。先按[前置实验](SWITCH_PREFILL_STATE.md)生成探针、复核目录和补测 JSON。保留完整 Git 历史和原始插件压缩包。计时前停止其他高负载任务，使用空闲 CPU 和全新的输出目录。下面的相对路径与前置实验一致。

~~~sh
python -B -X utf8 scripts/switch_prefill_timing.py --probe prefill-probe.json --review prefill-review --extension prefill-extra.json --out prefill-time --choice 1 7
python -B -X utf8 scripts/switch_prefill_timing.py --probe prefill-probe.json --review prefill-review --extension prefill-extra.json --replay prefill-time --expect "$RESULT_SHA256" --choice 1 7
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_prefill_*cases.py'
~~~

把首次采集输出的 `result_sha256` 存入 `RESULT_SHA256`。这是规范化 JSON 的摘要。独立复测会产生新的计时和进程号，使用各自的摘要。[采集入口](../scripts/switch_prefill_timing.py)先重跑原始复核和第二组输入上的数值对照，检查输入、权重、源码、组件包和复核结果。回放仅读取本次目录的计划、两份时钟、独立诊断和结果，以及前置记录与归档，复算[按档选择](../scripts/switch_prefill_audit.py)。保留前置材料、归档和本次目录的五个 JSON 原件。汇总表不能重建计时。

## 哪些数据参与决策

每批有 1、5、8 或 16 条相同长度的合成序列。前 16 个 token 按每个请求单次上限 `k` 切分，第 17 个 token 固定单步。使用同一批输入、空缓存和一致的权重，比较整个序列的 logits 及逐位置首选 token。上限 1、15、16 已有达到调用次数下界的原生切分，保留这 12 项，未测它们的速度。其余 52 项逐档比较。

| 原始记录字段 | 对应路径 |
|---|---|
| `native` | 首块 k 个 token，之后按单 token 续接的正确原生对照 |
| `repeat` | 同一原生对照重复，估算本档波动 |
| `placebo` | 复用旧计时工具的第三个位置，执行上一轮按调用次数筛出的补丁切分 |
| `patched` | 从头依次填满至 k 的补丁切分 |

[采集进程](../scripts/switch_prefill_trial.py)使用两份独立模型。两次计时分别启动新进程，各档每个路径预热一次，然后轮换四条路径的执行次序，各测四轮。每轮从切分输入前计到最后一次前向结束，包含缓存更新，另记最后一次单步。模型构建、激活、外部比对、卸载和诊断采集都在计时区间外。程序核对每次分流与命中数、启用和卸载事件。各档 8 组，每组 4 条路径。末次单步只有一次，不能推算完整解码阶段 TPOT。

[决策规则](../scripts/switch_prefill_metrics.py)按组计算 `1 − 候选耗时 / 对照耗时`。中位数大于零表示节省时间。两条补丁路径相同就先在组内取平均，避免重复投票。不同则分别与原生比较。只有两条都通过且直接比较也支持填满方案时，才用它替换同样通过的旧切分。仅填满方案通过时选填满，否则保留通过的旧切分或退回原生。

- 总耗时需至少 6 组胜出，两个进程各自的中位数和两种先后顺序的中位数均为正。整体中位数须严格超过 2%、本组相对变化的中位绝对偏差、原生重复的中位数绝对值及其中位绝对偏差四者的最大值。
- 对末次单步按相反方向检查稳定退化，最低门槛为 5%。若满足退化条件，否决候选。8 组只用于筛选，不能保证其他长度、负载、版本或硬件也受益。
- [独立分析进程](../scripts/switch_prefill_costs.py)按批量、实现、切分去重，跟踪两层 GDN 的历史复制、投影、递归、卷积和张量校验，按调用栈扣除嵌套区间。保留未归类时间，其中包含其他层、控制流和观测开销。单次诊断不能计入时延收益，也不能据此推导算子优化上限。

## 后续复核

使用[独立输入与连续解码](SWITCH_DECODE_REVIEW.md)复测下表全部入选项和预设的原生对照。保留本次初筛记录，后续判定另行保存。一个解码步不足以判断连续解码风险。

## 本次观察

在 CPU 上使用 PyTorch 回退实现，未启用加速内核。两个进程各执行 1,040 条完整路径，含预热，总计 416 组有效配对、1,664 条计时路径。各进程均记录 2,200 次补丁命中和 2,200 次原生分流。第三进程做了 104 条独立诊断。三份记录中 logits 最大绝对偏差均为 `1.1920929e-7`，首选 token 全部一致。全过程约 313.5 秒，NPU 用时为零。

52 项中 45 项退回原生，7 项进入补丁审核。表中百分数都是相对于正确原生路径的配对降幅中位数，负号表示更慢。最后一列单独列出采集后的风险复核。

| Batch | 上限 k | 补丁切分 | 总耗时降幅 | 末步降幅 | 末步变慢的组数 | 复核 |
|---:|---:|---|---:|---:|---:|---|
| 1 | 4 | 4＋4＋4＋4＋1 | 9.95% | −3.74% | 7/8 | 留审 |
| 1 | 5 | 5＋5＋5＋1＋1 | 19.79% | 1.66% | 3/8 | 留审 |
| 1 | 7 | 6＋6＋4＋1 | 14.65% | −8.52% | 5/8 | 复测末步 |
| 1 | 10 | 8＋8＋1 | 27.63% | −11.44% | 6/8 | 复测末步 |
| 5 | 5 | 5＋5＋5＋1＋1 | 3.20% | −3.63% | 6/8 | 留审 |
| 5 | 8 | 8＋8＋1 | 25.60% | −4.38% | 5/8 | 留审 |
| 8 | 8 | 8＋8＋1 | 16.06% | −8.58% | 6/8 | 复测末步 |

- Batch 1、上限 5 时，填满方案相对旧切分的总耗时中位降幅为 12.76%，8 组中 7 组更快。上限 7 时填满方案只赢 2 组，保留原切分。相同调用次数也需要直接比较。
- Batch 16、上限 2 时，补丁从 16 次调用减至 9 次，8 组全慢，配对总耗时中位数增加 195.95%。Batch 16 的 13 个受测上限全部退回原生。
- Batch 1、上限 8 时，总耗时中位降幅为 38.18%，最后一步却在 8 组中全部变慢，中位增加 9.96%。原始规则已否决这一项。
- 上表 3 个末步变慢至少 5% 的候选中，第一项只在 5 组变慢，另两项的动态门槛分别达 13.41% 和 8.81%。原规则没有确认稳定退化。为控制复用风险，[后续复核](../scripts/switch_prefill_followup.py)另按固定 5% 界限提示补测，不更改采集结果。其余 4 项也需复现，不自动启用。
- 在 52 组填满方案的独立诊断中，递归计算均为已跟踪部分里耗时最高的一项。它占整条观测路径时间的中位数为 57.22%，显式历史复制为 0.17%，张量校验为 3.76%，未归类为 35.18%。各项中位数单独计算。下一轮优先复核递归调用与块长的关系，保留历史和数值校验。

~~~sh
python -B -X utf8 scripts/switch_prefill_followup.py --probe prefill-probe.json --review prefill-review --extension prefill-extra.json --replay prefill-time --expect "$RESULT_SHA256"
python -B -X utf8 scripts/switch_loop.py joint rewrite inspect
~~~

复核命令要求外部结果摘要，重新核对归档和全部计时，再用仓内原件生成业务待测表。`synthetic=true`、`query_rewrite_measured=false`、`business_requests_credited=0`。即使选择相同的批量，也必须用[原始 357 行](../benchmarks/query_rewrite/README.md)完成两次配对，每次都有主测和补测。先测新原生与新优化，再测老最优与重新运行的新优化。两阶段均覆盖固定 Batch 1、5、8、16，独立做并发和精度验收。[反例测试](../tests/switch_extras/switch_prefill_timing_cases.py)会尝试把合成记录作为主测和补测提交，要求正式验收明确拒绝。

[源码版本、摘要和下一步](SWITCH_READINESS.md) · [波动与顺序反例](../tests/switch_extras/switch_prefill_metrics_cases.py) · [末步风险反例](../tests/switch_extras/switch_prefill_followup_cases.py)
