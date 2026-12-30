# 从固定批原件复算报价

[报价工具](../scripts/switch_ascend_quote.py)处理两个问题。已有完整证据时，重放[四段原始计时、真实 Rank 步与结算](SWITCH_REWRITE_HISTORY.md)，按各臂各档重新估价。首次接入时，列出无法从原生筛选参考推断的缺口，另提供单档计价函数。仅产生[审核草案](SWITCH_ASCEND_REVIEW.md)，不授予设备访问、租约、成绩或部署资格。

## 首次换模

独立采集四组短时校准原件时，按[首次换模的四档短时校准](SWITCH_ASCEND_CALIBRATION.md)逐臂冻结输入、申请新授权、核对真实 Rank 时钟与结算，再构建审核草案。

`python -B -X utf8 scripts/switch_ascend_quote.py --gaps` 输出缺口并返回退出码 3。若已有原生短样本，可调用 `cold_start(catalog=catalog, cohort=cohort, capture=result, expected_sha256=pin)`。它先用[原生参考审核](SWITCH_ASCEND_REFERENCES.md)核对独立摘要、输入、两轮输出、资源释放与收费，返回已见的批宽。此类原件只有整场租约，无法分离每档的启动、分组、各阶段令牌和释放成本。即使四档都出现，也会明确保留全部缺失费率。

已经独立批准且采集了固定批校准样本时，可使用以下最小接口。调用方须先核验原始请求、有效配置、模型、硬件、运行时、分词器、卡映射、时钟域、样本身份、激活和释放。每组必须通过 `switch_rewrite_execution.verify` 或相同的受信审核链。不能用答题日志、无 Rank 步的时间戳、合成轨迹或分析器计时替代。

~~~python
from switch_ascend_quote import estimate_batch, verify_incumbent

row = estimate_batch(
    verified_groups,
    batch=width, startup_ns=first_start - lease_start,
    release_ns=lease_end - last_finish, mtp=cfg["mtp"],
)
old_pin = verify_incumbent(
    old_original, expected_sha256=approved_old_pin,
    case=case, old=old_profile, image=image,
    archive_sha256=archive_pin, hardware_sha256=hardware_pin,
)
~~~

`verified_groups` 是一次连续激活中同批宽的计时组。每组含 `start_ns`、`requests` 和 `execution.ranks`。请求保留真实的 `input_tokens`、`tokens`、`end_ns`。启动从租约起点到首组提交，释放从末组最晚完成到租约结束。若一次激活包含多档，按各档实际计时分组，并对后续将独立启动的每档各预留完整启动和释放时间。不要用一个批宽或控制臂推算其他档。

分别为旧最优、新原生和各候选准备 Batch 1、5、8、16 的返回行，交给 `switch_ascend_review.draft` 的 `quotes` 参数，传入独立核验的 `old_best_evidence_sha256=old_pin`。[旧端选择器](SWITCH_ASCEND_INCUMBENT.md)可从历史原件恢复旧配置。`verify_incumbent` 会重放独立审核的同模型原件，检查旧端设置与胜出臂一致。审核方仍须判断是否覆盖最优配置及独立精度。未证实则不派发。短筛选的 `case.price`、启动、复采预算和扣除在途开销后的剩余卡时与墙钟须单独评估。校准不能计作正式性能或质量结果。

## 已有完整历史

1. 取同一轮 `switch_large_cycle.run` 返回的 `plan` 和 `evidence` 原件。必须保留两次对照各自的主测和补测、原任务、计时及完整结算。旧最优仅在完成前置对照后才出现，不能用前两段替代。
2. 审核方核实旧最优选择、模型及环境可比性和历史适用范围。将下表字段作为独立选择记录，并在原件目录之外留存其 `switch_trial.digest`。不接受程序自动挑选旧最优或忽略退化。程序只复算价格，历史性能回归和质量否决继续由原评审流程处理。
3. 文件仅放在仓外私有目录。原始工单及实现目录须与实际双模型绑定。可选择 `--patch-sha256` 指定已审核的同一优化插件。配置、补丁、镜像、观察包、控制臂、硬件、模型、分词器、运行时、题集或生成策略发生变化时，须按新条件另取证据。

| 选择记录字段 | 值 |
|---|---|
| `schema` | `switch-ascend-quote-selection/v1` |
| `plan_sha256`、`evidence_sha256` | 各自 JSON 对象的 `switch_trial.digest` |
| `reviewer_sha256` | 独立审核身份摘要 |
| `old_best_evidence_sha256` | 另一次同模型对照的[旧基线原件文件](SWITCH_ASCEND_INCUMBENT.md)字节 SHA-256 |

~~~sh
python -B -X utf8 scripts/switch_ascend_quote.py \
  --plan "$PRIVATE/plan.json" --evidence "$PRIVATE/evidence.json" \
  --catalog "$PRIVATE/catalog.json" --image "$PRIVATE/image.json" \
  --selection "$PRIVATE/selection.json" --selection-sha256 "$SELECTION_SHA256" \
  --old-original "$PRIVATE/old-best.json" --archive-sha256 "$ARCHIVE_SHA256" \
  --hardware-sha256 "$HARDWARE_SHA256" --out "$PRIVATE/repriced-draft.json"
~~~

单次仅生成该证据所绑定的一个候选草案。标准输出另含草案、原始观测、独立选择及计价脚本摘要，须一起留档。后续仍须按[派发协议](SWITCH_LARGE_DISPATCH.md)重查实际模型、容量、正式报价和授权。

## 计价边界

- 使用原始[计时分解](../scripts/switch_rewrite_timing.py)按共享墙钟取各阶段的活动区间并集。多 Rank 分片的逻辑 token 只计一次，混合阶段保守地同时计入预填充和解码时长。解码速率用首 token 后的输出数。若有 MTP，草稿速率以实际草稿位置除以包含验证的全部活动时间。各组速率向下取整后取最低值。没有有效解码、启用 MTP 却没有草稿、或低于整数速率分辨率时拒绝报价。
- 正式历史仅用主测非预热组估计分阶段速率。所有分组都用于检查账单上界。启动和释放取各次激活的最大值。组开销取相邻组间隙加上超出模型估时或 Rank 活动时间的较大残差。按完整输出上限以及独立草稿成本交给[卡时估算器](SWITCH_REWRITE_COST.md)。这是对原始运行的保守拟合，未来更长输出、不同到达分布、编译、独立审计及未观测风险仍应留预算。
- 设备数必须与原始激活卡数相同。预留额外空闲卡的记录不能直接折算。诊断与合成夹具只能检查算法，无法产生正式草案。

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_ascend_quote_cases.py' -v
~~~
