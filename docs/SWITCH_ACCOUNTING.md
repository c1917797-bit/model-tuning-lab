# 联合实验的租用卡秒与接入工时

[时间留出回放](SWITCH_ADAPTATION.md)可选读一份本地私有成本包。默认关闭。回放先冻结预测、误差和负迁移结果，再把已审核成本关联到对应实验。未提供成本包时，原有输出保持不变。

~~~sh
python -B scripts/switch_joint_holdout.py --accounting PRIVATE/accounting.json --before 2026-12-29
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_holdout_cases.py' -v
~~~

| 每条试验的 cost 字段 | 计量范围 | 不能据此推断 |
|---|---|---|
| `window_card_seconds` | 混合流量两臂的非预热测量窗口乘实际拓扑卡数 | 启动、预热、释放和空闲占用 |
| `total_card_seconds` | 整次配对实验的逐段分配卡数乘持有秒数，再求和 | 其他实验、整轮搜索、未观察策略的节省量 |
| `onboarding_hours` | 完整接入工单中独立复核的实际人时之和 | 机器编译等待、任务墙钟、预测成本 |

窗口已包含在租用期内，两列不能相加。缺失值为 `null`。顶层 `accounting` 给出已核实的租用记录数和接入任务数。下文所有摘要的 JSON 规范化采用 [switch_trial.digest](../scripts/switch_trial.py)，实验 YAML 文本摘要与维护者审核台账一致。

## 成本包和复核

使用 `switch-joint-accounting/v1`，顶层包含 `schema`、`entries` 数组和 `reviews` 对象。每个实验最多一条 entry，含以下字段。

| 字段 | 取值 |
|---|---|
| `experiment_id` | 已采用的联合服务实验 ID，支持已接受及已拒绝的配对记录 |
| `record_sha256` | 已复核的实验 YAML 文本摘要，见 `trials[].sha256` 或 `history_only[实验号].sha256` |
| `transition_sha256` | 对应 `protocol.transition_sha256`，同时要求存在 `implementation_sha256` |
| `author` | 提交人标识 |
| `reservation` | 可选，包含 `lease_sha256` 与 `events` |
| `onboarding` | 可选，包含下文的完整工单和复核输入 |

至少提供一项成本。独立复核人核对原始授权、计费明细、实际进程、完整请求、运行版本和回执，确认租约没有分摊给其他实验，再写入 `reviews[experiment_id]`。字段为 `sha256=digest(entry)`、`state=adopted`、`reviewer`、`reviewed_on`、`review_by`。作者和复核人必须不同，使用小写字母、数字、点、下划线和短横线。日期格式为 YYYY-MM-DD。成本复核不能早于实验及其审核。

`--before` 不含当日，审核有效期按该日前一天与今天中较早的一日检查。待审、未审、退回、失效及尚未可见的成本不进入回放。已采用记录若发生摘要漂移、重复计费、工单不全或版本错配，回放报错。哈希只能检查内容一致性，复核人身份和租约真实性仍需由独立审批流程确认。

## 租用事件

按 UTC 日期核对实验、测量与费用审核。至少一段实际分配区间必须覆盖实验日的某段时间，释放瞬间不属于占用区间。仅有任务开始和结束跨过该日不能证明当天用卡。日志中的终止事件绑定测量原件，它的日期不得晚于实验审核可用日。独立费用审核可以发生在之后，但必须在本次报告截止日前可见且仍有效。

例如实验记为 11 月 1 日，当天已审，4 日被用于预测。若仅日志开始于 1 日，实际分配、释放与原件完成都在 5 日，即使费用在 12 日获批也拒绝该账单。若 1 日实际测量，2 日完成原件并完成实验审核，12 日独立核账，则允许 4 日的预测使用该来源。上述为[临时台账反例](../tests/switch_extras/switch_holdout_cases.py)。

[只用于历史预测的来源](SWITCH_TRANSFER_BUDGET_GUARD.md)与当前目标共用同一份审核包。重复的租约、实付区间、工单、清单或重叠人时在两类记录之间也要检查。顶层 `accounting` 统计全部核账记录，受预算约束的明细只看 `budget`。

在已具备服务基线和完整接入证据的 `joint plan` 命令上加 `--cost-inputs`。第一次选点时，从输出的 `task-cost/request-0.json` 和 `task-cost/implementation.json` 分别取 start 的 workload 与 skill 输入。用同一政策和 `--receipt` 重建后，`task-cost/evidence-0.json` 是结束日志时的 evidence 输入。如有下一次筛选，同时给出 `request-1.json`，编号依此递增。导出会核对方案、运行时、已验证的实测回执及内容摘要。该标志不会自动开始计时、运行实验或分配资源。它会在本地复制私有请求明细，只能输出到受控目录。

`lease_sha256` 是对应租约或一组逐臂分配的原始计费凭证摘要。`events` 为 [task_cost.py](../scripts/task_cost.py) 的原始 JSONL 逐行解析出的对象数组。请保留真实时间戳和全部分配、释放事件。程序复用 `task_cost.measure` 重算卡秒。一次实验可由一个完整租约覆盖，也可按采集顺序逐臂分配，后者需包括两臂的预热和所有重复轮次。固定批量还需逐工况分配。其他共享、分摊或不明租用方式暂不计入。

为使任务日志可复核，三个输入文件需要使用既有回放对象的规范 JSON 文本。写文件使用 UTF-8、无 BOM、无末尾换行，序列化采用 `json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))`。只在已授权的实际流程中记账，不补造缺失日志。

| task_cost 参数 | 文件中的 value | 匹配的摘要 |
|---|---|---|
| start 的 `--workload` | 完整的联合筛选请求对象，包含前序证据、策略和 case 身份 | `protocol.request_sha256` |
| start 的 `--skill` | 数组 `[transition["selected"], transition.get("integration", {}).get("binding_sha256")]` | `protocol.implementation_sha256` |
| 结束的 `--evidence` | 数组 `[receipt["protocol"], receipt["request_sha256"], receipt["cells"]]` | `results.content_sha256`，还须在实验 artifacts 中 |

UTC 纳秒时间须单调，任务覆盖实验日，租约覆盖执行所需的卡数和测量时段。混合流量逐轮按实测窗口校验，固定批量只有中位数，因而只能检查时长下界。此处从不以吞吐量估算值补足缺失的卡时。

## 实际接入人时

`onboarding` 包含 `task`、原始 `catalog`、[已审核 effort 包](../scripts/switch_onboarding.py)、`manifest_sha256`、`integration` 和 `baseline_sha256`。其中 effort 对应字段名为 `effort`。清单摘要取 `digest(work)`，work 为原始 `switch-integration-request/v1`，可从 `effort.manifests` 取回。后两项取自原接入结果，纯复用无 integration 时填 `null`。

[核算代码](../scripts/switch_joint_accounting.py)重建准入、实现与基线联合摘要，检查配置、权重、运行版本和独立审批，调用 `switch_onboarding.reviewed` 复核活动时间。所有被选项及其目录中定义的增量交互都要覆盖，同一任务或清单只记一次。若多个筛选实验复用一次接入，只在归属实验中附上工单。按作者检查跨工单重叠。已知首次分配时间时，接入工作须在此之前完成。

成本包、工单明细、租约与原始回执仅在本地审核，勿提交 Git。回放报告仅输出数值、审核日期和摘要。测试中出现的卡秒和人时均来自临时台账，不能作为实际模型收益。
