# 复核固定批历史是否改变了换模选点

这条离线流程回答两个问题。去掉已审核的暂缓决定，选点会不会变？被暂缓的方案后来独立复测时，是否再次出现问题？前者只需要当日材料，后者还需要真实的后续原件。全程不启动设备，不训练服务模型。

## 1. 固定当日决策并重放

从仓库根目录执行。按[日期留出](SWITCH_REWRITE_CUTOFF.md)准备 `reserves.json`，在 `case.json` 绑定它的 `rewrite_reserves_sha256`。建册和规划使用同一个不晚于今天的日期。只有实验和审核均在该日之前完成的历史才可用。使用离线策略，准备好私有目录，输出子目录须尚不存在。

~~~sh
python -B -X utf8 scripts/switch_loop.py joint plan ../private/case.json ../private/profile --before 2025-01-03 --rewrite-reserves ../private/reserves.json --review-audit --out ../private/run-03
python -B -X utf8 scripts/switch_loop.py joint plan ../private/case.json ../private/profile --before 2025-01-03 --rewrite-reserves ../private/reserves.json --review-audit --replay ../private/run-03
~~~

示例从尚无筛选回执的时点开始。已有筛选时，两条命令都按执行顺序追加每个 `--receipt FILE`，并保留原策略、[租约和诊断参数](SWITCH_SCREEN_PREFIX.md)。重放会核对 `checksums.json` 并重新计算输出。进入选点后，`report.json` 的 `review_audit_sha256` 应等于 `review-audit.json` 的对象摘要。

`reviewed` 使用已审核的暂缓清单，`baseline` 仅关闭这项过滤。两者共用相同的报价、预算、已核实观测及租约，分别更新预测和续步阈值。中断后可重新选点，只有通过核验的观测才能推进。比较止于动作或候选首次分叉。不能把实际回执改签给另一分支。

| `draws[].change` | 含义 |
|---|---|
| `same` | 动作、候选和方法相同，排序仍可能变化 |
| `method_only` | 候选和动作相同，选点方法变化，例如两步变一步 |
| `direct_hold` | 选点分叉，基准分支所选候选被直接暂缓 |
| `indirect` | 其他分叉，例如移除可支付的后继后改变了首选 |

每次选择都保留预算摘要。`spent_ns` 在有已核账租约时包含已完成筛选的计费额和中断费用，`interrupted_ns` 是其中的中断部分，不可再相加。`diagnostic_ns` 单列此前的诊断费。`remaining_ns` 已考虑筛选额度和任务总额两项限制。没有租约时，筛选账面扣费不能证明设备实际占用。

## 2. 从运行目录打包一天

把以下代码存为 `../private/pack-day.py`。运行目录提供生效的 case、profile 和 policy。报价册和原始筛选回执从当时的输入读取。请把新文件放在运行目录之外，保持校验清单不变。

~~~python
import json
import sys
from pathlib import Path

sys.path.insert(0, "scripts")
from switch_query_rewrite import _load as read
from switch_trial import digest

run_dir, reserves, target, *receipts = map(Path, sys.argv[1:])
report = read(run_dir / "report.json")
audit = read(run_dir / "review-audit.json")
assert digest(audit) == report["review_audit_sha256"]
assert audit["before"] == report["history_before"]
day = {k: read(run_dir / (k + ".json")) for k in ("case", "profile", "policy")}
day["reserves"] = read(reserves)
for key, value in day.items():
    assert digest(value) == audit[key + "_sha256"]
day.update(before=audit["before"], audit_sha256=digest(audit),
           receipts=[read(file) for file in receipts], options={})
with target.open("x", encoding="utf-8") as dst:
    json.dump(day, dst, allow_nan=False)
print(digest(day))
~~~

~~~sh
python -B -X utf8 ../private/pack-day.py ../private/run-03 ../private/reserves.json ../private/day-03.json
~~~

有筛选回执时在命令末尾按原顺序追加文件路径。若原运行使用额外输入，写入前把 `options` 改为对应参数。按需填入对象 `screen_allocation`、独立摘要 `screen_allocation_sha256`、本地路径字符串 `screen_diagnostic` 和 `screen_model`、对象 `aux_trace`、布尔值 `calibration_audit`。保留可读的诊断目录。私有包不要提交。

## 3. 可选的事后复测包

每份 `--outcome` 文件对应一个日期和一个精确计划，顶层只有以下三个字段。先用[历史导出与独立审核](SWITCH_REWRITE_HISTORY.md)准备该次复测的新观察和审核。不得复用当日选点已使用的历史、筛选、诊断凭据或其他复测的执行记录。

| 字段 | 内容 |
|---|---|
| `receipts` | 固定 Batch 1、5、8、16 的正式回执对象数组。依次放新原生对照主测、补测。已完成旧模型对照时再放其主测、补测，共两份或四份 |
| `accounting` | 该次复测的[完整核账输入](SWITCH_REWRITE_TASK.md)，包括 `price`、`limit_ns`、`ledger`、`task_manifest`、`task_sha256`。按原运行补齐决策、租约、失败账和诊断等，JSON 材料嵌入对象，诊断路径保留字符串 |
| `expected` | 包含新 `observation`、带日期的 `review` 和独立 `review_sha256`，涉及质量否决时另附 `quality` 原件 |

`review.observed_on` 必须等于对应日的 `before`，`reviewed_on` 可在当日或以后。`observation.plan_sha256` 必须命中当日报价册。同一计划每天最多一份复测包。复算观察摘要须与审核对象一致。

## 4. 汇总和解读

复测包也要通过[同钟时序核验](SWITCH_REWRITE_CUTOFF.md)。`chronology=same_clock_checked` 表示存在同一时钟的已核实边界。检查的是新任务首次筛选、中断和正式计时的开始时间。只比较最后释放会漏过两次执行重叠的情况。`date_only` 表示没有可比较的单调时刻，只能依据外部审核日期和身份核验。每个时钟单独判断，不能据此推断其他来源也在同一时间轴。

若当日两条策略共同经历筛选失败，后续复测应晚于这次失败的审核时刻。两条策略第一次分叉后，仅在一条路径上发生的中断和开销不能改变已冻结的对照。原始时钟摘要与时刻留在私有输入中。

每个 `OBJ_SHA` 位置都填对应文件的独立对象摘要。使用 [switch_trial.digest](../scripts/switch_trial.py) 对解析后的 JSON 计算，不能用文件字节摘要。打包示例打印的值供核对，来源、日期、签发人和记录完整性仍须外部确认。

~~~sh
python -B -X utf8 scripts/switch_loop.py joint rewrite review-impact --day ../private/day-03.json DAY03_OBJ_SHA --out ../private/choices.json
python -B -X utf8 scripts/switch_loop.py joint rewrite review-impact --day ../private/day-03.json DAY03_OBJ_SHA --day ../private/day-04.json DAY04_OBJ_SHA --outcome ../private/later-a.json A_OBJ_SHA --outcome ../private/later-b.json B_OBJ_SHA --out ../private/impact.json
~~~

每天只传一份 `--day`，按日期严格递增。先重建全部选点并核对审计摘要，再读取复测。输出文件必须尚不存在。看 `days` 和 `counts` 时以天为单位，只有直接暂缓才评价被暂缓方案。

- `repeat_failure` 表示同一对照再次出现稳定退化，或相同质量协议下再次否决。用 `matched_reasons` 核对具体批量和指标是否也一致。
- `possible_false_hold` 表示两组对照完整、性能稳定且未见退化，值得复核原暂缓决定。不能据此解除质量否决。
- `unscored` 表示缺少可判定的复测证据。`no_direct_hold` 表示当日没有直接暂缓。

只有分叉双方都具备四份完整的 `offline_engine` 回执时才计入 `paired_days`。以卡纳秒计，`formal_delta_ns` 和 `failure_delta_ns` 分别为审核分支减去基准分支的正式测量、失败尝试实际占用差。缺少配对时差值为 `null`。它们不含筛选和诊断，不能推算全程节省，`actual_savings_ns` 始终为 `null`。夹具合成时钟只能检验流程，不与正式测量混算。

关闭审计只需在新规划中省略 `--review-audit`。若还要停用历史过滤，重新建册时不传 `--history` 及关联的质量材料，更新 case 和策略绑定后另起一轮，保留原记录。

## 5. 当时的报价能否支持后续四档实测

不增加新的输入。同一条 `review-impact` 命令先重放当日选点，再从复测原件核对正式与失败费用。每个结果中的 `reservation` 使用当日冻结的 [四段报价及预留](SWITCH_REWRITE_RESERVE.md)。后续复测即使使用了更宽松的单价或总额，也不能改写当日的报价。只核对独立复测对预留的要求，不能把缺口当作实际节省或实际中断。

1. 在每个段落交接处，累计已经结束的正式测量和此前的失败费用，包括本段重试前已用的费用。加上当日尚未执行各段的报价。将四段全部完成时的实付也列入比较。取最大值 `peak_required_ns`，并记录此时已完成的段数 `peak_after_sections`。整项筛选与诊断费用按原任务另行核对。
2. 计算相对原始报价的 `unprotected_gap_ns` 和相对实际预留的 `observed_gap_ns`。任何已见前缀超出预留都记为 `shortfall`。只有完整四段都足额才记为 `covered`。仅有第一组且尚无缺口，记为 `unknown`。
3. 读取 `reservation_coverage`。每天取最后一次可比决策中两个策略提出的候选并去重。无候选不进入分母。没有独立复测的候选计入 `missing`，只有两段的计入 `incomplete`。所有缺测以及暂未超支的部分复测合为 `unresolved`。下界 `min_shortfalls` 只含已证实缺口，上界 `max_shortfalls` 再加入全部未决项。两者是次数范围。它们不代表未执行实验的费用上限，也不涵盖从未提交的选点日期。

例如三个候选日中，一次缺测，一次完成前两段并发现缺口，一次仅有前两段且暂时足额。则有一次已知缺口，两次未决，最终可能有一至三次缺口。未审核或预算不足的总账留在原任务，不得改写成完成的复测标签。

以下离线回归使用原始 357 行排批和模拟时钟。运行时无需设备。

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_rewrite_impact_cases.py'
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_rewrite_*_cases.py' -k switch_rewrite_history -k switch_rewrite_quality -k switch_rewrite_cutoff
~~~
