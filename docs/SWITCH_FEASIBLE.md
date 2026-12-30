# 在合格的切分中选择复测对象

[首步诊断](SWITCH_ONSET.md)有一组值得保留的反例。Batch 8、单次预填充上限 8 时，原切分 `8+8` 的总时延低，但两族的首步都慢了 5% 以上。拆成 `8+7+1` 后，两族均通过原生对照。旧策略仍然要求拆尾胜过原切分，最终只建议排查反转。这里把方案资格和相对排名分开。

## 复测和回放

从上面首步诊断的 Bash 示例继续，沿用 `base` 数组和外部保存的两份摘要。先把脚本和依赖版本固定在 Git 提交中。首次采集只用空闲本地 CPU，输出目录须为新目录。将采集命令输出的 `result_sha256` 另存为 `FEASIBLE_SHA256`，再做回放。

~~~bash
python -B -X utf8 scripts/switch_loop.py joint rewrite inspect
params=("${base[@]}" --feedback-sha256 "$FEEDBACK_SHA256" --onset onset-test --onset-sha256 "$ONSET_SHA256")
python -B -X utf8 scripts/switch_feasible_review.py "${params[@]}" --out feasible-test --choice 8 8
python -B -X utf8 scripts/switch_feasible_review.py "${params[@]}" --replay feasible-test --expect "$FEASIBLE_SHA256" --choice 1 5
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_feasible_*cases.py'
~~~

[采集与回放入口](../scripts/switch_feasible_review.py)复核上游记录、输入摘要、Monkeypatch 包和脚本版本。新一轮仅重新做逐层校验与两进程连续计时，复用前一轮缓存交叉结论作为诊断背景。保存 `plan.json`、`alignment.json`、`direct0.json`、`direct1.json` 和 `result.json`。回放不执行载荷。每次新采集使用不同的时钟，不能直接套用本次摘要。

## 选择与回退

1. [逐个判定](../scripts/switch_feasible_policy.py)同一批量和切分上限下的两族输入。原生对照将首块后的 token 逐个处理。两种切分必须各自对照原生，复用原有的总时延降幅、A/A 噪声、胜次、顺序及两进程检查。首步、末步、解码和最慢一步均不得触发 5% 回退线，两个独立的半组也要过关。
2. 只有一个合格方案时直接进入复测。两者合格时，拆尾须在两族直接比较中均通过才优先。两种切分相同时只算一项。两者均不合格就保留原生。
3. [复测计划](../scripts/switch_feasible_audit.py)保留每个当前合格项和上次推荐项。另覆盖四个批量、历史反转、两族意见不一致和阴性对照。按双族成组付费。同组可同时履行多项要求，枚举可承担的非空子集交给[最小代价覆盖求解器](../scripts/switch_planner.py)。费用取自上次测得的整组纳秒数。同价时按固定的组合顺序打破平局。小规模穷举另行[核对最优解](../tests/switch_extras/switch_feasible_audit_cases.py)。
4. 新进程重新验证相同权重、输入、逐层状态、贪心输出和卸载恢复。两轮采用相同输入复测计时稳定性，不能判断对新输入的泛化。再次选中同一非原生切分才进入 CPU 人工复核。未测项无成绩，未复现的推荐退回原生，禁止自动启用。

## 本次复测

CPU 小模型、合成 token，预填充 16 个 token 后连续贪心解码 8 步。列中数值为相对同一原生对照的配对时延降幅中位数，单位 %，负数表示变慢。每行 16 个四臂配对块，预热不计入降幅。输入族沿用 `distinct` 和 `shared`。上限 10 是允许的最大块长，实际拆尾仍为 `8+7+1`。

| Batch | 上限 | 输入族 | 原切分总计 | 首步 | 末步 | 拆尾总计 | 首步 | 末步 | 拆尾合格 |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | 5 | distinct | 13.62 | -2.37 | -4.13 | — | — | — | 同一切分 |
| 1 | 5 | shared | 13.25 | -6.24 | -2.74 | — | — | — | 同一切分 |
| 1 | 10 | distinct | 14.95 | -7.63 | -4.64 | 10.17 | -1.94 | -3.13 | 是 |
| 1 | 10 | shared | 14.50 | -5.92 | -2.52 | 7.43 | -0.19 | 1.43 | 是 |
| 5 | 6 | distinct | 7.40 | -4.22 | 3.77 | -0.87 | -7.25 | -1.20 | 否 |
| 5 | 6 | shared | 0.24 | -10.97 | 1.79 | -2.37 | -2.18 | 5.03 | 否 |
| 8 | 8 | distinct | 8.74 | -9.10 | 0.15 | 4.54 | -6.15 | -2.82 | 否 |
| 8 | 8 | shared | 6.41 | -11.82 | -1.65 | 3.47 | -3.01 | -2.22 | 是 |
| 16 | 8 | distinct | -2.99 | -6.97 | -4.04 | -7.45 | 0.55 | -2.55 | 否 |
| 16 | 8 | shared | -3.95 | -8.81 | 4.68 | -9.87 | -4.70 | 0.23 | 否 |

- **Batch 8、上限 8** 上轮拆尾相对原生的总时延降幅为 5.84% 和 3.81%。本轮仍快，但 `distinct` 首步慢了 6.15%。上轮合格、本轮失格，撤回推荐。
- **Batch 1、上限 10** 本轮拆尾两族均合格，但上轮 `distinct` 最慢一步回退 5.86%。不能取最好的一轮。
- **Batch 1、上限 5** 原切分本就以单 token 结尾。上轮 `distinct` 末步回退 5.25%，本轮降为 4.13%，但前半组最慢一步回退 5.64%。`shared` 首步也越线。看不到稳定的末步单点原因。
- **Batch 5、16** 都未同时通过两族，保留这两条负例。在没有新的时钟或状态证据之前，不据此开发新算子。

### 用原生重复对照检查时钟波动

后续的[逐步检查](SWITCH_STEP_FEEDBACK.md)把下面的手动复算扩展到解码的八个固定位置，保留原约束，另查中间步和峰值位置的变化。诊断排序先使用第一轮记录，再单独用复测结果核对。

按相同的输入族、批量、上限和指标对齐两轮。只在复测覆盖的十个条件上比较，逐项数四个保护指标中位数的越线次数。每条臂每轮最多 40 项。这里把实际运行的四条臂拆开统计，包含上限 5 时切分相同的两次执行。正式决策在切分相同时仍合并估计，并检查半组稳定性。

| 与原生比较的臂 | 首轮 | 复测 | 同一条件同一指标连续越线 |
|---|---:|---:|---:|
| 原生重复 | 0 | 2 | 0 |
| 原切分 | 10 | 9 | 7 |
| 拆尾臂 | 3 | 4 | 0 |

原生重复也出现了单轮越线。原切分连续越线的 7 项中有 6 项是首步，另 1 项为最慢一步。拆尾臂的越线没有落在相同位置。这组数据支持优先检查原切分的首步，不能用来放宽拆尾的安全阈值或确认因果。

在前述两份记录均通过各自的回放校验后，可在仓库根执行以下只读核对。

~~~bash
python -B -X utf8 - "$ONSET_SHA256" "$FEASIBLE_SHA256" <<'PY'
import sys
from pathlib import Path
from collections import defaultdict
sys.path.insert(0, "scripts")
import switch_onset_audit as audit
from switch_adaptation import _load
from switch_trial import digest, require

def flags(folder, pin):
    root = Path(folder).absolute().resolve()
    plan = _load(root, "plan.json")
    saved = _load(root, "result.json")
    raw = {m: _load(root, m+".json") for m in plan["modes"]}
    require(digest(saved) == pin and digest(plan) == saved["report"]["plan_sha256"]
            and digest(raw) == saved["report"]["observations_sha256"], "wrong run")
    blocks = defaultdict(dict)
    for m in audit.t.DIRECT:
        audit.collect(plan, raw[m], m, raw["alignment"]["answers"], blocks, {})
    result = {}
    for c in plan["cells"]:
        key = c["input"], c["limit"]
        rows = list(blocks[key, True].values())
        result[key] = {arm: audit.policy._check(rows, "native", (arm,))["veto"]
                       for arm in ("repeat", "patched", "placebo")}
    return result

old = flags("onset-test", sys.argv[1])
new = flags("feasible-test", sys.argv[2])
for arm in ("repeat", "patched", "placebo"):
    a, b = [{(k, m) for k in new for m in run[k][arm]} for run in (old, new)]
    print(arm, len(a), len(b), len(a & b), sorted(a & b))
PY
~~~

### 成本与业务边界

[窗口核算](../scripts/switch_feasible_cost.py)按各自进程的时钟从预填充开始计到最后一次解码结束，包含选 token、四个对照臂和预热。旧记录 8 组共 127.927 秒。其中 5 组 87.174 秒，跳过的 3 组均为 Batch 1，上限分别为 6、7、8。三组合计 40.753 秒，占旧窗口的 31.86%。这个比例仅描述历史工作量。新复测 5 组活跃窗口 83.865 秒，含预热 9.140 秒。整轮耗时约 132.6 秒，另含进程启动、输入与证据复核、逐层验证和卸载。不能从窗口占比推断端到端提速或节省卡时。

[正式业务协议](../benchmarks/query_rewrite/README.md)由每次计划和回放重新读取并校验。本次没有业务测量，下面每一项仍需独立授权后执行。每一格均含一次新优化版与对应对照的独立配对，保留全部 357 行和原始重复权重。320 行主测、37 行补测，补位单列。在线并发报告另做。

| 固定 Batch | 补位行数 | 新原生对新优化 | 老最优对新优化 |
|---|---:|---|---|
| 1 | 0 | 未测 | 未测 |
| 5 | 3 | 未测 | 未测 |
| 8 | 3 | 未测 | 未测 |
| 16 | 11 | 未测 | 未测 |

[结果与摘要](SWITCH_READINESS.md)可用于复核本次采集。原始时钟和本地包留在采集机。新旧模型生产 checkpoint、分词器、精度和设备性能仍待验收。
