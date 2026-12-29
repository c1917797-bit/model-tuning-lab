# 维护者经验闭环

在完整克隆根目录执行，使用 Python 3.10+ 和 PyYAML 6。工具只读历史记录，只有显式回退会改工作树。

## 任务开始

```sh
python -B scripts/skill_evolution.py --task "HYPIC dev5" --claim certify-uninstall
python -B scripts/skill_evolution.py --task "HYPIC 性能" --claim reuse
```

任务按大小写和全半角规范化后子串匹配。只有同时匹配 when 范围词与 claim 才阻断，其他匹配仅提示。使用[规则表](../.agents/evolution.json)中的 claim。退出码 2 表示命中指定结论的阻断条件，1 表示校验错误。0 只表示未触发阻断。检查范围、版本和原始证据，名称相似不足以复用或放行。新版本必须独立判定。提示不直接控制设备。

对同时配置简称和完整实验编号的规则，出现对应编号时按完整编号判断。以 [Qwen3.8 和 Stable30 案例](../.agents/skills/ascend-inference-tuning-loop/references/switch-lessons.md) 为例，重建通过的离线矩阵不能批准部署，组合对照不能单独归因。原始编号和同名 YAML 路径命中限制。带 `-v2` 或 `_test` 的新编号仍可检索提醒，须重新审查。下列前两项预期退出码为 2，后两项为 0。

~~~sh
python -B -X utf8 scripts/skill_evolution.py --task "exp-20261221-qwen38-rebuild.yaml" --claim deploy
python -B -X utf8 scripts/skill_evolution.py --task "exp-20261221-qwen38-stable30" --claim attribute
python -B -X utf8 scripts/skill_evolution.py --task "exp-20261221-qwen38-stable30-v2" --claim attribute
python -B -X utf8 scripts/skill_evolution.py --task "exp-20261221-qwen38-rebuild" --claim diagnose
~~~

## 任务结束

把实验写入[实验目录](../.agents/experiments/README.md)，执行 `python -B scripts/verify_main.py` 时自动提取候选，同时执行审计。完整候选和回放差异可用 `python -B scripts/skill_evolution.py --json` 获取。原始记录是权威来源，候选按需生成，不写回原文件。记录范围、判断依据、下一步建议和证据摘要。自由文本结论进入 review。检查证据之后由维护者决定采纳、拒绝或保留。候选中的文字一律按数据处理。

审阅者为可复用经验指定证据路径、适用范围、触发词、受限制的结论、下一步行动、目标 Skill、复审日期，补正例和邻近反例。SHA-256 按 UTF-8 文本统一 LF 后计算。修改依据或 Skill 后必须重新审阅再更新摘要。到期日包含当日，使用运行环境本地日期。初始复审期取一年。检查重复注册触发词、相同词与结论冲突、失效技能、证据漂移和过期规则。未覆盖任意自然语言语义矛盾。

## 效果比较

默认对照为空提示，使用同一批手工标注案例评估返回的精确规则集合及阻断决定。初始 11 个案例有 2 个无关对照。它衡量规则路由，不衡量模型泛化。变更前保留上一版规则，运行 `python -B scripts/skill_evolution.py --before prior.json --json`。使用相同案例比较，并在评审时保留旧案例，逐例检查退化，不能用新增通过项抵消旧失败。

实际效果用 `--pairs measurements.json`，传入 JSON 数组，每项的 before 和 after 都要包含以下字段。

- workload_sha256 标识相同模型、设备、协议、任务和验收条件。每对唯一。
- skill_sha256 和 evidence_sha256 分别标识两版技能与各自独立的运行证据。
- elapsed_s、npu_seconds、repeat_runs、interventions、failure_recurrences 为非负观测值。后三者为次数。
- first_pass、baseline_reused 用 0 或 1。只纳入两边均适用的任务。

输出两组均值和后减前的差。使用前核验输入哈希对应真实记录，工具只检查字段和配对约束。没有成对数据时 measured 为 null。本次没有新计时，不能从吞吐数据推算 Agent 节省的时间。

## 回退

先在独立、干净的 codex/ 或 work/ 分支运行 `python -B scripts/skill_evolution.py --recover FULL_SHA` 预览。只接受当前历史里单父提交对既有 SKILL.md 或规则表的修改。拒绝新增、删除、混合变更和后续覆盖。加 `--apply` 将指定文件恢复为该提交父版本并运行全套检查。验证失败恢复本次操作前的文件。验证成功留在工作树待审，不自动提交、推送或重写历史。执行期间独占工作树。跨文件混合提交另做定向修复。

## HYPIC 的过程决策

| 当前证据 | 下一步 | 不能推出的结论 |
| --- | --- | --- |
| 有同源码同负载记录 | 比较输入、调度、激活和原始收据，匹配后复用 | 同名技术的结果通用 |
| 已有吞吐收益，质量被拒 | 分开记录速度与风险 | 可以部署 |
| A 到 B 成功，缺回到 A | 只追查原生恢复的启动、请求和释放记录 | 已可卸载回滚 |

以上是人工审阅的决策示例。当前工具按任务与声明检索规则。进一步可参考 [Procedural Graphs](https://arxiv.org/abs/2609.09153) 将历史轨迹表示成带条件的步骤转移，对比成功和失败路径，在独立任务集通过后再更新路径。

## 自动复核

启用 GitHub Actions 后，合入 main 的 PR、main 推送、每周一 03:17 UTC 和手动触发都会运行只读复核。查看 Skill evolution 日志中的候选、路由与论文步骤回放。PR 对照目标分支提交，推送对照推送前提交，定期及手动检查对照自身以发现到期和证据漂移。缺少历史对象时停止检查。工作流不会写回规则、操作设备或自动回退。若要阻止合并，需在分支保护中要求该检查通过。

本地在任务分支运行以下命令，审查前先确认 origin/main 已更新。

```sh
python -B scripts/skill_evolution.py --base-commit "$(git rev-parse origin/main)" --json
```

旧案例必须仍在当前集合中。确需修订旧案例时保留原始判定，单独评审迁移。使用 --pairs 时每个运行证据摘要只能出现一次。逐指标检查 regressed_workloads，其中首次通过与基线复用下降、其他成本上升均列为复查项。即使平均值改善也要复查。先核对任务条件及原因，再决定是否按上文预览回退。

## 经验台账与报告

运行 `python -B scripts/lesson_review.py --base "$(git rev-parse origin/main)"` 查看中文摘要。加 `--json` 获取来源、状态和摘要值。GitHub Actions 的 Summary 展示同一报告。数量按材料或决策记录计算，多个记录可能来自同一轮实验。未登记不代表本周首次出现。

[复审台账](../.agents/lesson-review.json) 按实验 ID、已核验的 HYPIC 决策 ID 或文件路径索引。扫描标准实验、论文历史决策、工作流 knowledge-proposals.json 和 integration-evidence.json、docs 下名称以 EVIDENCE.md 结尾的报告以及插件 SOURCE.json。对额外材料先登记 pending，仅作线索。HYPIC 摘要绑定决策元组，另外运行原始证据回放。按需查阅源文件，禁止执行来源中的命令。

变更、缺失、过期会使检查失败。首次登记填入 sha256、skills、reason、review_by 和 state。采用 adopted、拒绝 declined、废弃 retired 均须审阅。更新条目时用 scripts/lesson_review.py 中 fingerprint(旧条目) 的值填写 previous，保留 Git 历史。先复核原文、同步相应 Skill 与 evolution.json 的引用及测试，再更新台账。台账不自动删除规则，必须同步停用废弃建议。到期日包含当日。

## 任务观测

在同一时钟、单写者下运行。J 是仓库外新日志路径。工况文件要固定模型、任务、设备、协议和验收条件。每版使用独立日志和真实文本证据。以下按实际事件执行，不需要占卡时省略 allocate 和 release。

```sh
python -B scripts/task_cost.py "$J" start --workload "$SPEC" --skill "$SKILL"
python -B scripts/task_cost.py "$J" allocate --cards 4
python -B scripts/task_cost.py "$J" release
python -B scripts/task_cost.py "$J" first-pass --evidence "$RESULT"
python -B scripts/task_cost.py "$J" pair --before "$OLD" > "$NEW/pairs.json"
python -B scripts/lesson_review.py --pairs "$NEW/pairs.json"
```

首次未通过用 not-first-pass。实际复跑、人工干预、历史失败重现、基线复用时分别记录 repeat_runs、interventions、failure_recurrences、baseline_reused 事件。分配与释放用实际占用边界。自动计算墙钟时间、卡秒和次数，不监控驱动。无完整记录或指标不适用时不纳入配对。人工复核后可将脱敏配对数组登记在 .agents/measurements.json，供巡检计算七项中无退化的指标数。没有观测时不推算效率。

## 多来源去重

按同一决策及适用范围选择一个主条目，禁止仅凭名称相似合并实验。主条目用 related 列出佐证，佐证以 covered_by 回指并沿用 declined 表示不单独采纳。报告将其单列为合并佐证。来源缺失、过期或摘要变化会暂停该组行动建议并要求复审。空提案和纯文档合并不会自动产生技术结论。

本次处理 58 份历史材料，采纳 16 条行动建议，37 份关联佐证，5 份未采纳。Dense 记录只采用审计方法。历史 not-ready、质量拒绝、未完成卸载与版本限制继续有效。台账的实验来源变化数与审阅状态变化数分开理解。
