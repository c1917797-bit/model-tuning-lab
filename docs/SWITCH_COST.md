# 用历史工时校准接入成本

[接入图](SWITCH_GRAPH.md)求解器同时考虑单个实现的成本和两项实现一起使用时的额外成本。先审查原始目录的实现、形状、互斥条件和估时，再用独立复核的实际工时修正成本。没有历史记录的项目沿用原估时。

## 查看与应用

在仓库根目录运行。第一条仅检查[示例目录](../examples/switch_graph/catalog.json)和摘要。第二条运行可重复的合成反例，不会读取硬件。

~~~sh
python -B scripts/switch_cost.py examples/switch_graph/catalog.json
python -B -m unittest discover -s tests/switch_extras -p 'switch_cost_cases.py' -v
~~~

已有经过复核的历史包时，先预览，再将同一份材料传给 `prepare`。输出目录须为新目录。已有原始配置文件时，使用 `--config` 指定。

~~~sh
python -B scripts/switch_cost.py CATALOG.json --effort EFFORT.json
python -B scripts/switch_p0.py prepare MODEL.py CATALOG.json --effort EFFORT.json --out NEW_DIR
~~~

控制器把新目录和变更解释写到 `NEW_DIR/effort.json`，再把其中的 `catalog` 交给 `switch_graph.analyze`。核对 `effort.json` 中的 `calibrated_sha256` 与 `graph.json` 中的 `catalog_sha256` 一致。原始文件不变。复现实验要保留原始目录、历史包、证据和输出，不应以已校准的目录再次累计相同工时。

## 观测和复核约定

历史包由维护者在获准环境中整理。只保留任务编号和证据摘要，用别名代替人员信息。下列示意数据使用占位符，仅说明格式，不能作为实测材料。

~~~json
{
  "schema": "switch-effort/v1",
  "catalog_sha256": "<catalog digest>",
  "before": "2026-12-29",
  "observations": [
    {
      "id": "effort-1",
      "task": "task-1",
      "author": "builder",
      "completed_on": "2026-12-21",
      "catalog_sha256": "<catalog digest>",
      "evidence_sha256": "<raw record SHA-256>",
      "terms": ["fuse", "down"],
      "basis": "incremental",
      "hours": {"development": 0, "compile": 0.25, "integration": 0.75, "rework": 0.25},
      "total_hours": 1.25
    }
  ],
  "reviews": {
    "effort-1": {
      "state": "adopted",
      "reviewer": "reviewer",
      "reviewed_on": "2026-12-22",
      "review_by": "2027-06-22",
      "sha256": "<observation digest>"
    }
  }
}
~~~

目录和单条观测摘要使用 [switch_trial.digest](../scripts/switch_trial.py)。在 `scripts` 目录的 Python 会话里导入 `from switch_trial import digest`，分别对解析后的目录字典和单条观测字典调用 `digest`。原始证据摘要以原文件的完整字节计算。程序核对条目一致性与复核别名分离，真实工时、人员独立性、适用环境和原始证据仍需维护者核实。

- 工时按人时计。开发、编译、集成和返工分别记账，纯机器等待不能重复计入人工成本。四项均为有限非负数，显式合计须为正且与分项一致。
- 单项成本使用一个候选 ID 和 `standalone`。交互成本使用两个候选 ID 和 `incremental`，只记额外发生的人时。每次匹配的成本单位要与接入图中的计价单位一致。不能把整个项目的总时长同时摊给候选和交互项。
- 每个条目 ID、原始证据摘要和任务内无序候选组合都必须唯一。不能创建新候选、覆盖互斥约束或修改模式。目录、来源、工时或复核摘要不一致会停止处理。
- 仅纳入 `adopted`，且完成日与复核日都早于 `before`，复核未过期。可用预览命令的 `--before YYYY-MM-DD` 再收紧截止日。正式执行时将同一截止日写入历史包。缺少复核、待审、弃用、过期和时间不符的行会列在 `excluded`。

## 为什么会改变接入方案

令原始估时为 $c$，合格独立任务数为 $n$，实测总人时的中位数为 $m$。校准后成本为 $(c + nm)/(1+n)$。原估时保留一份权重，中位数降低一次异常长编译的影响。报告中的各阶段均值用于解释成本构成，不用于重复计费。

测试中，融合方案初始估时 4.25 小时。添加两份独立模拟记录后，融合开发从 1 调为 1.5 小时，与下游投影的额外集成从 0.25 调为 0.75 小时。融合方案合计 5.25 小时，求解器改选 5 小时的分离实现。该翻转验证成本进入了求解过程，不能当作真实研发节省。
