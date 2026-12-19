# 维护者 Skill 验收

历史标签为部分验证的 16 项已有[真实工作流回放和证据边界](SKILL_REPLAY.md)。运行 `python -B scripts/replay_skill_workflows.py --json` 可查看分项结果。

查看某项技能时，先查当前版本的判断用例，再决定是否还需要主机、服务或数据集证据。

```sh
python -B scripts/check_skill_acceptance.py --list
python -B scripts/check_skill_acceptance.py --route "输出论文穿刺报告" --path docs/report.md
python -B scripts/verify_main.py
```

[检查器](../scripts/check_skill_acceptance.py) 读取完整克隆中的 Git 对象、[当前注册表](../.agents/skills.registry.yaml) 和[用例](../.agents/evals/skill-acceptance.yaml)。依赖与[新电脑首次检查](../README.md#新电脑首次检查)相同。需要结构化结果可用 `--json`。离线运行不启动服务，不执行历史代码，所有相对路径从仓库根目录算起。

## 如何解读结果

| 字段或结果 | 含义 |
| --- | --- |
| 选用检查 | 在指定路径上，样例中的明确触发短语只命中预期 Skill。多意图保留多个候选，无匹配或不唯一时查询返回 2。只检查显式短语，未测试模型对自由表达的理解。 |
| 单项判断 | 用记录中的观测值计算一个具体事实。`False` 也可以是正确判断，例如 57 次响应只有 52 次获得四个 worker 的热证明。 |
| 反例 | 仅改变一个输入字段，原判断必须翻转。反例是模拟值，不能写回实验。 |
| `historical_status` | 归档记录的原始标签。13 项 `verified` 只覆盖原用例，16 项 `partial-evidence` 仍有缺口。另有一项 `operator-record`。 |
| `same_skill_text` | 当前正文与当时测试的 Git blob 是否相同，忽略检出的换行差异。相同也不能证明依赖、注册表、设备和结果仍一致。算子独立记录没有对应旧版，显示空值。 |

29 份案例来自 HYPIC 存档提交 `ac44722b6d4c18af564728981eaed7629948dcea` 的 `.agents/workstreams/hypic-npu03-cpu-binding-fix-20261007/skill-cases/`。检查器校验每份案例所指的 Skill 和注册表版本，再逐条校验 390 条 SHA-256 引用，涉及 250 个不同的仓内文件。判断使用已记录的观测字段，原始设备文件和探针不能仅靠这些摘要重建。

第 30 项使用 [310P3 算子实验](../.agents/experiments/exp-20261217-add-example-310p3.yaml)。只核对 9 份有效报告、9 份 trace、5 种输入规模和 45 次通过记录之间的数量关系。原实验限独立 FP32 加法，未达到整个优化目标，不能推断模型端收益。

## 选用边界

| 需要回答的问题 | 对应 Skill |
| --- | --- |
| 是否值得迁移、如何串起各阶段 | `paper-to-ascend`。论文拆解、架构适配、源码定位分别交给 `paper-ingestion`、`ascend-architecture-fit`、`ascend-source-map` |
| 复现实验或整理报告 | `paper-to-ascend-reproduction` 管复现，`paper-to-ascend-reporting` 管报告。报告请求优先于通用论文入口 |
| 找瓶颈、实施优化、验收收益 | `ascend-cannbot-profiler` 负责采集，`ascend-performance-optimization` 选方案，`ascend-benchmark-evidence` 验收。算子实现有独立的 `ascend-operator-optimization` |
| 判断可行性、验证运行时补丁、复核模型精度 | `ascend-canary-implementation` 做最小实验，`runtime-monkeypatch-delivery` 负责激活与回滚，`ascend-model-quality-evaluation` 独立判定质量 |

兼容基线按[复用条件](../.agents/skills/ascend-benchmark-evidence/SKILL.md#baseline-reuse)判断。精度模式和长度以[质量协议](../.agents/skills/ascend-model-quality-evaluation/SKILL.md#default-paper-to-ascend-quality-ruler)为准。冻结的历史结果保留原口径。性能改善不能改变质量拒绝结论。

## 逐项回放与剩余边界

以下记录按注册表顺序排列。每条判断的正反输入见用例文件，最新正文差异以 `--list` 为准。

| Skill | 此次离线判断 | 扩大结论还需要什么 |
| --- | --- | --- |
| [chicaihong01-host-maintenance](../.agents/skills/chicaihong01-host-maintenance/SKILL.md) | 外来进程进入后，计分前退出并仅释放自有资源 | 当前节点直连、真实进程、持续隔离和精确释放 |
| [ascend-benchmark-evidence](../.agents/skills/ascend-benchmark-evidence/SKILL.md) | 两次显存比例相同，满足复用的这一项要求 | 复用必须对齐其余身份字段、协议及原始证据 |
| [ascend-model-quality-evaluation](../.agents/skills/ascend-model-quality-evaluation/SKILL.md) | 请求边界与 worker 事件均可按请求关联 | 同协议配对数据、评分器和逐请求证明 |
| [ascend-cannbot-profiler](../.agents/skills/ascend-cannbot-profiler/SKILL.md) | 每个 rank 达到该次实验预注册的 47 列 | 按本次采集合同核实字段、稳态和因果归属 |
| [ascend-operator-optimization](../.agents/skills/ascend-operator-optimization/SKILL.md) | 有效报告逐一有 trace，全部输入规模均通过检查 | 更广输入、负例、目标分数及模型端回归 |
| [ascend-inference-tuning-loop](../.agents/skills/ascend-inference-tuning-loop/SKILL.md) | 环境中断且无计分样本，应排除该次性能结果 | 完整记录尝试、决策、回滚与恢复 |
| [ascend-npu-environment-orientation](../.agents/skills/ascend-npu-environment-orientation/SKILL.md) | 镜像、源码、权重索引及数据摘要已固定 | 变化后的路径需要物理执行证明 |
| [paper-ingestion](../.agents/skills/paper-ingestion/SKILL.md) | 论文出处与作者代码修订都能追溯 | 作者代码版本与方法逐条映射 |
| [ascend-architecture-fit](../.agents/skills/ascend-architecture-fit/SKILL.md) | 目标混合架构的线性层与全注意力层数量闭合 | 事前冻结适用条件，验证未覆盖的机制 |
| [ascend-source-map](../.agents/skills/ascend-source-map/SKILL.md) | 同时保留实际容器挂载与容器内代码摘要 | 实测瓶颈与实际调用点对应 |
| [ascend-canary-implementation](../.agents/skills/ascend-canary-implementation/SKILL.md) | 同样本下开关两组预测都符合参考答案 | 语义正确和启停差异均有独立证据 |
| [ascend-performance-optimization](../.agents/skills/ascend-performance-optimization/SKILL.md) | 探针的 TPOT 降幅可从原值复算 | 同条件多轮测试与回滚，探针降幅不直接外推 |
| [runtime-monkeypatch-delivery](../.agents/skills/runtime-monkeypatch-delivery/SKILL.md) | 每个计分响应都有四 worker 热证明 | 禁用、卸载、重启、回滚和本次版本的服务证据 |
| [paper-to-ascend-reproduction](../.agents/skills/paper-to-ascend-reproduction/SKILL.md) | 历史三轮两组的性能单元齐备 | 逐臂核对身份、输入、原始结果和隔离 |
| [paper-to-ascend-reporting](../.agents/skills/paper-to-ascend-reporting/SKILL.md) | 报告必须披露未获热证明的计分响应 | 公开缺口、原始引用和独立审阅 |
| [paper-to-ascend](../.agents/skills/paper-to-ascend/SKILL.md) | r12 同时达到隔离采样和全热要求 | 方法覆盖、质量、性能、回退分项定论 |
| [mst-agentsmd-authoring](../.agents/skills/mst-agentsmd-authoring/SKILL.md) | 入口声明维护角色并委派流程 | 在目标仓库验证入口和真实接手 |
| [mst-experience-ingestion](../.agents/skills/mst-experience-ingestion/SKILL.md) | 重复故障有不可变证据和可回放案例 | 核对提案进入主线后的复发情况 |
| [mst-git-checkpoint-policy](../.agents/skills/mst-git-checkpoint-policy/SKILL.md) | 该策略下检查点通过验证并成功推送 | 在目标仓库核验分支策略和远端提交 |
| [mst-loop-engineering-framework](../.agents/skills/mst-loop-engineering-framework/SKILL.md) | 三个目标周期都已记录且有明确的执行句柄 | 换会话验证能从当前任务记录续接 |
| [mst-maintainer-handoff](../.agents/skills/mst-maintainer-handoff/SKILL.md) | 分支交接包含规定章节且未改全局交接 | 新维护者从交接还原状态和下一步 |
| [mst-parallel-workstreams](../.agents/skills/mst-parallel-workstreams/SKILL.md) | 工作分支领先远端且尚未准备集成 | 并发变更下的冲突处理和保留策略 |
| [mst-practice-iteration-planning](../.agents/skills/mst-practice-iteration-planning/SKILL.md) | 计划修复后通过校验且后续步骤有验收条件 | 每个计划步骤绑定实际通过的提交 |
| [mst-repo-onboarding](../.agents/skills/mst-repo-onboarding/SKILL.md) | 注册项、目录与入口数量一致 | 新克隆实际接手活动任务 |
| [mst-repo-transformation](../.agents/skills/mst-repo-transformation/SKILL.md) | 原产品入口保留，运行时技能分离且样例通过 | 目标产品的构建和行为回归 |
| [mst-runtime-skill-boundary](../.agents/skills/mst-runtime-skill-boundary/SKILL.md) | 租户级运行时技能默认禁发并要求评审 | 实际产品的权限与发布隔离 |
| [mst-skill-governor](../.agents/skills/mst-skill-governor/SKILL.md) | 可复用问题有归属理由和回放验证 | 新需求是否能通过既有入口触发并解决 |
| [mst-skill-tree-design](../.agents/skills/mst-skill-tree-design/SKILL.md) | 初始核心与有依据的新增项组成唯一目录 | 新树在真实维护任务中的选择效果 |
| [mst-tool-adapter-boundary](../.agents/skills/mst-tool-adapter-boundary/SKILL.md) | 适配器只转引入口且未重复治理规则 | 实际客户端加载和不同工具的兼容性 |
| [mst-transformation-verification](../.agents/skills/mst-transformation-verification/SKILL.md) | 结构检查无遗漏、孤项和重复 ID | 各个工作流的真实端到端结果 |

## 修改 Skill 时

1. 优先修改已有归属。触发短语避免重复，路径必须覆盖实际工作文件。新增例外要说明适用范围。
2. 在用例文件中写入真实请求、目标路径、待判断事实、预期值和单字段反例。在检查器中使用可追溯的观测来源和判断函数。新增项目使用独立记录，保留历史提交和原标签。
3. 用 `--list` 核对单项结果，运行 `python -B scripts/verify_main.py`。邻近意图、越界路径、篡改与过期限制的测试位于[回归套件](../tests/test_skill_acceptance.py)。
4. 将真实运行的版本、适用范围、证据和未验证事项写入工作流交接。历史失败保留原判。只在有授权且需补充新证据时运行设备任务。
