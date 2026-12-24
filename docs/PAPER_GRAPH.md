# Paper-to-Ascend 过程图

在完整克隆的根目录使用 Python 3.10+ 和 PyYAML 6。工具根据维护者提供的观察给出建议，不启动设备、执行证据中的命令或批准部署。保留 [经验预检](SKILL_EVOLUTION.md) 与独立质量检查。参考 [Procedural Graphs](https://arxiv.org/abs/2609.09153) 的局部决策、离线修订和拒绝记忆。本实现采用确定性条件和审阅标签，没有调用论文的生成模型。

## 使用

先查 [图定义](../.agents/paper-graph.json)。在独立工作区准备未使用的输出文件名。下面是占位示例，实际使用时替换任务、范围与证据引用。范围应绑定源码、模型、设备和协议指纹。只存公开引用或摘要，不写敏感内容。

```sh
python -B scripts/paper_graph.py replay
python -B scripts/paper_graph.py start HYPIC example-scope trace-0.json
python -B scripts/paper_graph.py next trace-0.json
python -B scripts/paper_graph.py step trace-0.json eligible example-scope review-id trace-1.json
python -B scripts/paper_graph.py next trace-1.json
```

每步先阅读当前 skill 与 action，确认对应证据后从 transitions 里选择一项。没有依据时保留当前位置，不猜测 passed。每次写一个新快照，后续从最新文件继续。任务、范围、图版本或事件链不一致时停止，重新核对后建立独立轨迹。摘要链检测意外修改，不能证明输入真实性或防止人为重算。终点只结束本次决策。来源不明、失联或资源冲突都不能触发新任务。真实卡操作仍遵循主机授权流程。

| 模块 | 行为 |
| --- | --- |
| procedural_graph | 检查可达性、环、Skill 注册状态及关键入口 |
| state_locator | 回放事件链定位节点 |
| next_action | 展示本步动作、负责的 Skill 和相邻分支 |
| trajectory_recorder | 保存带范围、证据引用和前序摘要的快照 |
| graph_refiner | 对比审阅过的正确和错误决策，生成单条边的候选修正 |
| rejection_memory | 在指定目录保存拒绝原因，相同图与修订再次出现时直接返回 |

## 离线验证口径

[历史适配器](../scripts/pg/history.py) 使用[已有 HYPIC 回放](SKILL_REPLAY.md)和[设备收据](DEVICE_EVIDENCE.md)核对 10 个局部决策。10 月的 8 项覆盖吞吐改善、LongBench 拒绝、单项 GSM8K 通过、Canary 语义失败、继续轮询、卸载缺证、绑核归因和单副本 C3。12 月另核对 dev5 输出差异、普通 C16 质量下降。对同一已知条件使用人工标注的下一步作为验收答案。没有拼成同一运行，没有重新计时或上卡。

## 提出修订

```sh
python -B scripts/paper_graph.py refine good.json bad.json held-out.json review-memory candidate.json
```

good 和 bad 各含 trace（完整快照对象）、taken（实际选择的下一节点）、correct（布尔审阅结论）、review（评审引用）。同图、同范围、同节点、同条件，错误选择须与当前边一致。正确选择可以是审阅者纠正后的路径。标签是人工输入，不能从实验得分直接推出。held-out 是独立留出案例对象，例如 `{"case-x":["baseline","unknown","reconcile"]}`。使用和修订依据分开的数据，不能重名覆盖历史案例。

只允许将已有边导向复核、限定、风险、停止放大或原生恢复。结构合格、原通过项无退化、总通过数严格增加时才输出独立候选。拒绝记录按图和编辑内容索引，跨会话复用同一记忆目录。证据变化后需人工复核过期的拒绝记录。将有复用价值的记录随工作流归档。候选不会自动替换主图。审阅后在工作分支保存新增案例、更新图、执行完整回归，再按正常流程合入或撤销。

[专项测试](../tests/test_paper_graph.py) 刻意在副本中破坏质量分流，验证修订器能修复且不会写回主图。此负对照只证明机制可用。尚未证明真实任务耗时缩短或自动学习优于人工维护。

## 自动优化

需要模型自动提出并验证修改时使用[本地 LLM 优化器](PG_OPTIMIZER.md)。上方 refine 命令保留为手工审阅路径。
