# 每周只做一次决策

一份周报回答三个问题。本周有什么变化？哪一条值得投入？哪条已有证据可以少做一次实验？

|位置|只在这里维护|每周取走什么|
|---|---|---|
|[Obsidian](https://github.com/c1917797-bit/obsidian) 的推理雷达和昇腾推理优化候选池|一手链接、候选、适用前提、筛选理由|至多五条待核验线索，选一条写清失败条件|
|本仓的 Skill、实验和复核台账|实现、对照协议、证据摘要、判决、回退、复核状态|只带回实验编号、结论、范围和下一步|
|[Mozhi 工作区](https://github.com/MozhiJiawei/Mozhi-s-AgentWorkspace)|上游代码、协议与维护者的改动|最多三个值得检查的提交及适合本仓的做法|

同一件事只维护一次。洞察笔记链接实验编号，工程人员直接在实验记录里修订证据。外部文本进入待核验清单，不进入 GP 的训练标签。文档或工具改进走 CPU 测试，不用 NPU。

## 一次本地复查

[scripts/insight_bridge.py](../scripts/insight_bridge.py) 只读两个本地克隆的 origin/main 和本仓 HEAD，输出 Markdown 到终端。需要 Git、Python 3.10+ 和 PyYAML。外部仓可以只取 Git 对象，不初始化子模块，也不执行对方的代码。先核对远端提交，缓存滞后时在允许联网的环境用 git fetch 更新远端跟踪引用，无须切换分支。离线运行要按报告中的快照解释结果。

~~~powershell
python -X utf8 -B scripts/insight_bridge.py --vault ../obsidian --workspace ../mozhi-inspect-20261229
~~~

可加 `--as-of YYYY-MM-DD` 改变统计截止日，使用当天及此前六天，不会切换提交版本。周报只关注月目录雷达卡、最近 12 个上游提交中可比较的三项变化和本仓同周的 switch 实验。短克隆边界、远端未同步的工作区以及其他论文库没有计入。文中外部链接指向固定版本。含本机路径的结果仅供私下复查。

评分沿用库内公式，核对 evidence、impact、novelty、relevance、urgency 五项。只把有 HTTPS 一手链接、标为 candidate / verify、证据至少 2 分且复算总分至少 3.2 的卡交给人工阅读。分差大于 0.05 的卡暂停，容许一位小数的舍入。程序不会替人确认来源可靠、实验充分或论文可迁移。未命中时可以不做新实验。

## 本周怎么用

1. **洞察库**已有面向 Qwen3.5 的 GDN 候选池。沿用核对架构和瓶颈的方法。它的设备编号、阈值及无损假设不能给另一版本授权。候选池第 8 项问到 vLLM 0.30.0，可以回链[四卡记录](../.agents/experiments/exp-20261229-switch-engine.yaml)，注明只验证了这两个检查点的文本短请求。
2. **外部更新**看 [Mozhi 12 月 29 日的改动](https://github.com/MozhiJiawei/Mozhi-s-AgentWorkspace/commit/954a268863c5190192ef520dd72f010ea7b86483) 和[提交检查](https://github.com/MozhiJiawei/Mozhi-s-AgentWorkspace/blob/954a268863c5190192ef520dd72f010ea7b86483/docs/operations/pre-commit-gates.md)。技能版本改变时一起核对文档、依赖与验证入口。对应本仓已有的注册表、计划摘要、历史回放及 verify_main。保留现有目录，不需要引入额外子仓或文档站。
3. **只选一个问题**。例如先用既有计时和请求轨迹判断分批是否值得继续。把批量、排队、输出长度和自然结束分别核对。没有代表性轨迹时，优先补充可复核的工作负载，不从短算术推断生产收益。
4. **留痕**。文献走 paper-ingestion 和 [Paper Graph](PAPER_GRAPH.md)，实现走[维护者工作流](SWITCH_LOOP.md)。只有获得独立原始回执的实验才能登记。每周复核 lesson_review 中 pending 的范围和证据。带回洞察库的建议采用下列格式，保留原笔记不动。

~~~markdown
- 来源与适用范围
- 拟验证的一个假设、对照和否决条件
- 维护者 Skill 和零卡检查
- 实验编号、结论和不可外推的边界
- 复核日期及继续或暂停的理由
~~~
