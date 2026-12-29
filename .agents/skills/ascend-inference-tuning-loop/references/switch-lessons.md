# 换模型时先查哪些经验

**先判断新模型还缺什么。** 先核实两端 checkpoint、代码、分词器、缓存与并行接口、目标硬件和业务负载。记录新模型原生结果和旧模型最优结果各自的身份。只有配置时，最多给出差异和复核清单。未经另行授权，只做离线检查。

## 按问题选下一步

| 遇到的情况 | 已核实的成功或失败 | 下次的动作和停止条件 |
|---|---|---|
| 换了模型版本 | [3.6 到 3.8 的配置回放](../../../../docs/SWITCH_JOINT.md)保留 KV 和未变组件，模型和图接口仍待复核。合成通信例走配置，计算例才生成 CPU 插件。 | 在已审目录中按组件签名求最小总工时覆盖。同价先减少干预。已达标就保留原生。否则先查配置、上游和框架适配。仅对明确缺口或有关键路径收益的已支持模式生成算子。未知组件留给接入复核。 |
| 想沿用旧模型的最快配置 | [对称候选反例](../../../../docs/SWITCH_ACQUISITION.md)曾让相同后验的高成本试验胜出。[重复记录和别名](../../../../docs/SWITCH_MEMORY_IDENTITY.md)会夸大把握或丢掉失败。 | 先按显存、拓扑、兼容性和业务流量筛选。用 Profiling 和多任务预测对 TP、DP、PP、批量与长度等联合排序。共享抽样做两步前瞻，只执行获准的第一步。按执行与内容去重，迁移先验受目标实测修正。样本不匹配就弃权。换对照后重新拟合。 |
| 想通过切小矩阵减少耗时 | [6 种 BF16 行切分](../../../experiments/exp-20261229-switch-cch910.yaml)均不满足逐位一致。[保持矩阵形状、减少同步](../../../experiments/exp-20261229-switch-barriers.yaml)在单卡合成激活投影上通过 8 次和 4 次同步的局部筛查。 | 先核对数值与状态。失败方案不得按无损实现复用。新假设可固定 GEMM 形状只改同步，核对调用依赖、最终同步和端到端占比。局部通过只支持安排下一步验证。 |
| Prefill 变快，但后续解码波动 | [独立短输入复核](../../../../docs/SWITCH_GDN_HOLDOUT.md)中 5 个输入的吞吐提高 23.99%，平均解码间隔却增加 7.15%。[四组对照](../../../../docs/SWITCH_GDN_CONTROLS.md)在两种输出长度都发现部分进程退化。 | 先分开原生重复、完整计算分派、实际少算行。按输入输出长度、顺序、进程和提示核对吞吐、首字及解码。单项变快不能抵消时延门槛失败。64 输入回退不会少算行。保留原生。新假设需独立提示和复采。 |
| 短题分组或固定批看起来快 | [TP4 引擎八题](../../../experiments/exp-20261229-switch-engine.yaml)同模型输出一致，计时包含调用开销，两次退出均有清理告警。另一个[错峰反例](../../../../docs/SWITCH_SERVICE_SCOPE.md)会把下降误报成提升。 | 分开固定批和有排队的到达流。检查真实起止、并发与缓存。短题只筛查。服务实验另核逐进程激活、原始来源、终止与资源释放。离线标记、占位摘要和不相容时钟不得写成服务收益。 |
| 准备交付或复用经验 | [四组 CPU 记录](../../../experiments/exp-20261229-switch-gdn-controls.yaml)通过逐层状态、移除临时包和新进程恢复，性能判定仍为拒绝。 | 按[交付 Skill](../../runtime-monkeypatch-delivery/SKILL.md)提供默认关、单开关、可独立卸载的包。新优化版先与新原生版配对，另验质量和回退。通过后才与老模型最优版同预算比较。未通过则记下发生阶段、适用条件及下一条假设。 |

## 让经验在下一轮生效

在仓库根执行。用实际任务、实验 ID 和声明，保留退出码。以下后三条展示对指定结论的阻断，预期退出码为 2。查同一实验的 `diagnose` 仍允许复核。不同实验不能借用旧批准，也不应直接继承旧否决。

~~~sh
python -B -X utf8 scripts/skill_evolution.py --task "快速模型切换" --claim reuse
python -B -X utf8 scripts/skill_evolution.py --task "第3层KV同步次数 exp-20261229-switch-barriers" --claim model-speedup
python -B -X utf8 scripts/skill_evolution.py --task "TP4八题分组 exp-20261229-switch-engine" --claim deploy
python -B -X utf8 scripts/skill_evolution.py --task "GDN Prefill exp-20261229-switch-gdn-controls" --claim accept
~~~

[原有行切分阻断](../../../evolution.json)仍生效。复核 [Skill 台账](../../../lesson-review.json)的来源指纹和日期。采纳经验只改变下一步行动，不重写实验结论。用[回归用例](../../../../tests/switch_extras/switch_lessons_cases.py)核对命中、相邻版本、诊断和训练样本边界。新经验按[归档流程](../../mst-experience-ingestion/SKILL.md#model-switch-feedback)登记，补相邻反例和只读回放。
