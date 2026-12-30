# 配对吞吐、单轮退化与历史回放

[联合筛选](../scripts/switch_joint_evidence.py)和[固定批量验收](../scripts/switch_rewrite_metrics.py)现在同时检查典型轮次和全部计时工作。一次极慢的运行可能消耗整个试验的大部分时间，中位数对它不敏感。正式轮一律保留，预热不计入吞吐。异常或中止的运行继续按原规则记录和结算。

## 如何判断

[公共算法](../scripts/switch_pair_risk.py)对每个工况分别计算下列量。A 为对照，B 为候选。第 i 轮的工作量为 W，测量窗口为 t，速率 r = W / t。

| 量 | 算法 | 用途 |
| --- | --- | --- |
| 典型吞吐比 | median(rB) / median(rA) | 保留已有的单臂中位数比较 |
| 配对吞吐比 | 每一轮 rB / rA | 保留顺序，标记最慢对、所有损失轮次 |
| 合并吞吐比 | (ΣWB / ΣtB) / (ΣWA / ΣtA) | 所有正式工作都计入，按既定吞吐目标单独验收 |
| 逐对剔除复算 | 每次排除一整对再重算合并比值 | 诊断某一对是否能改变过线判断，决策仍使用全部轮次 |

`pooled` 中的 `worst_pair`、`losses` 均从 0 开始。损失按小于 1 标记，`sensitive_to_one_pair` 按配置目标计算。该敏感性检查不提供置信区间。只要合并吞吐或原有的中位数条件任一不满足，就不能通过本次性能筛选。单轮损失要展示，单轮快慢本身不改变审查结论。TTFT、TPOT、端到端时延及其分位数保留原口径。不得对多轮 P95 求平均后称为总体 P95。

- **联合寻优**。正确性与逐请求输出长度先行。各轮完成量一致时，合并速率等于各轮速率的调和平均。固定工况逐一检查，不允许其他工况的正收益抵消一次失败。到达流按各类分别检查，整体使用两臂各自的共同墙钟，不累加重叠时段。[缓存混合命中](SWITCH_HYPIC_MIX.md)仍需计入未重叠的收尾时间。
- **选点与成本**。保留原有 `gain` 供中位数收益的贝叶斯更新，`pooled.gain` 报告全部工作收益。GP 的吞吐余量取中位数、合并值、相对与适用绝对目标中的最小值，继续使用原有三任务和两步前瞻。退化消耗本次额度，允许按剩余预算再选点。推荐还要求两种收益都严格超过成本，强迁移先验不能越过实测成本条件。合并退化不会被写成答案错误。
- **复用经验**。[服务提案](../scripts/switch_memory.py)从已核验的逐轮速率或到达窗口重算，校验合并报告和摘要。历史中位数审批如与复算冲突，保留原始审批记录，在本目标计入复算风险，跨模型时隔离问题权重及其别名，继续允许独立来源参与。经原规则否决的记录保留否决。长期回放只接受独立审阅材料。
- **指定数据集**。[业务集协议](../benchmarks/query_rewrite/README.md)在两组每档主测中用实际请求数与输出 token 数分别除以计时组耗时之和。异分词器仅比较合并请求吞吐。主测报告的 `pooled_regression.<指标>` 表示中位数未发现的合并退化。若已有 `regression.<指标>` 则不重复计数。首阶段过不了不能进入换代阶段。37 行补充和补位均不给吞吐加分。[独立历史审查](../scripts/switch_rewrite_history.py)记录带符号余量。仅在输出有效、运行稳定且独立复核明确要求暂缓时，按完全相同的计划过滤候选。旧格式不补造合并值。

## 两个原本会通过的反例

1. [两工况的联合筛选](../tests/switch_extras/switch_pair_risk_cases.py)中，第二工况三次对照均耗时 6 ms，候选为 3、3、600 ms。两臂中位吞吐比为 2，合并比值为 18/606，退化 97.03%。即使两工况加权合并收益仍有 +21.19%，该候选也不能进入推荐。仅预热慢的正例仍通过。
2. [原始 357 行排批与合成计时](../tests/switch_extras/switch_rewrite_pooled_cases.py)中，Batch 16 两臂各指标的最大值与最小值之比均小于 1.10。典型吞吐变化 +0.93%，三轮主测合计从 1.272 s 增至 1.3348 s，吞吐变化 −4.70%，最差轮为 −15.04%。删去最慢一对才可以过线。两组对照分别检出此问题，八项业务结果均保持未测。

以上输入用于验证程序行为，时钟与回答均为合成数据。

## 原生前缀缓存开启时的历史对照

[审计入口](../scripts/switch_apc_history.py)从本地 Git 对象读取固定版本的[实验身份](https://github.com/c1917797-bit/model-tuning-lab/blob/d2b6037277b54e53b6879a1257bd02e5f00fe376/.agents/experiments/exp-20261209-hypic-independent-tp4.yaml)、[阶段索引](https://github.com/c1917797-bit/model-tuning-lab/blob/d2b6037277b54e53b6879a1257bd02e5f00fe376/projects/hypic-paper-ascend-20261209/EVIDENCE_INDEX.json)、[三轮结果](https://github.com/c1917797-bit/model-tuning-lab/blob/d2b6037277b54e53b6879a1257bd02e5f00fe376/projects/hypic-paper-ascend-20261209/TARGET_1024_STAGE.json)和[到达分组](https://github.com/c1917797-bit/model-tuning-lab/blob/d2b6037277b54e53b6879a1257bd02e5f00fe376/projects/hypic-paper-ascend-20261209/TARGET_1024_ARRIVAL_DIAGNOSTIC.json)。缺少对象会停止，不联网，不执行归档代码。

本阶段使用 Qwen3.6-27B BF16，4 张 Ascend 910B4，TP4，eager，调度预算 30000，显存利用率配置 0.9。每臂每轮 40 个请求，并发 16，输入 32768，输出 1024，两臂原生 APC 均为 3072 token。配置文件摘要与本地 Qwen3.6 配置一致，实际加载的权重和框架版本尚未独立核验。不要合并此前关闭 APC 或其他插件版本的结果。

| 配对轮次 | 输出吞吐 | 平均 TTFT | 平均 TPOT | 平均 E2E | E2E P95 | 计时段双臂卡秒 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | −6.05% | −6.17% | +8.39% | +7.07% | +0.73% | 7081.73 |
| 2 | +7.76% | −48.61% | −5.34% | −9.31% | −19.34% | 6495.58 |
| 3 | +11.28% | −48.54% | −7.33% | −11.10% | −14.34% | 6465.02 |

表中变化均为候选相对原生的变化，时延越低越好。三种吞吐口径分别为两臂中位数比 +8.92%、逐对变化均值 +4.33%、合并墙钟 +3.73%。只算热区间约 20042.33 卡秒，不含准备、预热与卸载。首轮必须保留。首轮按提交顺序划分的 16、16、8 条请求，平均 TTFT 变化分别为 −48.78%、+81.15%、+102.74%。这些窗口可能重叠。后续首先复查较晚提交的请求、队列及 Decode 时序，当前证据无法归因到编译或某个算子。

原件记录了 480 条计时路由，早期字节证明仅覆盖 40 个位置中的 16 个。尚缺后 24 个位置逐层核验、原始逐请求时序、独立完整质量结论。P95 只抄录已固定的汇总值。保留历史判断为收益不一致、质量待验。禁止计作新服务记录、训练标签、指定业务集成绩或部署依据。

## 离线复查

~~~sh
python -B -X utf8 scripts/switch_apc_history.py
python -B -X utf8 scripts/switch_loop.py joint rewrite inspect
python -B -X utf8 -m unittest discover -s tests/switch_extras -p "switch_*.py" -k switch_apc_history_cases -k switch_aggregate_rate_cases -k switch_pair_risk_cases -k switch_rewrite_pooled_cases -k switch_target_noise_cases -k switch_replay_noise_cases
~~~

[算术对照](../tests/switch_extras/switch_aggregate_rate_cases.py)独立遍历 3 至 10 轮、96 组合成工作量，逐一复算总量、各轮速率、逐对剔除结果与边界。固定批和并发到达分别测试成本恰好相等、略高和略低的情况。
