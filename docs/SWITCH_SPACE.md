# 固定负载下的并行与调度候选

在仓库根目录运行以下本地检查。生成器只读输入，无需框架、设备或网络。

```sh
python -B -c "import json; from scripts.switch_space import enumerate_space; r=enumerate_space(json.load(open('configs/switch_joint.json'))); print(r['evaluated'],len(r['candidates']),r['rejected'])"
python -B -m unittest discover -s tests/switch_extras -p switch_space_cases.py -v
```

## 示例的证据边界

[输入模板](../configs/switch_joint.json) 取自 [Qwen3.8 复建记录](../.agents/experiments/exp-20261221-qwen38-rebuild.yaml)。
测试核对该文件的 LF 规范化摘要、审阅台账中的 adopted 状态、模型配置与权重索引摘要、BF16、SoC、TP4、8064 个调度 token 和四组负载。
输入长度 4096 或 8192，输出固定 16，原始批量 1 或 32。历史实验对比的是同一 TP4 环境下的实现。
历史增益不得作为 TP2 DP2、PP2 或任一新配置的标签。

结构字段按本地 HF 配置的 `switch_arch.inspect_config(...)` 结果填写。换模型时一起更新配置及权重索引摘要、结构、精度、参数量、最大上下文和框架版本。
仓库没有随模板附带权重或完整配置，重新使用时需在可信环境复核原件。
示例的 270 亿参数是名义值。四组等权、每卡可用 64 GiB、预留 6 GiB、运行时 4 GiB、组内可切分、PP 可用、开关和其他基线值都是规划假设。
根据目标机器的最小单卡容量、实际可用卡和运行时能力替换这些值。模板不证明新配置已启用，也不授权运行或部署。

## 接口与约束

`enumerate_space(case)` 返回候选和按相同下标排列的 `estimates`，对照单列为 `baseline_estimate`。
`estimate(case, cfg)` 可单查一个配置，不要求它在采样域内。配置不可行时返回 `feasible=false` 和首个失败原因。
无效的字段、输入或枚举时不可行的基线会抛出 `ValueError`。不可行的候选计入 `rejected`。

| 字段 | 保持的约束 |
|---|---|
| workloads | 原始输入、输出、批量与正权重冻结。任何小权重工况仍须完整覆盖。重复工况须先合并权重。 |
| tp、dp、pp | 总卡数不超 devices。均匀高速组大小 tp_group_size 必须整除 devices，TP 必须整除组大小、隐藏宽度、Q 和 KV 头数以及适用的线性注意力头数。PP 均分层数，硬件 allow_pp 为 false 时仅允许 PP1。 |
| batch、concurrency、max_num_seqs | batch 为单 DP 副本派发上限，concurrency 为全局在途上限。均衡分流时 batch × DP 和 concurrency 均须覆盖原始批量。每副本派发数、全局并发分别受 max_num_seqs 及其 DP 倍数限制。 |
| max_model_len、mtp | 每个输入加输出再加推测槽位必须放得下，且不超过模型位置上限。mtp 为非负槽位数，保守限制在模型 MTP 层数内，PP 大于 1 时禁用。 |
| prefill_chunk、max_num_batched_tokens | 假定支持分块预填充。每步 token 预算同时满足单个预填充分块与全部活跃序列的一步解码所需的两个下限。分块不会改变输入长度。 |
| graph、gdn、prefix_cache | 取 0 或 1。GDN 需要线性层。对应的 limits.allow_* 为 false 时禁止启用。 |
| kv_cache_gib | 单卡为 KV 和混合状态配置的总预算，须同时满足容量及 HBM 余量要求。 |

例如 TP4 DP1 的 32 个请求切到 TP2 DP2 后，可由两副本各派发 16 个。请求总数和每条序列的 token 数不变。
`limits.allow_tp/allow_dp/allow_pp=false` 将该维锁定到基线，省略时允许变化。
`limits.dp1_only/pp1_only` 强制为 1，优先于搜索域。接入 [hypic-prefix 边界](../deliveries/hypic-prefix/0.2.0.dev1/source/hypic_prefix/boundary.py) 时两个限制都应打开，且将 `allow_mtp` 与 `allow_prefix_cache` 设为 false，并独立检查缓存模式和层数等条件。
插件能力由调用方核对后显式声明。无自动插件探测，异构组网、KV 复制、量化和专家切分超出估算范围。

## 单卡内存估算和采样边界

- 权重按参数数目和 BF16、FP16 或 FP32 字节数估算。假设 2% 在每卡复制，98% 按 TP×PP 均分，再加 5% 余量。DP 副本不分摊单卡权重。
- KV 按 max_num_seqs 全部占满 max_model_len，序列长度向上对齐到 16 个 token。每个 token 计 K、V 两份，乘本卡 KV 头数、头维、完整注意力层数和精度字节。启用 MTP 时，按驻留层数预留，每层取全注意力与线性状态两者中较大值。
- 混合架构按每序列和推测槽位保留 FP32 循环状态和卷积历史。PP 等深切分按实际顺序取最重一段，层序未知时取合法组合上界。KV 和状态合计另留 10%，启用前缀缓存时留 20%，不预扣命中收益。详见[分项公式与边界](SWITCH_HYBRID_BUDGET.md)。
- 单卡峰值估计为权重、配置的整块缓存、runtime_gib、工作区与图模式开销之和。工作区假设为十二份调度 token 对应的隐藏状态，开图增加 2 GiB。扣除 reserve_gib 后的余量为 headroom_gib。峰值未覆盖所有通信库与分配器行为，需在真实环境测量并复核。

每轴最多 32 个不同值。先生成单维改变、拓扑替换与重新均分 batch 的方案，再用互质步长遍历混合进制编码的组合。最多评估 max_trials 个不同的非对照方案，上限 4096。
超过 max_candidates 时优先保留不同拓扑和单维对比，再按与已选集合及对照的最小汉明距离选最远点，最多返回 128 项。
`space_size` 不含对照，`truncated` 表示还有未评估的组合。`evaluated` 等于 `accepted_before_limit` 加各拒绝计数之和。
样例从 559871 项中评估 768 项，得到 28 个可行假设。有限采样可能漏掉优解，空列表表示当前采样没有找到可行方案。
