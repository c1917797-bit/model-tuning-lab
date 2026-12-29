# MTP 草稿步数与验证收益

这条路径仅支持离线规划。服务采集尚未把每轮草稿、连续接受前缀、回退和成本原始记录绑定到请求，因此带 `case.speculation` 的服务策略会被拒绝。这里的历史值不构成设备准入、端到端提速或部署结论。

## 两个独立维度

- `model.structure.mtp_layers` 描述设备需要驻留的物理层。候选的 `mtp` 表示一次验证前的草稿步数，0 表示关闭。旧配置不声明扩展时沿用原有层数上限，额外工作区记为 0，不根据步数给予提速奖励。
- [候选空间](../scripts/switch_space.py)先检查运行时能力，再筛选设备、并行、调度、上下文和显存。显式上限 `max_draft_steps` 是 0 到 32 的整数。超过物理层数须确认 `layer_reuse=true`。零物理层不能靠复用开启 MTP。超过上限和流水线并行下的草稿配置仍会被过滤。
- 每卡额外工作区按 `max_num_seqs × mtp × workspace_bytes_per_slot` 字节预算。该数不包含已有的常驻权重、KV 和递归状态快照。历史接受率不能扣减最坏情况下的显存需求或卡秒预算。

## 数据契约

调用 [switch_speculation.validate](../scripts/switch_speculation.py) 冻结并校验整个案例，之后在同一份未改动的数据上调用 `max_steps(case)`、`workspace_bytes(case, cfg)`、`signals(case, cfg)` 或 `evidence_ids(case)`。变更后需重新校验。独立检查时可传入 `before` 和 `policy`，核对外部截止日期及离线策略中的运行时、逐工况参考摘要和输出模式。

| 字段 | 含义 |
|---|---|
| `schema`、`before` | `switch-speculation/v1`，截止日为 YYYY-MM-DD，不晚于今天和外部回放截止日。审查日须严格早于截止日 |
| `runtime_sha256`、`references`、`output_mode` | 运行时及按工况顺序排列的参考集摘要，配合 `exact` 或 `natural`。不接受未绑定的默认摘要 |
| `capability` | 一个带复核信息的能力包。其 `payload` 含 `target_sha256`、`runtime_sha256`、`physical_layers`、`max_draft_steps`、`layer_reuse`、`workspace_bytes_per_slot` 和独立的 `evidence_sha256`。用 `target_sha256(case)` 绑定模型、硬件和已有检查点标识 |
| `history` | 0 到 1024 个观测包。每份 `payload` 含 `context_sha256`、完整 `settings`、`workload_sha256`、`measured_on`、`quality_pass=true`、`evidence_sha256` 和 3 到 10 个 `runs`。采集日不得早于能力复核日或晚于本次观测复核日 |

每个包只含 `payload` 和 `review`。复核记录含不同的 `author` 和 `reviewer`、`state=adopted`、`reviewed_on`、`payload_sha256` 和 `review_sha256`。用 `switch_trial.digest` 对内容和去除自身摘要字段的复核记录分别取摘要。每次重复的 `sample_sha256`、各包的原始证据摘要、内容摘要和复核摘要均不得重复。摘要能检测内容变化，不能认证人员身份或证明数据真实。独立审查仍需核查原始材料和测量边界。

`context_sha256(case)` 覆盖运行时能力、模型与设备、参考和输出模式、全部工况、混合到达流及组批超时。工况本身再用 `digest(workload)` 绑定。只有完整配置逐项相同的候选可使用该份历史，包含 TP、DP、批量、缓存、图、草稿步数和可选算子摘要。原生比较对象固定为该配置仅关闭 MTP，切换搜索对照时仍按各自完整配置查找。不同设置不能借用同一凭据。

## 如何复算每次验证的有效 token

每次重复含独立 `sample_sha256` 和逐请求验证轮次的 `histogram`。每行记录本轮开始时距实际输出终点的 token 数 `remaining`、提出的草稿长度 `proposed`、从首位起连续接受的长度 `accepted`、同一组合的出现次数 `rounds`。连续前缀遇到首次拒绝即结束。自然终止时使用实际输出长度回看，不能把未生成的 token 计入收益。

1. 首 token 已在 Prefill 产出。每轮最多发出 `min(remaining, accepted + 1)` 个 token。检查前缀不超过草稿长度、剩余量或配置能力。扣除本轮发出的 token 后，应能在下一剩余量找到完整后续轮次。所有请求须结束，数量须与固定批量或混合流该类到达数一致。固定长度还须从 `output_tokens - 1` 起算。
2. 总发出量除以验证轮数得到有效 token 数。重复记录需提供同一计时口径的原生单步 `native_step_ns`、每轮草稿 `draft_round_ns` 和验证 `verify_round_ns`，均为正整数。两项开销须互不重复，包含同步、回退和补齐成本，并按同一组请求和并发归一。相对成本是两项之和除以原生单步耗时。
3. 每次重复的 Decode 净收益估计为有效 token 数除以相对成本与 1 中的较大者，再减 1。各工况取最弱重复，整体取最弱工况。这是保守排序规则，没有统计置信度含义。缺失工况贡献 0，已有退化仍保留。覆盖率按工况权重计算。有效 token 特征使用各工况最小有效数的加权平均，缺失时填 1。

以本地算例为例，输出 16 个 token、草稿步数 3、全部接受。扣除首 token 后四轮分别发出 4、4、4、3 个，平均 3.75。若只输出 2 个，剩余 1 个，最后一轮不能额外再算一个奖励 token。草稿和验证比原生单步更慢时，短输出就可能产生负收益。

运行 `python -B -X utf8 tests/switch_extras/switch_speculation_cases.py -v` 可检查上述算例、无效设置、证据复用、时间泄漏和缺项。测试内的 `enable` 与 `add` 仅生成临时数据结构，不能用作真实能力证明。
