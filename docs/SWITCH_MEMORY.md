# 下一次换模，哪些实测经验还能用

一次排序只读一份本地快照。下一次排序重新读取实验目录与复审台账，决定哪些配对测量可以作为建议、哪些反例要阻断。控制器不申请设备，不导入模型代码，不授予部署许可。

## 查看已有经验

复用联合服务记录前，先核对[配对噪声、校准复核和原始筛选的区别](SWITCH_TARGET_NOISE.md)。同工况的 `effective_noise` 记录抬高后的标准差，跨模型的 `source_groups` 分组记录噪声下限。原始测量有波动或需复核时，不能仅凭台账采纳标记将它当成成功迁移。

在仓库根目录使用装有 `switch` 可选依赖的 Python。所有命令只读。

~~~sh
python -B scripts/switch_memory.py
python -B scripts/switch_memory.py --target configs/switch_memory_target.json
python -B scripts/switch_memory.py --compare exp-20261221-qwen38-stable30 exp-20261221-qwen38-rebuild
python -B scripts/switch_memory.py --holdout
python -B scripts/switch_memory.py --cross-model-holdout
python -B -m unittest discover -s tests/switch_extras -p 'switch_memory_cases.py' -v
~~~

[示例目标](../configs/switch_memory_target.json)选择 Qwen3.8-27B 在 910B4、TP4、BF16 下的离线批处理，输入 4096、Batch 1、输出 16。旧记录中的 Stable30 表示一整组已冻结的优化，不能分摊成某个算子的收益。这个示例没有权重和模型结构清单，因此只能参考同名模型的历史测量。

首批 8 份实验记录中，2 份提供可比的离线吞吐表，2 份为已审拒绝，4 份待审或没有可直接迁移的指标。后续已复核单卡 K/V 同步次数和 TP4 八题分组。它们和行切分分别保留 2、5、6 条 `screening_only` 记录。同步方法仅局部通过，引擎筛查仍无定论，行切分仍被拒绝。新增的[四组 CPU 诊断](SWITCH_GDN_CONTROLS.md)也被拒绝。四份记录的训练样本均为空，只有[流程经验](../.agents/skills/ascend-inference-tuning-loop/references/switch-lessons.md)进入维护者检查。服务回执还需通过[来源与计时核对](SWITCH_SERVICE_SCOPE.md)。

## 如何衡量预测是否有用

核对[收益门槛与费用](SWITCH_TRANSFER_ELIGIBILITY.md)时，已审的单组流式回执和联合服务回执都用可复算的两臂吞吐判断是否严格超过成本。仅有历史增益摘要的旧记录沿用已核验的收益值，不从百分比反推吞吐。缺少输出匹配的记录只能保留失败信息。前向留出默认使用零成本，线上候选筛选还需按计划传入对应的收益门槛。

另见[目标回执怎样更新先验](SWITCH_TARGET_UPDATE.md)。同条件已审拒绝不能靠另一份正向回执重新进入训练。历史拟合失效时报告弃权，不将它解释为冷启动。

联合观测按[执行与内容双身份](SWITCH_MEMORY_IDENTITY.md)检查。对数值极端的输入，噪声平方可能下溢为零、溢出，或使浮点精度矩阵失去单位先验。例如噪声标准差为 `1e-200` 时，旧代码会把非数值下界当作可探测。现在[数值检查](../tests/switch_extras/switch_transfer_numeric_cases.py)要求拟合值有限、标准差为正、净下界严格为正。拟合失效时保留证据、后验留空并报告 `unstable transfer fit`。已有失败仍优先否决。

用 [Stable30 原始对照](../.agents/experiments/exp-20261221-qwen38-stable30.yaml)预测[重建结果](../.agents/experiments/exp-20261221-qwen38-rebuild.yaml)。只将源记录和待测条件交给预测器，随后比较实际增益。4 个负载等权，下面是收益率的平均绝对误差，数值越小越好。

| 方法 | 平均绝对误差 |
|---|---:|
| 假设没有收益 | 35.824 个百分点 |
| 沿用最近的同负载测量 | 1.747 个百分点 |
| 贝叶斯先验 | 1.436 个百分点 |

这两份报告来自同日同一模型。单个同条件样本下，先验主要体现向零收缩。此处比较只能说明这次回顾性对照的误差。它无法证明下一代模型会受益，也不能代表节省的卡时。

`--holdout` 按实验 ID 日期做向前验证。训练记录的实验日期与复核可用日期都必须早于测试日。排除测试实验全部负载、同一原始证据摘要以及同日和未来记录。`--cross-model-holdout` 另排除测试模型的全部历史。两个基线和先验在同一批可比样本上计分。当前两项严格验证均有 8 个待评负载，0 个具备更早的合格历史，返回 `abstained=8`、`mae=null`。保持空值，不用同日对照或模拟结果填补。已复核样本的筛选会影响覆盖率，报告误差时一起查看覆盖率和负例。

## 为什么能评分，为什么会弃权

在 `--holdout` 和 `--cross-model-holdout` 里先看 `target_models`、`eligible`、`abstentions` 与 `routes`。前两项分别为目标模型标识种数和可以比较三种预测的样本数。模型标识本身不能代替制品核验。后两项分别汇总无法评分的原因和实际决策。每个 `trial` 都只统计预测当天之前已发生、已复核且当时仍有效的记录。未来追加同名模型或同一测量的副本不能改变此前的解释。

| 单个目标的 `abstention` | 含义 | 接下来检查 |
|---|---|---|
| `no_earlier_samples` | 当时看不到更早可用的样本 | 核对采集日、复核生效日和有效期。保留同日隔离 |
| `only_held_model` | 可见样本全部来自要留出的模型所在的实验 | 查找更早、不同模型的独立成对测量 |
| `no_compatible_prior` | 有更早样本，经过适用条件核对后无可用先验 | 查 `exclusions` 的证据复用、作用范围、结构、尺度或协议等原因 |
| `negative_veto` | 没有可评分先验，同时存在否决证据 | 查看 `blocked_by` 和原始失败条件 |
| `unstable_fit` | 选中了可拟合来源，但计算未得到稳定分数 | 保留拟合输入，检查数值稳定性 |
| `null` | 三种预测均可评分 | 用 `route` 查看建议探测、等待复核或避开 |

每行的 `earlier_samples` 等于 `train_ids` 长度与 `exclusions` 各项之和。排除原因按实际判断顺序只计一次，整个同模型实验的多条负载也按样本计。一个实验至多取一条最接近的独立观测进入拟合，其他可用项记作 `correlated_alternative`。只有否决作用的记录记作 `veto_only`，不会进入训练来源。`blocked_by` 单列影响决策的记录，不在总数上再加一次。

例如正确性失败只能用于否决。一条已经审核、数值可比但实测收益为负的同条件观测既提供拟合数据，也能否决继续试验，同一条可以同时出现在 `train_ids` 和 `blocked_by`。若仍有有限预测值，保留其预测误差，包括最终决定避开的目标，防止挑选成功案例。拟合可评分和建议执行是两种不同的判断。所有结果均不授予设备或部署权限。

在本轮快照中，9 条记录有 2 条能提供成对样本。8 个目标负载均来自同一模型和同一天，早于目标日期的有效样本为 0。两种回放均报告 `no_earlier_samples=8`，三种策略共同误差为空。不能用同日对照补齐跨代证据。

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_memory*_cases.py'
~~~

[覆盖率回归](../tests/switch_extras/switch_memory_coverage_cases.py)检查正确性失败、真实负收益、晚到审核、同模型隔离、异构模型、数值失败及重复观测。所用输入均为临时构造。

## 将新测量带入下一轮

1. 在获准环境独立取得成对请求收据，保留原始文件和可信来源提供的文件 SHA-256。以下命令使用本地材料，不发送请求。先预览，再按授权单独登记。实验 ID 中的日期应为真实实验日。

~~~sh
python -B scripts/switch_p0.py intake CASE.json PAIR.json --sha256 RECEIPT_SHA256
python -B scripts/switch_p0.py intake CASE.json PAIR.json --sha256 RECEIPT_SHA256 --register exp-YYYYMMDD-unique-name
python -B scripts/lesson_review.py --json
~~~

2. 入口核对原始文件摘要，复算配对收益和质量。通过筛查的记录先写为 `inconclusive`，失败保留 `rejected`。记录位于 `.agents/experiments`，没有注册的记录不会作为先验。维护者须独立复核采集、实现激活、环境、可比性、输出质量和阈值。仅在证据充分时按实验流程更新结论，保留原判和提交历史。原始请求、权限信息及环境日志留在 Git 外。
3. 按[复审台账流程](SKILL_EVOLUTION.md)登记实验摘要和复核状态。填写 `reviewed_on` 为本次实际复核日期（YYYY-MM-DD），`review_by` 为下次复核期限。旧条目无 `reviewed_on` 时按当前读取日才可用，不能倒填进历史或给指定日期的预测加分。实时推荐排除过期记录。[历史回放](SWITCH_TRANSFER_GUARD.md)按目标实验日判断来源当时是否有效。来源变更、摘要不符、未审和撤回仍会排除。
4. 下次 `python -B scripts/switch_p0.py rank CASE.json` 自动调用 `recommend_many`。只有 `adopted` 且 `accepted`、质量匹配、具备可解码的真实配对收益才能形成正向先验。已审拒绝且有完整目标描述时只阻断相同条件。CPU 教学数据禁止登记。手工复审仍需确认原始证据真实性，文本摘要只能检查内容一致性。

## 匹配规则与决策含义

- 必填目标字段见示例。模型架构家族、硬件型号、TP、精度、框架、工作负载和策略要求完全相同。服务策略将协议、数据集、对照配置、验收门限和运行时摘要一起绑定到 workload。组合变更以组合标识独立计算。旋钮值、批量、输入和输出长度必须为正整数，任一比值超过两倍即放弃。
- 跨模型必须在两侧提供 `structure`。可直接使用 `switch_arch.inspect_config(path)["features"]`，家族标识可使用同一解析器的 `model_type`。若两侧均缺失结构，仅允许同模型查询。单侧缺失、同名结构改变、Dense 与 MoE 跨越、混合布局类别不同、头维度或线性注意力参数不兼容、线性层占比相差超过 0.25 都会弃用。该清单不能证明权重、算子语义或二进制兼容。
- 每个存档只取距离最近的一项负载，跨实验重复摘要会中止。特征包含截距、跨模型指示量乘 0.15、各负载轴的以 2 为底的对数比，以及层数、宽度、注意力头数、KV 头数、专家数、MTP 深度的对数比和线性层占比差。连续规模轴最多允许两倍差异。相似度以去除截距后的平方距离衡量。
- 回归使用 [switch_planner.transfer](../scripts/switch_planner.py) 的单位先验精度和默认观测标准差 0.10。目标向量只有截距为 1。`--probe ID` 可重复提供独立复核过的同目标观测，先验截止时间自动收紧到最早探测日。没有合格历史但有真实探测时，`prior=null` 表示无历史拟合值，按零均值、单位方差更新后验。若两者均缺失则不估计。输出不一致的测量不能用来校准。数值一致但被拒绝的探测仅在增益不正时参与更新，仍然阻断复用。
- `--before YYYY-MM-DD` 同时约束训练、探测和负例。探测不得越过指定截止日。使用较早的探测做校准时，截止日前后续已审拒绝仍会阻断复用。对配对服务收据同时检查原始字节摘要与规范化内容摘要，去重和留出均覆盖两种身份，改变 JSON 排版不能增加观察次数。
- 单候选用 `--cost` 和 `--noise` 指定迁移成本与观测标准差。批量入口 `recommend_many(targets, costs=[0.02, 0.05], noise=0.1)` 中，两笔成本对应按顺序输入的两个候选。长度须相同，成本非负，噪声为正。成本与增益都使用比率，0.05 表示 5 个百分点。净下界 `net_lower` 等于后验均值减去 1.96 倍潜在均值标准差，再减去成本，排序时不重复扣费。这些超参数未经生产校准。
- 净下界为正才返回 `probe`，供调优器优先安排小范围验证。完全匹配的负例、质量失败或实测净收益不正时返回 `avoid`。无可比经验或不确定时返回 `review`。单个高分不会授权运行。输出中的 `evidence` 保留实验 ID、文件摘要、测量摘要、原始特征和训练角色，可重建建议。
