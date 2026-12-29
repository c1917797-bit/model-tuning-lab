# 跨模型迁移的时间与重测核对

[联合迁移](SWITCH_JOINT_TRANSFER.md)只在缺少精确观测时提供跨模型先验。复核同一模型、同一配置时，先查目标已经具备哪些已审证据。[时间留出](../scripts/switch_joint_holdout.py)和[候选排序](../scripts/switch_joint_rank.py)应对同一次试验给出一致的迁移资格。

## A → Target → Target 反例

以下为隔离的临时台账，三个实验各有独立的执行及内容标识。两个 Target 实验的模型、策略和目标签名完全相同。

| 日期 | 已审实验 | 预测时可见的先前记录 | 处理 |
|---|---|---|---|
| 11 月 1 日 | A | 无 | 无可借用来源 |
| 11 月 2 日 | Target 首测 | A | 允许评估跨模型预测，观察结果后计分 |
| 11 月 4 日 | Target 重测 | A、Target 首测 | 精确目标历史优先，跨模型策略弃权 |

旧版回放在第 4 日重复给出约 0.581114 的校准预测。对同一份输入调用实际排序入口 `prepare`，候选只使用第 2 日精确记录，`transfer=None`。修正后保留 3 条试验和相应结果。三种预测均可评分的共同样本数从 2 变成 1。这里的数值只用于核对回放逻辑。

若第 2 日是质量失败，原始失败仍记录为一次先前建议造成的负迁移。失败没有可评分的收益标签，因此不计入 MAE。第 4 日的最近邻即使仍指向成功的 A，也不能绕过已知失败。其他兼容来源的已审拒绝、输出不匹配和收益不超过成本同样具有否决权。

## 查看逐次记录

- `exact_ids` 列出目标与此前完整 `memory_target` 相等的实验。命中时返回 `exact_history`，即使精确先验自身不够确信，也不会改借跨模型先验。模型同名或配置看起来相似均不足以确定精确命中。
- `blocked_by` 保留所有适用的否决记录。只要有一条否决，`negative_veto` 就优先于 `exact_history`。历史中已存在的别名和运行时保护保持生效。
- `nearest_id` 与 `raw_nearest` 保留可审阅的原始邻居和收益数值。没有合格邻居或邻居输出未匹配时，原始数值为 `null`。精确命中或否决后，`predictions.nearest` 与 `predictions.calibrated` 均为空，对应 `attempts` 为假。原始邻居不会单独贡献比较覆盖率、MAE 或尝试次数。
- 当只有校准策略因不确定度过大而弃权时，合格的最近邻仍可独立作出预测。零迁移对照始终预测 0 且不主动尝试。覆盖率分母保留所有目标，`common` 仅计入三种策略均有预测且真实结果可评分的目标。

## 日期边界

日期采用 `YYYY-MM-DD`。`before=D` 是排除当日的资料截止日期。实验日和审阅可用日必须都早于 D。以第 4 日为目标的回放不能使用第 4 日新审的第 2 日记录，也不会因为外层报告选择了更晚日期而解锁它。

若两个完整运行时摘要不同，需要独立审阅两侧的兼容性资料。对一次指定日期 D 的预测，两份资料都需满足 `reviewed_on < D <= review_by`，且审阅不能发生在今天之后。有效期包括 `review_by` 当日。即使为未来日期规划，也要检查有效期是否覆盖该日，不能只检查到今天。直接调用 `priors` 未指定日期时使用今天的已审状态。留出报告按每个目标实验日分别检查运行时资料。

## 本地复核

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_transfer_identity_cases.py' -v
python -B -X utf8 scripts/switch_joint_holdout.py
python -B -X utf8 scripts/switch_memory.py --cross-model-holdout
~~~

[专项测试](../tests/switch_extras/switch_transfer_identity_cases.py)复现成功重测、质量失败、其他来源否决、同日审阅和两侧运行时资料到期。基于 `f714b05b5` 的仓内台账，联合服务回放为 `no_joint_history`，普通跨模型回放中 8 条记录全部弃权。两种口径独立，不能据此比较服务收益、负迁移率或节省卡时。临时记录不会进入正式台账。
