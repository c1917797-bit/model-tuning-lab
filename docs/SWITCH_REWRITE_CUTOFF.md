# 固定批经验按审核日期留出

复盘某日的换模决策时，只使用该日之前已经完成实验和审核的记录。在[固定批经验流程](SWITCH_REWRITE_HISTORY.md)里，给创建报价册和离线规划两步传入同一个 `--before YYYY-MM-DD`。日期按自然日计算，不推断同一天内的先后顺序。

## 审核时保留两个日期

独立审核人给原来的四字段审核对象同时增加以下两个字段。日期由外部审核方依据原件确认，不能从文件修改时间、租约单调时钟或模型名称推测。

| 字段 | 含义 | 示例 |
|---|---|---|
| `observed_on` | 这次对比所需的原始实验全部完成之日 | `2024-02-28` |
| `reviewed_on` | 审核结论及所依据的材料均已可用之日 | `2024-02-29` |

日期必须是有效的 `YYYY-MM-DD`，且实验日不晚于审核日。只填一个日期、填空值、使用时间戳或倒填日期都会被拒绝。审核人应将两个日期一并纳入完整审核对象的 `switch_trial.digest`，经独立渠道交付 `REVIEW_SHA256`。脚本同时复核该摘要和原观察对象的摘要。摘要不能证明真实发生时间、审核人身份或质量结论。

## 建册后再选点

下例只演示本地文件回放。按[预算说明](SWITCH_REWRITE_BUDGET.md)准备预检计划、报价和私有审核材料，用实际路径和独立摘要替换占位符。

~~~sh
python -B -X utf8 scripts/switch_loop.py joint rewrite reserves --before 2024-03-01 --entry a-checked.json a-price.json --entry b-checked.json b-price.json --history observation.json review.json REVIEW_SHA256 --out reserves-march.json
~~~

若审核包含独立质量否决，按原流程附上 `--quality` 对应的私有原件。日期筛选不会改写原件，也不替代质量复核。将输出的 `rewrite_reserves_sha256` 写入本次回放的 `case.json`，保持计划和策略绑定一致。已绑定私有历史的后续核账继续使用同一份报价册。

~~~sh
python -B -X utf8 scripts/switch_loop.py joint plan case.json profile --before 2024-03-01 --rewrite-reserves reserves-march.json --out round-march
~~~

- 上例中的 2 月 29 日审核可见。即使实验在 2 月完成，3 月 1 日或之后审核也不可见。观察和复核同一天完成时，从次日开始可见。
- 旧审核若两个日期均缺失，只能用于不指定 `--before` 的日常离线规划。日常导入带有未来日期的记录会报错。指定截止日后，脚本先排除该日及以后和无日期的记录，再检查可见记录之间的重复执行、精确匹配和暂缓决定。
- 被排除的记录不进入私有报价册、计数、历史指纹或请求摘要。全部被排除时，报价册与相同输入下未传 `--history` 的结果一致。未来审核即使引用相同回执，也不会抢先占用早期凭据。摘要不符或日期格式错误仍会报错。
- 若直接将未裁剪的旧报价册送入较早日期的回放，规划会拒绝。应从私有原件按目标日期重新建册，更新 case 绑定，不能只删改已提交的摘要或决策。回放更晚日期也应重建，以纳入后来才可见的记录。

留出只约束离线经验的可见性，不改变固定 Batch 1、5、8、16 的正式回执要求。夹具使用合成时钟，不计入服务训练、实测性能或设备授权。以下专项只核对日期、凭据、报价册和选点承诺。

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_rewrite_cutoff_cases.py' -v
~~~
