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

联合留出从同一份审核台账分别回答两个问题。

1. 哪些实验可以作为这次报告的目标？有 `--before D` 时，`review_as_of` 取今天与 D 前一天的较早者。默认取今天。目标必须在这一天已经可见且审核仍然有效。
2. 预测目标日 t 的结果时，哪些来源当时有效？实验日和审核日均须早于 t，审核期限须覆盖 t 当天。已过期的实验可以保留在其有效期内的训练记录中。[首次使用时核算独立租约](SWITCH_TRANSFER_BUDGET_GUARD.md)。来源缺少已审费用或整体超出预算时，比较停在该目标之前。

同组实验取所有成员最晚的实验日、最晚的审核日和最早的到期日。缺少明确审核日的记录不能训练过去的预测。当前的撤回、内容变更、待审核和无效关联始终生效。系统只掌握现有台账，不能还原已经被覆盖的旧审核版本。比较两次回放需固定台账、实验原件和报告截止日。

实时推荐采用当前有效的来源。指定计划日时，资料还必须在计划日有效。历史回放只用于审计，不能据此重新启用过期推荐，也不能抵扣[指定数据的两组正式对照](../benchmarks/query_rewrite/README.md)。

### 跨过审核到期日后重跑

在 `4b6710dcf` 上，临时台账 11 月 1 日记录正收益，2 日记录目标失败，3 日审核，5 日到期。以 5 日另一笔目标实验做预测，固定 `--before 2026-11-06`。5 日执行回放时有 3 条目标，已知失败阻止了借入。6 日重跑只剩 2 条目标，错误地给出约 0.5811 的校准预测。修复后，5 日、6 日、16 日执行均保留 3 条目标、原否决号和空预测。这个数值来自合成台账，不能用作模型收益。

若两个完整运行时摘要不同，需独立审阅双方的兼容性资料。历史回放按目标实验日 D 检查 `reviewed_on < D <= review_by`。实时规划指定 D 时，两份审核还须在今天有效，并且审核日不晚于今天。过去日期只能缩小可见范围，不能恢复已经过期的许可。未来计划日也必须处于有效期。直接调用 `priors` 未指定日期时使用今天的已审状态。详见[逐来源审计](SWITCH_TRANSFER_ELIGIBILITY.md)。

### 检查同一份报告会不会随运行日期改变

在仓库根目录执行以下 Python 代码。临时审核台账只有 10 条构造记录，分别模拟 7 个执行日和 7 个报告截止日。跳过报告窗口尚未结束的组合。每次核对整份输出，并检查两个来源是否过期、迟审记录是否提前进入、已知失败是否阻止借用。39 次回放共经过 203 条目标记录，其中 57 次命中了失败否决。这些计数含重复回放，不能用作独立模型样本。

~~~python
import sys
sys.path[:0] = ['scripts', 'tests/switch_extras']
from switch_holdout_cases import JointHoldout, memory, patch
from collections import Counter
import json
f=JointHoldout()
try:
    f.setUp()
    src=f.add(1,'Source')
    neg=f.add(2,'Failed',bad=True,review=4)
    other=f.add(3,'Late',review=9)
    target=[f.add(d,'T'+str(d)) for d in (4,5,7,8,9,10,12)]
    meta=json.loads(f.f.ledger.read_text())
    for k,d in ((src,10),(neg,7),(other,11)):
        meta[k]['review_by']=f'2026-11-{d:02d}'
    f.f.ledger.write_text(json.dumps(meta))
    reports={}; count=Counter()
    for today in (7,8,10,11,12,16,24):
        with patch.object(memory.date,'today',return_value=memory.date(2026,11,today)):
            for cut in (5,6,8,9,11,12,13):
                if cut-1>today: continue
                r=f.report(before=f'2026-11-{cut:02d}')
                assert reports.setdefault(cut,r)==r
                count['reports']+=1
                for t in r['trials']:
                    count['trials']+=1
                    day=int(t['date'][-2:])
                    assert (neg in t['blocked_by'])==(4<day<=7)
                    assert (src in t['candidate_ids'])==(1<day<=10)
                    assert (other in t['candidate_ids'])==(9<day<=11)
                    if t['blocked_by']:
                        assert not t['train_ids'] and t['fit_status']=='not_run'
                    else:
                        assert t['train_ids']==t['candidate_ids']
                    if neg in t['blocked_by']:
                        assert not any(t['attempts'].values())
                        count['negative_veto']+=1
    print(count,len(reports),'dates; fixed windows stable, checks passed')
finally:
    f.doCleanups()
~~~

## 本地复核

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_transfer_identity_cases.py' -v
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_transfer_dates_cases.py' -v
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_memory_cases.py' -v
python -B -X utf8 scripts/switch_joint_holdout.py
python -B -X utf8 scripts/switch_memory.py --cross-model-holdout
~~~

[专项测试](../tests/switch_extras/switch_transfer_identity_cases.py)复现成功重测、质量失败、其他来源否决、同日审阅和两侧运行时资料到期。基于 `f714b05b5` 的仓内台账，联合服务回放为 `no_joint_history`，普通跨模型回放中 8 条记录全部弃权。两种口径独立，不能据此比较服务收益、负迁移率或节省卡时。临时记录不会进入正式台账。
