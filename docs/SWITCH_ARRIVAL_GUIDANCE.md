# 用已核实的瓶颈变化选择下一次离线对照

换模先走[双模型检查](SWITCH_CHECKPOINT.md)。能保留通过质量和业务目标的原生版本时，直接保留。以下流程仅用于还需优化且有独立诊断材料的离线到达负载。固定 Batch 的 [query_rewrite 验收](../benchmarks/query_rewrite/README.md)仍要单独完成。

## 排除缓存命中位置变化

逐轮按请求配对，跳过暖机，按对照和候选还原交替运行次序。离线反例中，两侧命中数分别为 `[256,256,256]` 和 `[128,384,256]`。总量相等，尾请求也相同，但同批其他请求的 Prefill 工作量改变。此前这会将排在第八的 Graph 配置提到首位。现在 `cache_alignment` 记录差异轮数、重新分配轮数和受影响的请求数。保留整组计时，暂停依据这次归因重排或生成算子。

主动对照缓存开关且命中改变时，记录 `prefix_cache_contrast`。其他不匹配记作 `cache_distribution_changed`。若同轮两臂逐请求一致，允许不同轮次各有自己的命中分布。此检查只影响到达流诊断。

## 复现

~~~sh
python -B -X utf8 tests/switch_extras/replay_arrival_guidance.py
python -B -X utf8 -m unittest discover -s tests/switch_extras -p "switch_arrival_guidance*cases.py"
python -B -X utf8 scripts/switch_loop.py joint arrival-path PRIVATE.json --exports LOCAL_CSV --model-source MODEL.py --guide-next
~~~

前两条使用本地合成时钟。第三条只在有[独立采集包](SWITCH_ARRIVAL_PATH.md)时运行。源码只作为文本读取。如果没有调用点材料，同时省略 `site` 和 `--model-source`。此时必须有每轮均复现的路径退化才可能引导选点。生成算子须另走[调用点与形状检查](SWITCH_ARRIVAL_SITES.md)，不能与选点同时执行。

不指定 `--guide-next` 时，`next_search` 仍解释原决策。其中 `selected_changes` 和 `ranked_matches` 相对原始对照，`changes_from_profiled` 和 `isolated_from_profiled` 相对上一轮被诊断的候选。比如原始对照关闭 Graph 和 GDN，上一轮只打开 Graph。本轮同时打开两者，只改变了 GDN。本轮只打开 GDN，会同时改变两项。两者都不能作为单独调整 Graph 的实验。

指定开关后查看 `guided.action`。只有 `screen` 有下一条请求。实际计时仍与原始对照配对，不能用前一轮耗时替代本轮对照。相邻配置的单变量差异帮助选择下一项检查，不能直接证明因果关系。

## 选择规则

1. [联合规划](../scripts/switch_joint_rank.py)按顺序重建已完成的请求并核验普通计时。再用相同请求核验独立插桩记录，包括预热、轮次、请求顺序、分块与副本、答案、时钟及调用源码。历史和将来都不能重复使用这些激活证明。用户填写的方向、分数或摘要不能替代原件。
2. 采用每轮都有证据的关键路径退化，或者门控耗时下降且另一类耗时在扣除不确定性后逐轮增加的证据。通信检查 TP、DP、PP，下发检查 Graph，调度检查分块和每轮 token 上限。只考虑比上轮候选恰好改变一项相关设置的配置。没有这类候选时保留原结果。
3. [选择器](../scripts/switch_arrival_guidance.py)保留预算、历史失败、精度、停止条件和已报价的继续决策。若最优候选能承担失败后的第二次尝试，不用耗尽预算的候选替代。冷启动不覆盖正的已审先验或更好的先验下界。只在已参与规划的集合中选，不扩大受限搜索。开启完整两步前瞻时，在截断展示前比较所有得分。
4. 有预测时，设原最佳目标为 `M`，单项变化中的最佳目标为 `S`。只在 `M > 0` 且 `S >= 0.99 × M` 时优先检查单项变化。这是本次离线探索设置，尚无服务数据校准。1% 只约束选点目标的相对损失，不能放宽精度、时延和吞吐要求。数值审计按 `arrival_design_score` 复查选择，有合格单项对照时其余候选的比较分乘 0.99。原始一步、两步概率与单位卡秒目标保留，校准、报价和继续条件仍用原值。
5. 结果只影响下一次选择。即使选择相同也将依据绑定到 `arrival_guidance_sha256`。只有普通计时进入预测与迁移校准。插桩不是一次免费的服务试验。此入口只接受离线历史，不能与已分配租约、混合回放或四档预算合并。

## 沿用已有采集器

多轮时，向 `switch_joint_rank.plan`、`switch_joint_evidence.collect` 或 `switch_joint.trial` 一致传入 `arrival_guidance`。每条材料对应从 0 开始的已完成步骤。按升序保留所有历史材料供回放。CLI 适合第一次引导，后续带有先前引导的前缀用 Python 接口。

~~~python
capture = dict(step=len(history), instrumented=profile_receipt,
               root=exports, site=site, model_source=source)
guidance = [*earlier_captures, capture]
screens = [*history, timed_receipt]
plan = rank.plan(case, space, profile, policy, screens, root=ledger,
                 arrival_guidance=guidance)
decision = plan["decision"]
if decision["action"] == "screen":
    next_receipt = evidence.collect(
        case, policy, decision["request"], references, activate, stream,
        profile=profile, history=screens, root=ledger, arrival_guidance=guidance,
    )
~~~

示例中的回调须由调用方提供并且只使用本地离线数据。没有实测负载时只使用仓内合成回放。重放中若遗漏之前使用的依据、修改导出文件或替换源码，已签发的请求不再匹配。
