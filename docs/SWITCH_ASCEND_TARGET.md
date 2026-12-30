# 在三臂换模中审核新模型的外置 DP

[接续器](../scripts/switch_ascend_handoff.py)默认保持单前端。只有明确要把外置 DP 放进新模型的候选集时才启用下列参数。旧模型对照、候选定价和正式运行各自核实授权。候选预算只决定要准备多少个新配置，无法授予设备使用权。

~~~python
packet = handoff.prepare(
    source, target, draft=onboard_draft, paths=screen_paths,
    control_state=control_state, old_original=comparison_path,
    old_best_evidence_sha256=approved_comparison_file_sha256,
    target_replicas=True, max_candidates=2,
)
~~~

1. 重新检查两套分词器和容量清单，先核对单前端结果与旧工单一致。分别排序外置 DP 与单前端配置，从多副本开始交替取候选。保留容量、引擎别名和采集约束的拒绝原因。第一项仅是待校准候选。
2. 目标端使用已核验的 `qwen3_5`、vLLM Ascend 0.30.0、原生 DP1。新模型两臂均要求 PP1、MTP 关闭、无前缀缓存。只允许配置优化。未支持多副本的运行时算子补丁、缓存命中与逐 Rank 到达轨迹。需要这些能力时另建候选并复核适用条件。
3. 使用[私有接续记录](SWITCH_ASCEND_HANDOFF.md)逐个校准。新原生、新候选和旧优选各自获得单独许可并据实扣费。按合同重建启动参数。旧优选若为多副本，必须重新核验旧端胜出原件。目标候选不能继承这份许可。新原生及各候选的样本、输出上限和停词必须相同。
4. 保留独立审核的辅助布局和适配目录，依据实际短测价格重建每个候选的四档预算。新审批需覆盖带 `target_replicas` 的 case 摘要及当前脚本、镜像和观察包。交给 [host.run](../scripts/switch_ascend_host.py) 时显式传 `target_replicas=True`。仅当旧优选为外置 DP 时，同时传 `coordinated_dp=True, old_original=comparison_path`。旧审批不能沿用。

## 核验与回放

[同步步复采与反馈](SWITCH_PROFILE_SYNC.md)说明如何按阶段拆分通信、计算重叠与多副本拖尾，如何用独立结算后的证据更新后续试验。

| 阶段 | 核验内容 | 拒绝示例 |
|---|---|---|
| [筛选](../scripts/switch_ascend_replica_screen.py) | 核实当次联合搜索请求摘要、候选配置、分块开关、实际 Rank 与前端。固定组及混合到达各有退出记录 | 用上一轮的试验、旧端身份或未计价配置启动 |
| [复采](../scripts/switch_ascend_replica_profile.py) | 同一请求的筛选与复采分别结算。按顺序对每个副本核对原输入和每步 token 数，同一副本的 TP 只计一次，保留原始时间窗、Rank 数据和退出证明 | 总量相等但分配错位、任一副本无输入或无法一步容纳、时钟无法对齐 |
| [固定批次](../scripts/switch_large_evidence.py) | 新优化先对新原生，后对旧优选。目标多副本从第一段开始保存证明，仅旧端多副本从第三段开始。按已付段数接续 | 前两段缺少激活、重复或错位路由、同一段两方使用不同分配、清理未确认 |
| [精度](../scripts/switch_ascend_replica_quality.py) | 独立分配核验配置、模型、环境、各进程状态和释放。保留各题原始回答供独立评分 | 携带额外补丁、跨租约回放、用短测代替正式精度 |
| [跨代复用](../scripts/switch_ascend_incumbent.py) | 重读同模型前两段、激活、结算和胜出配置，重新检查当前布局和约束 | 仅有跨代吞吐优势、证据不全或新环境不兼容 |

## 离线复现

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_ascend_target_cases.py'
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_ascend_replica*cases.py'
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_ascend_fixed_replica_cases.py'
~~~

本地 CPU 测试运行进程、管道、分配校验和退出回放。输入权重清单、授权方、模型输出和设备事件由测试夹具提供。历史故障包括目标端短测无法定价、前两段导出丢失多副本激活、用全局容量掩盖单副本溢出。测试覆盖这些反例。真机仍需验证逐 Rank 安装与卸载、真实时窗、质量、服务并发、四档固定批次、显存和卡时。正式计时与 Profiling 分开。

回退时先停止本轮派发并确认全部自有子进程退出和计费结清。移除目标端开关，重建单前端候选、短测工单和报价，重新审核。旧端的选择保持独立。保留失败原件和已付成本，禁止修改旧工单或镜像。
