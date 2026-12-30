# 从两个模型到下一轮优化

获准的 Linux 会话可用[Ascend 宿主入口](SWITCH_ASCEND_HOST.md)绑定引擎、Rank 观测、独立采集和结算。公开精度与业务标注分开。按[阶段计划](SWITCH_CAMPAIGN.md)记录证据边界。

维护入口为 [switch_loop.py cycle](../scripts/switch_cycle.py)。同一个 Python 入口接收旧模型、新模型和仓外工作目录。命令行仅开放本地规划和 CPU 诊断。可信运行器可直接调用引擎分支，跳过 CPU 生成。两条路径都不会部署。

## 先看接入差异

在仓库根执行。配置文件可检查结构差异，有完整权重目录时会复核清单、布局、分词器与停止条件。此步不加载推理模型。核对权重可能读取大量文件。

```sh
python -B -X utf8 scripts/switch_loop.py cycle OLD/config.json NEW/config.json --plan-only
python -B -X utf8 scripts/switch_loop.py cycle OLD NEW --plan-only --out PRIVATE
```

Qwen3.6 27B → Qwen3.8 27B 的两份配置在本轮返回 `need_checkpoints`。覆盖解选中 `reuse-kv`、`reuse-unchanged`、`verify-runtime`。只有配置时，权重、辅助层、可用实现、实际设备、旧模型最优设置和精度基线都仍待核实。其他架构遇到未支持的布局需停下复核。禁止用模型名或参数量推断兼容性。

## 复现小模型闭环

以下命令会启动真实 CPU 生成，开发时只在小型权重上执行。现有稠密 Qwen3.5 系列文本后端支持原生与逐层加载。给定标签时按[双模型协议](SWITCH_PAIR_AUTO.md)生成三臂输出并评分。缺少业务标签时只记功能诊断。默认不测全量业务流量。

```sh
python -B -X utf8 scripts/switch_loop.py cycle SMALL_OLD SMALL_NEW --out PRIVATE --labels LABELS.jsonl --rounds 2
```

- 每轮对原生和候选交替测量，最多三个设置。搜索对象为投影路径与 CPU 线程。出现答案差异、质量退化或负收益时保留原生，检查 `rounds` 中的原因、各阶段开销变化、迁移误差和本地收益下界。
- 相同私有目录保留原始记录和失败经验。续跑复核上下文、已完成的前向和原件。不要并发写同一目录。不同权重的可比结果按来源和设置去重，不能替代新模型生成。
- 若确实需要 CPU 固定批诊断，显式加 `--business-cpu --event-timeout-s SECONDS --max-groups N`。按已有批次日志续跑。开发自测不需要启动此项。不得将 CPU 结果纳入服务性能训练。

## 经授权的引擎路径

调用者在受信进程中将 `scripts` 加到模块搜索路径。使用[派发协议](SWITCH_LARGE_DISPATCH.md)准备案例、目录、独立审核的旧最优配置、候选报价及摘要。依赖由部署环境提供一次。Agent 从会话采集本轮原始数据，无需用户逐轮搬运结果。此示例变量是宿主传入的对象，仓库不根据字符串加载外部插件。

```python
import switch_cycle

engine = dict(
    inputs=dict(case=case, catalog=catalog, review=review, review_sha256=review_pin),
    runtime=host, references=screen_references, policy=policy,
    study="run-01", phase="decode", max_trials=1, max_sections=4,
    quality_request=dict(spec=quality_spec, paths=label_paths),
)
report = switch_cycle.run(old_dir, new_dir, private_dir, engine=engine)
```

[引擎协调器](../scripts/switch_cycle_engine.py)首先核准身份、容量、报价和筛选参考。集成证明分别放在 `inputs.integration` 和 `inputs.screen_integration`。宿主接口如下。

| 环节 | 宿主与执行约束 |
|---|---|
| 授权与审计 | `authorize(request)` 独立检查操作、费用、时限、模型与用户授权，通过后才返回请求摘要。直接回显摘要只供测试。初始采集、筛选复采、登记、每个性能段和质量采集分别核准。`audit(record)` 私有持久化并返回原件摘要。 |
| 诊断与筛选 | `open_profile` 按[多 Rank 采集](SWITCH_RANK_RUNTIME.md)提供隔离会话。`activate` 和 `stream` 按[联合实验](SWITCH_JOINT.md)执行配对请求。提供源码 `engine["model"]` 时还需 `events(folder)`。可提供 `operator` 字典，含受审的 catalog、config、binding。需要筛选账本时传 `allocation=(initial, pin)`，宿主用 `after_baseline` 重建[扣除基线费用后的余额](SWITCH_ASCEND_SETTLEMENT.md)，由 `settle_screen` 和 `settle_reprofile` 延长并结清。已释放的复采异常由 `failed_reprofile` 关联原账单。 |
| 性能 | `register(payload)` 交回独立登记的初始任务。`open_session` 提供引擎和真实工作进程。`settle` 按[四段采集](SWITCH_LARGE_CYCLE.md)返回累计账本，逐段验证实付和释放。前两段对比新原生和新优化，通过后两段对比旧最优和新优化。 |
| 精度 | `open_quality` 提供[同步引擎质量会话](SWITCH_CYCLE_QUALITY.md)，也可传显式 `quality_activate`。先冻结标签和评分合同，另行核准合同摘要，再对旧最优、新原生和新优化分别跑三套数据各三次。未齐全不能得出精度无损结论。无业务标签时单独执行[公开诊断](SWITCH_ASCEND_PUBLIC_QUALITY.md)，配对核验 MMLU、GSM8K、HumanEval、LongBench-v2。代码判题需独立隔离授权。保留业务精度待验。 |
| 反馈 | 重新读取原始性能、质量和结算记录，由[经验账本](../scripts/switch_large_feedback.py)独立判定。相同上下文的既往否决会拦截再次派发。即使通过也只生成审核候选。 |

将 `screen_sha256` 与已有的 `fixed_sha256` 保存在目录外。续跑传相同 study，并分别使用 `expected_sha256`、`fixed_sha256`。每次最多增加 `max_trials` 个筛选及 `max_sections` 个性能段。两者同时置零可以复核已有记录。筛选已结算、复采失败且完整释放时返回 `reprofile_review`，按[失败记录和独立审批](SWITCH_REPROFILE_RECOVERY.md)恢复，同一筛选只记录一次。启动后无法确认收尾时返回 `interrupted`，先对账。基线和成功配对的复采若已结清但缺末条日志，须按[宿主已付记录恢复流程](SWITCH_REPROFILE_RECOVERY.md)复核最新头及全部原件。修复当次分别返回 `baseline_recovered` 或 `reprofile_recovered`，同次调用不继续派发。结算中断使用同一幂等键。合成轨迹仅在显式诊断模式下可以走筛选，不能进正式派发。

## 算法如何决定下一步

1. [最小代价覆盖](../scripts/switch_auto_onboard.py)对架构节点、变更与可用实现求覆盖，沿用[精确求解器](../scripts/switch_planner.py)的成本及干预范围排序。能复用时不生成新算子。
2. [联合搜索](../scripts/switch_joint_rank.py)先过兼容性、容量、实验费用和末轮验证预留。多任务高斯过程以带符号的目标余量建模，按可负担的后续实验做两步前瞻。只剩一步时按单步价值选点。
3. [迁移校准](../scripts/switch_cycle_memory.py)核对主机、依赖、执行路径、分词器、架构和负载。用贝叶斯线性回归估计先验及不确定性，用目标首测误差衰减排序权重。通过条件仍依赖目标实测。服务路径保留[独立的迁移审核](../scripts/switch_joint_transfer.py)，不导入本地 CPU 计时。

## 十项能力与限制

| 能力 | 可检查的行为 |
|---|---|
| 1. 分阶段诊断 | 独立采集 Prefill 和 Decode。结合已有解析器识别计算、访存、通信、调度、CPU 下发、编译和容量信号。缺少相应采样时保留未知，不能从单份 kernel CSV 推断所有原因。 |
| 2. 源码定位 | 结合源码、依赖事件、形状、调用次数、重叠和 Rank 拖尾核对关键路径。缺映射时停止算子改写。 |
| 3. 优化路由 | 根据暴露时间和上限选择配置、通信、访存或算子方向。满足条件时复用已有图分析和算子生成，融合候选单独审核，不自动安装。 |
| 4. 联合配置 | 在已支持且报价的空间搜索 TP、DP、PP、批宽、并发、max_num_seqs、max_num_batched_tokens、max_model_len、KV Cache、Chunked Prefill、MTP 和 Graph。未验证的组合排除。 |
| 5. 负载 | 混合长短请求、并发、缓存命中与业务流量用于筛选。正式固定批使用[原始 357 行](../benchmarks/query_rewrite/query_rewrite.jsonl)与 1、5、8、16 档，保留主集 320 和尾部 37。空答案不能作精度标签。 |
| 6. 资源 | 复用容量估计、硬件约束、关键路径收益上界、实验预算及任务结清检查。预测峰值和实际峰值分开。 |
| 7. 预测与选点 | Profiling 特征进入候选决策。每次观测后重新算余量、预算和排序。 |
| 8. 复采 | 每轮独立复采，对比阶段主瓶颈和比例变化。重复导出、不同设备或负载不一致会被拒绝。 |
| 9. 经验 | 私有日志保留来源、目标、配置、结果、失败和证据摘要。已否决配置不得借助历史正收益通过。 |
| 10. 交付 | 使用下述默认关闭的实例或逐 Rank Monkeypatch。有回退缺口时不认定验收。 |

## Monkeypatch 与回退

[CPU 插件](../scripts/switch_cycle_patch.py)仅在候选本地性能过线、质量复核、真实调用及卸载后原生输出检查通过时产生 ZIP。取 `PRIVATE/<context_sha256>/delivery/<archive>`，用独立保存的 `archive_sha256` 核对整个包后才加入临时导入路径。核对清单摘要、权重与后端。独占 CPU 进程中使用以下作用域，退出后恢复原方法和线程数。清除临时导入路径，必要时无包重启。CPU ZIP 不能装到设备。

```python
from switch_cpu_projection import apply

with apply(model, manifest, expected=manifest_pin, enabled=True) as proof:
    answers = generate_with(model)
assert proof["calls"] > 0 and proof["rollback"]
```

新生成的补丁绑定为 `switch-cycle-patch/v2`，按运行时逐项固定配置和[三组逐层对照](SWITCH_PATCH_STATE.md)摘要。进入快筛前检查整张候选表，正式计时前重验胜出候选。旧 v1 只支持单一配置，同样需要独立原件。

纯配置变化无需代码补丁。正式引擎如需补丁，传 `engine["delivery"] = (binding, reviewed_pin)`。绑定字段由[校验函数](../scripts/switch_cycle_engine.py)定义，包含 `schema=switch-cycle-patch/v1`、`review_sha256`、`config_sha256`、`native_runtime_sha256`、`runtime_sha256` 和 `patch_sha256`。审核摘要、优化运行时与候选配置须一致。只有新优化臂可启用，实际包由已授权宿主按摘要提供。逐 Rank 检查激活、释放和原状态恢复。质量会话独立核实相同运行时。

## 本轮证据范围

两份[联合实验样例](SWITCH_JOINT.md)均从 768 种组合筛出 28 个可行配置。通信轨迹走配置分支。计算轨迹在示例模型命中 FP32 SiLU 门控，生成 CPU 算子，已检查编译、激活、故意破坏后的拒绝和回退。样例中的 ZIP 仅用于验证交付协议。服务历史跨模型留出检查有 8 组无法比较，可评分为 0，尚无迁移误差估计。

可运行 `python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_cycle*.py'`，并单独运行 `switch_rank_runtime_cases.py` 和 `switch_large_cycle_cases.py`。小权重测试实际执行 CPU 生成。为稳定覆盖打包路径，部分测试控制计时。四 Rank、调度、服务、质量使用合成夹具。宿主已接入版本检查、启动器、Rank 探针与本地计量，仍需现场调度独占与外部审批，并在对应版本上实测。没有本轮 27B 服务精度、吞吐、补丁验收或跨模型收益结论。
