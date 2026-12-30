# 从受信本地会话采集固定批多 Rank 结果

[生命周期驱动](../scripts/switch_rank_runtime.py)负责启动本次会话、切换运行臂、绑定同步生成、汇总各 Rank 轨迹及释放。每次实验仍经[固定批预算入口](SWITCH_REWRITE_ENGINE.md)，采集一段后重新核账。代码不导入设备库，不解析插件路径或执行命令。创建工厂本身不会启动引擎。

~~~python
from switch_rank_runtime import make_factory
from switch_rewrite_engine import collect_next

factory = make_factory(open_session, journal=save_private_worker_records)
receipt = collect_next(factory=factory, audit=save_private_arm_records, **inputs)
~~~

`inputs` 沿用[三臂容量预检](SWITCH_REWRITE_PREFLIGHT.md)后的计划、成本报价、任务、独立摘要及已有账本。取得授权、核实独占权和时限后才调用采集入口。不要把本轮 CPU 结果、计划或历史回执包装成实际进程读数。

## 本地会话

调用方提供已审核的 `open_session(name, sample_sha256)`。它只按臂名和单次样本编号构造未启动的本地对象。运行器负责匹配真实版本，提供以下能力。

| 接口 | 作用 |
|---|---|
| `launch()` | 启动本次隔离会话，读取实际引擎配置和已加载的模型身份。 |
| `workers()` | 按全局 Rank 从零开始返回本任务独占的工作进程句柄。启动中断时也必须能列出已创建的部分。 |
| `state()` | 从运行中引擎读取[激活字段](SWITCH_REWRITE_ENGINE.md#运行器接口)，去掉由驱动汇总的 `ranks` 和 `activation_sha256`。包括实际 `arm`、`config`、`chunked_prefill`、样本编号、用途、队列及所有开关。生成期间仅允许 `quiescent` 变化。 |
| `engine`、`sampling_factory`、`encode`、`stop_ids` | [同步本地生成接口](SWITCH_REWRITE_ENGINE.md#同步本地-vllm-的生成回调)。停止集合来自实际引擎，并与运行臂已有的停止约定核对。 |
| `release()` | 兜底清理本会话，确认所有已创建进程和本次资源实际释放，回传 `sample_sha256`、`quiescent` 和 `released`。 |

驱动在读取流事件时复核运行状态。引擎的阻塞调用必须由运行器实施取消和租约截止控制。失败或流关闭时，生成器仅取消该批仍待处理的请求。运行器必须确保本任务排空后才能撤销正在使用的方法或卸载扩展。

## 工作进程

- `state()` 从该 Rank 读取 `rank`、`replica`、`stage`、`lane`、`sample_sha256`、`quiescent`、`arm_sha256`、`settings_sha256`、`activation_sha256`、`state_sha256`、`patch_sha256`。激活摘要关联该进程本次激活原件。状态摘要覆盖可恢复的代码和开关，不能把递增计数器加入其中。补丁关闭时其摘要为 `None`。进程自行核对实际加载状态，驱动检查其与前端是否一致。
- `read_execution(index)` 读取从零开始的本次实际分组。返回 `sample_sha256`、该 Rank 的 `activation_sha256`、`group_index` 和 `rank`。其中 `rank` 是[调度执行协议](SWITCH_REWRITE_EXECUTION.md)的一条完整记录，包含拓扑、该进程实收输入摘要、同一时钟的逐步起止及实测槽位。空闲副本同样交记录。驱动在读取前后复核进程身份。采集器按实际输入 ID、批宽、发射顺序、TP 时间交集和 PP 因果关系复算。缺失信息不能从配置推导。
- `release()` 独立清理该进程，回传 `rank`、`sample_sha256`、本次激活的 `activation_sha256`、`released`、`release_sha256`、`peak_bytes`。单个清理失败仍尝试其余进程和会话。调用方需保留每个报告引用的原件。可选的 `journal` 在全部尝试后收到切换前、激活、恢复、退出及异常类型等私有记录。它也覆盖部分启动失败。只有通过外层证明检查的臂才进入正式回执。

## 可选改动与验收边界

默认关闭 Monkeypatch。只有明确传入 `make_factory(open_session, patch_sha256=reviewed_pin, journal=...)` 时，`new_optimized` 的各进程才会调用 `enable_patch(reviewed_pin)`。受信进程只允许启用本地已独立审核且摘要一致的补丁。切换前应处于关闭状态，启用后必须读回相应摘要及变化的状态。驱动在启用前就登记 `disable_patch()`，中途异常也按逆序尝试回退，复核关闭及原状态恢复。仍须遵守[原有交付和对照协议](../.agents/skills/runtime-monkeypatch-delivery/SKILL.md)。

普通回调每次每槽只接受一枚新 token。仅在读回 `mtp > 0` 且本次运行臂通过预检时允许推测解码。首步仍只接受一枚，之后每次最多 `1 + mtp` 枚。按实际可见时间提交事件，不反推先前的发布时间。驱动记录每槽每步增量，并逐 Rank 与真实调度记录核对。例如一次返回两枚、实际调度却分两步各一枚，会拒绝整组。未通过回读和轨迹检查的结果不能作性能证据。

此入口限正式固定批计时，要求 `measurement_purpose=benchmark` 且 `profiling=false`。另采的 [msprof 诊断](SWITCH_REWRITE_MSPROF.md)仍按独立样本与账本执行。驱动没有内置特定设备版本的启动器或 Rank 探针，无法证明受信运行器自报属实。接入前须核验实际环境和原件来源。

## 独立的多 Rank Profiling

[单独采集器](../scripts/switch_cycle_profile.py)提供联合选点的三个回调。它与固定批计时分开创建会话。已有基线时，从基线读取实际 Rank 数，并使用当前已审核的运行时标识。构建回调不会启动会话。

~~~python
from switch_cycle_profile import bind
from switch_joint import trial

callbacks = bind(
    open_profile_session, run_id=run_id,
    identity_sha256=policy["runtime_sha256"],
    expected_ranks=baseline["plan"]["expected_ranks"],
    journal=save_private_profile_records,
)
result = trial(case, policy, profile, baseline_dir, out,
               run_id=run_id, **screen_inputs, **callbacks)
~~~

`screen_inputs` 须保留原有预算、授权、对照、采集及结算参数。回调只供一次试验使用。首次采集基线时，取 `activate = callbacks["profile_activation"]`，在 `activate(settings)` 上下文中调用 [switch_reprofile.collect](SWITCH_REPROFILE.md)，分别传 `step=callbacks["profile_step"]` 和 `capture=callbacks["profile_capture"]`。退出后复核实际释放证据。运行器负责执行阻塞截止时间及取消。

1. `open_profile_session(run_id, settings)` 返回未启动的本地对象。会话提供 `launch()`、`workers()`、`state()`、`step(run_id, phase, index)` 及 `release()`。会话状态含实收 `run_id`、`identity_sha256`、`settings`、`clock_sha256` 和 `released=false`。驱动核对实际配置、运行时、TP × DP × PP 和进程数。
2. 每个进程的 `state()` 返回稳定的 `run_id`、`identity_sha256`、`treatment_sha256`、`clock_sha256`、`rank`、`device`、`activation_sha256` 和当前 `profiling` 布尔值。该受限路径要求工作进程及原始任务窗口已使用同一可核验时钟域。不能仅靠给各本地时钟填上相同摘要来对齐时间。
3. 每步由会话统一发起。各进程的 `read_window(index)` 返回本地实测 `run_id`、`rank`、`device`、`step`、`phase`、`tokens`、`start_ns`、`end_ns`，并关联各自的 `activation_sha256` 及 `clock_sha256`。同一步所有 Rank 须有公共时间交集，下一步须在上一步全部结束后开始。预热关闭采样，Prefill 和 Decode 都要覆盖。
4. 预热后各进程执行 `start_capture(rank_folder)`，每个测量步后执行 `capture_step()`。退出时 `stop_capture()` 关闭并导出该 Rank 的独立原件，返回 `run_id`、`rank`、`activation_sha256`、`closed=true` 及实际选中的 `csv_sha256`。驱动核对按既有文件族顺序选中的 CSV，保留原件和合成标识。解析、覆盖核验、前后配对和瓶颈变化沿用原有 `switch_reprofile` 与 `switch_profile`。
5. 启动采样一半失败也会尝试关闭所有已打开的导出器。各进程和会话分别通过 `release()` 提供 `run_id`、`released=true` 和独立 `release_sha256`，进程还须关联各自的 `activation_sha256`。任一释放失败都不能判定本次试验通过。日志回调保留各 Rank 启动、导出和退出记录，实际资源账本及原件按原流程另行核对。

## 离线验证

`python -B -X utf8 tests/switch_extras/switch_rank_runtime_cases.py -v` 用两个内存工作进程接入现有预算分发器和单臂采集器，隔离账户及缩小的测试排批。覆盖默认关闭、只对候选启用、异常取消、部分安装、轨迹拒绝、清理失败和状态恢复。测试不加载模型、不分配设备、不生成正式成绩。

`python -B -X utf8 tests/switch_extras/switch_cycle_profile_cases.py -v` 用带 `synthetic=true` 标记的两份独立 CSV 检查采集、重读、前后配对、同步窗口与异常清理。另用四 Rank 内存会话接入 `switch_joint.trial`，以离线筛选记录验证选点配置与复采原件的绑定。用例保留合成标识，不能代替实际 msprof 导出。
