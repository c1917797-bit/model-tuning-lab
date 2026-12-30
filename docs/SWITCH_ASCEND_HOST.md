# Ascend 换模运行器

[宿主](../scripts/switch_ascend_host.py)将[换模周期](SWITCH_CYCLE.md)接到[同步 V1 引擎](../scripts/switch_ascend_engine.py)、[Rank 探针](SWITCH_ASCEND_PROBE.md)、[独立采集](SWITCH_ASCEND_PROFILE.md)和[资源结算](SWITCH_ASCEND_SETTLEMENT.md)。命令行默认不申请设备。文档、下载、静态检查、历史使用记录和本地锁都不提供调度授权。

## 上卡前

首次使用两套 27B 权重时，先[生成双端接入工单](SWITCH_ASCEND_ONBOARD.md)。该入口核对固定版本的分片与分词器，重算 357 行所需的固定批次预算，生成供复核的候选和短样本。历史模板的设备与内存值仅供规划，不能证明当前硬件条件。

在无卡阶段可采集[两端 MTP 与视觉布局参考](SWITCH_ASCEND_AUX_REVIEW.md)。缺少可复核的旧端优选记录时，[自动筛选旧端配置并核对预算](SWITCH_ASCEND_CONTROL_BUNDLE.md)，再准备[旧模型独立配对](SWITCH_ASCEND_CONTROL.md)。单个同步引擎无法建立多前端 DP 组。运行前确认 DP 环境与配置一致，保留多前端候选供协调运行器验证。实际校准、执行和结算都须使用当次有效的调度许可。

在源代码根目录运行以下命令。`ROOTFS` 指向只读解包的官方镜像，`PRIVATE_NEW_DIR` 为仓外新目录。库存检查只读元数据和 Python 源文件，不导入被检查的框架。

```sh
python -B -X utf8 scripts/switch_loop.py cycle OLD/config.json NEW/config.json --plan-only
python -B -I -S scripts/switch_ascend_templates.py OLD NEW
python -B -I -S scripts/switch_ascend_inventory.py ROOTFS
python -B -X utf8 scripts/switch_ascend_delivery.py --out PRIVATE_NEW_DIR
python -B -X utf8 scripts/switch_ascend_delivery.py --verify PRIVATE_NEW_DIR/mst-ascend-observers-1.6.0.zip --sha256 APPROVED_DIGEST --scripts scripts
```

[已核对的版本清单](../configs/switch_ascend_images.json)固定了 0.23.0 的 9 份和 0.30.0 的 16 份源文件摘要。后者额外核对 V1 引擎核心、调度器实现、调度输出、前端输出处理器、缓存、图编译和 VllmConfig 源码。现场只读检查覆盖 EngineArgs 字段、调度、引擎、工作进程和采集方法签名。每次启动重新读取清单以及实际引擎与工作进程来源。源码或版本改变需重新审查。0.30.0 旧的九文件库存不能直接沿用，须重新生成并审核合同、镜像与观察包摘要。

| vLLM Ascend | vLLM | Python | CANN | torch_npu | Transformers |
|---|---|---|---|---|---|
| 0.23.0 | 0.23.0+empty | 3.12.13 | 9.1.0 | 2.10.0.post4 | 5.5.4 |
| 0.30.0 | 0.30.0+empty | 3.12.16 | 9.2.1 | 2.10.0.post7 | 5.14.1 |

两者的 torch 元数据均为 2.10.0+cpu。上述检查不能证明驱动可用、设备兼容、加载成功或多 Rank 实际执行。两套目标 27B 权重的索引、张量头和文件大小已核对，各 1,199 个张量。完整身份和布局仍由[派发前检查](SWITCH_LARGE_DISPATCH.md)复算。配置检查和文件头检查均不能代替分片内容校验。

## 启动参数和实际配置

独立并发测试额外核对[服务源码、HTTP 收发和异步 Rank](SWITCH_CONCURRENT.md)。用 `python -B -I -S scripts/switch_concurrent_source.py ROOTFS` 只读检查。服务端的流式观测由独立受管入口按场启用，固定批的同步引擎继续使用原有合同。

调度方仅在确认独立许可后返回含 `factory=None` 的生产配置，选择[内置服务](SWITCH_CONCURRENT.md)。无配置时等待。内置入口限 DP1 和冷缓存，预先检查全部三臂。每场单独启动、复核实际 Rank、撤销补丁并关闭引擎。无法证明整组进程释放时停止接续。现场调度方仍须提供外部截止和独占确认。

[引擎适配器](../scripts/switch_ascend_engine.py)在三个位置核验配置。

1. 创建子进程前和子进程导入框架前，先核对 21 个入参的字段集合、单前端限制、TP × PP × DP 与授权资源数、同步调度和启动策略。[外置 DP](SWITCH_ASCEND_REPLICAS.md)可以分别启用旧端对照和目标候选，每个本地引擎仍须满足单前端条件。
2. 传给 `EngineArgs` 的嵌套 MTP 配置使用独立副本。构造后逐项对照原始输入，禁止改写资源数量、分词器、调度预算或加入额外生成覆盖。通过后才能创建引擎。
3. 引擎就绪前和每次 `verify()` 时，从实际配置回读全部 21 项，另核对 Graph 模式。检查失败的引擎不能交付就绪回执。正常退出与故障后的资源结清需要独立证明。

在 0.30.0 的镜像源码中，`ModelConfig.language_model_only` 是初始化参数。实际文本模式保存在 `multimodal_config.language_model_only`，模态限额字典不能证明文本模式。显式 `mp` 由 `parallel_config.distributed_executor_backend` 回读。即使 `generation_config="vllm"`，框架仍会叠加 `override_generation_config`，因此必须同时确认覆盖为空。引擎的 `log_stats` 应为 `False`。这些是源码和离线回归结论。0.23.0 的对应字段尚待复核，缺项直接拒绝。两版均未据此通过设备验收。

在仓库根目录可复现[参数漂移与 MTP 反例](../tests/switch_extras/switch_ascend_effective_cases.py)和[逐进程采样反例](../tests/switch_extras/switch_ascend_probe_cases.py)。

```sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_ascend_effective_cases.py' -v
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_ascend_probe_cases.py' -v
```

本次变更只涉及宿主核验，沿用默认关闭的观察插件和原有卸载流程。引擎与探针适配器均参与运行时摘要。更新或回退这次提交后，重新生成受影响的运行时标识、审核工单与报价，旧记录仅在对应版本回放。保留失败回执，不跨版本复用批准。

## 生成审核输入

若没有三臂完整报价，可先用[独立校准](SWITCH_ASCEND_CALIBRATION.md)获取分组和各 Rank 的计时原件。遇到配置、硬件、上下文或显存不可行时保留诊断。只在调度重新确认预算且原件可核实时生成草案。详见[审核输入](SWITCH_ASCEND_REVIEW.md)。

独立筛选可使用[冻结的 GSM8K 训练题](SWITCH_ASCEND_SCREEN_SOURCE.md)，按实际分词长度分配槽位，保留独立审批摘要。多进程状态重组可先做[四进程 CPU 回环预检](SWITCH_ASCEND_GLOO_PREFLIGHT.md)。两项均不产生精度得分或上卡授权。

1. 从[独立原文](SWITCH_ASCEND_COHORT.md)构建筛选负载。缺目标参考时，先单独审核并结算[原生参考采集](SWITCH_ASCEND_REFERENCES.md)。再用[两阶段逐层状态审核](SWITCH_ASCEND_STATE.md)生成未报价工单，绑定实际目标权重、输入 ID、布局和逐层状态要求。需要适配时必须取得对应服务范围的独立证据。多 Rank 的短样本必须先完成[上游接口核对](SWITCH_ASCEND_TRACE_INTERFACES.md)和[逐次授权与结算](SWITCH_ASCEND_TRACE_HOST.md)。缺证明先保留工单。
2. 用[审核草案生成器](SWITCH_ASCEND_REVIEW.md)为所有候选绑定镜像、观察包、实际配置和独立四档报价。审核方核实旧最优依据和硬件条件，再冻结正式审核摘要。
3. 报价册与调度初始分配改变了工单身份。按状态审核说明重建筛选阶段的工单和集成绑定，禁止直接复用报价阶段的证明。只有就绪阶段才交由运行器执行。

控制端将当前提交的 `scripts` 放入 Python 模块搜索路径。以下片段中的实参由可信宿主传入。准备阶段可在只读镜像上生成身份。使用真实模型目录和独立审核的旧最优证据与报价。审核内容确定后才可签发调度额度。

```python
import switch_ascend_engine as engine
import switch_ascend_host as host
import switch_ascend_public_quality as quality
from switch_trial import digest

image = engine.audit_image(rootfs, release)
native_pin = host.identity(image, archive_sha256)
candidate_pin = host.candidate_identity(
    image, archive_sha256, candidate_config, chunked_prefill, patch_sha256
)
quality_request = quality.prepare(
    dataset_paths, environment_sha256=digest(image), model_roots=dict(source=old, target=new)
)
```

- 审核表中当前适配器使用相同镜像和观察包执行旧最优及新原生，二者的运行时标识填 `native_pin`。每个新候选独立按其配置、有效 Chunked Prefill 开关与可选补丁摘要计算 `candidate_pin`。纯配置候选的 `patch_sha256` 为 `None`。旧最优需要其他镜像或插件时先适配并重审，不得改写历史身份。
- `inputs` 按派发协议提供 case、catalog、review、review_sha256 和必要的集成信息。仅收录通过原始业务集校验和容量检查的候选。两模型分别保留模板，两个新模型运行臂共用同一模板。启动前复查绑定，并在实际工作进程中比对生效模板。公开集和业务精度使用不同合同。
- [筛选输入预检](../scripts/switch_ascend_screen.py)从已核对的目标分词器逐条编码，逐组检查实际长度并冻结输入 ID 摘要。运行时再次核对输入 ID，相同长度无法掩盖分词变化。模板负载中的 4096 或 8192 不能直接作为原始请求的长度。若不匹配，按真实筛选负载重新冻结工单和参考，不截短或填充请求。正式固定批 357 条原文、主测和尾批协议保持独立。
- 省略 `profiles` 后，宿主从已审核的 `references` 和 `prompts` [自动构造诊断批](SWITCH_PROFILE_BATCH.md)。先重算每组的目标分词和各配置每个副本的逐步容量及分块限制，再核对先前固定的有序输入。新工单或目标多副本模式下显式传入的 ID 必须与选批结果完全一致。保留旧单前端独立诊断入口，仍需检查词表与容量。实际调度逐 Rank 核实，筛选参考与正式业务标注分离。
- `shared` 必须是外部调度方统一指定的私有持久目录。Linux 主机时钟、分配 ID、总卡时、硬截止、物理资源编号、审核摘要及逐操作审批均由调度方提供。令 `ASCEND_VISIBLE_DEVICES` 为物理编号序列，`ASCEND_RT_VISIBLE_DEVICES` 为该序列中的逻辑下标。映射必须与本次独占授权逐一相同。远端准备完成后仍需核实被监控任务已交接和独占，不能自签授权。

## 授权后的调用

完整换模验收应在定价前冻结 `case["concurrent_validation"]`，再向下方的 `host.run` 额外传入 [`concurrent=provider`](SWITCH_CONCURRENT.md)。固定性能通过后，宿主联系调度方核对独立服务授权，按已结算的进度接续。原有固定批单项工单不自动扩大测试范围。缺服务证据时不得据此宣称完整换模通过。

已复核的旧端多副本配置按[旧端对照接续](SWITCH_ASCEND_HANDOFF.md)在下方调用中另传 `coordinated_dp=True, old_original=comparison_path`。运行器在筛选前重放旧模型获胜原件，重新绑定生效配置和资源。新模型默认使用单前端。已审核[新模型多副本候选](SWITCH_ASCEND_TARGET.md)时独立传入 `target_replicas=True`。

只在已审核的 Linux 镜像内使用。保留主模块保护以便子进程通过 spawn 启动。传入可信对象，禁止把远端输入当作授权函数或补丁代码执行。

```python
if __name__ == "__main__":
    result = host.run(
        old, new, private_study_root, inputs=inputs, shared=shared,
        grant=grant, grant_sha256=grant_sha256, approve=authorize_operation,
        archive=archive, archive_sha256=archive_sha256, release=release,
        references=references, prompts=prompts,
        study=study, policy=policy, phase="decode", timeout_s=300,
        max_trials=1, max_sections=4, quality_request=quality_request,
        sandbox=judge, event_reader=read_events, patch=patch,
        delivery_binding=delivery_binding, patch_states=patch_states,
    )
```

1. 默认关闭计算补丁，纯配置时 `patch`、`delivery_binding` 与 `patch_states` 均传 `None`。优化补丁须额外提供审核绑定、[逐候选对照原件](SWITCH_PATCH_STATE.md)和可信工厂，只能在新优化臂显式开启。[观察包](SWITCH_ASCEND_DELIVERY.md)含 Rank 探针、Profiling 和逐层状态观察器。新版本必须重新冻结运行时摘要。
2. 宿主在确认授权、有效租约及可见性后启动同步子进程，按真实配置创建引擎，核验生效设置。单机同步 V1、文本、BF16、mp 执行器为当前边界。多 DP、MTP、Graph 和其他组合须实际验证，未支持参数直接拒绝。不得因搜索空间包含参数就认定引擎已支持。每次筛选前后比对工作进程状态。固定批按组首尾和每次实际步进审计，保留逐事件超时检查。
3. 单次超时仅限制调用。调度方还须外部强制执行总时限、预算和独占。正常关闭先排空，核对引擎退出、进程组消失及租约释放。任何异常保留未结标记，核对本任务的残余进程和实际费用后再恢复。禁止清除他人标记或干预其他任务。
4. 通过性能四段验收后按[四套公开精度](SWITCH_ASCEND_PUBLIC_QUALITY.md)采集。无[隔离判题器](SWITCH_ASCEND_EVAL.md)时令 `judge=None`，HumanEval 待验。回放还要核对调度目录持有的结果摘要。回归进入同审核条件的否决记录。缺业务标签时始终保留业务待验，所有路径禁止自动部署。

传入公开题集时，宿主先按候选报价执行[逐题容量与时限预检](SWITCH_ASCEND_CONTEXT.md)，在私有目录保存报告，返回 `quality_preflight` 摘要。可独立指定正整数 `quality_timeout_s` 作为每轮质量采集秒数，默认沿用 `timeout_s`。引擎单次调用仍最多 600 秒。授权请求绑定预检摘要及轮次时限。正式采集前再核实剩余窗口与卡时。超限或无法复核时公开集保留待验，不启动该轮，不截题，不妨碍独立性能步骤。授权方必须独立执行硬截止。

## 复现和验收范围

整份公开集因上下文或时限无法运行时，宿主支持[独立整套排队与恢复](SWITCH_ASCEND_QUALITY_QUEUE.md)。单套必须单独批准。外部固定的整份合同保持原样，遇到部分不可运行时保留待验。

```sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_ascend*.py'
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_cycle*.py'
python -B -X utf8 scripts/switch_loop.py joint demo --trace communication --out PRIVATE_COMM
python -B -X utf8 scripts/switch_loop.py joint demo --trace communication --replay PRIVATE_COMM
python -B -X utf8 scripts/switch_loop.py joint demo --trace compute --out PRIVATE_COMPUTE
python -B -X utf8 scripts/switch_loop.py joint demo --trace compute --replay PRIVATE_COMPUTE
python -B -X utf8 scripts/switch_memory.py --cross-model-holdout
```

离线用真实操作系统进程、管道、时钟、文件锁和独立回放，设备和模型服务部分使用测试替身。通信与计算合成案例各枚举 768 个组合，28 个通过约束，回放复现选点。未据此推断真机性能、精度或节省卡时。完整验收按[阶段目标](SWITCH_CAMPAIGN.md)执行。
