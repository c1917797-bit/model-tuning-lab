# 外置 DP 的固定批验证

同一台已获独占授权的机器可以在一个控制器下启动多个独立的同步 V1 前端。支持无前缀缓存的固定批、独立计量的质量会话和[新模型多副本的筛选与复采](SWITCH_ASCEND_TARGET.md)。默认关闭。每个副本内部使用原生 TP 和 PP，`data_parallel_size=1`。全局 DP、进程数和计费设备数保持原值。这里不建立原生跨副本 DP 通信组。

## 离线准备

在[旧端对照流程](SWITCH_ASCEND_CONTROL_BUNDLE.md)的预览和重建阶段均加同一个开关。使用独立私有输出目录。

~~~sh
python -B -X utf8 scripts/switch_ascend_control_bundle.py "$OLD" "$NEW" \
  --draft "$PRIVATE/unpriced-with-references.json" --draft-sha256 "$DRAFT_PIN" \
  --screen-paths "$PRIVATE/screen-paths.json" --rootfs "$ROOTFS" \
  --coordinated-dp --out "$PRIVATE/source-replicas.json"
~~~

- 原生臂固定 DP1。开启开关时只从旧模型的 DP 多副本配置中挑选对照候选。两臂使用同一份经审核的独立短测输入。目标模型的常规候选选择保持不变。
- 审核接口只接受已检查的 0.30.0、`qwen3_5` 稠密模型。缺少任何布局复核或实际硬件身份时返回 `review_inputs` 和退出码 3。没有候选则保留 `revise_control_space`。不能签发可执行合同或代替调度。
- 在布局和硬件复核之后，程序重新核验两套模型，并按同一组固定输入构建独立的原生和处理臂短测合同。单独的[校准调用](SWITCH_ASCEND_CALIBRATION.md)按各自合同的 `coordinated_dp` 布尔值传参。只有多副本处理臂传 `True`。后续用 [assess 与 run](../scripts/switch_ascend_control_resume.py)复核原件、余额和新的独占许可。
- 旧模型的正式对照依次核对 357 条原文的主测、补测和逐次释放。旧端胜出后按[三臂换模接续流程](SWITCH_ASCEND_HANDOFF.md)重建合同和报价。短测也可以独立核对新模型的多副本配置。新模型的 Profiling、在线并发和质量服务还需各自的多前端接入。

## 27B 源模型离线对照

使用已固定的 Qwen3.6 27B 与 Qwen3.8 27B 清单、两套实际分词器和同一份 357 行原文重新生成两份预览。19 个容量可行的源端配置中，1 个与基线对应同一引擎。其余 18 个按启动方式分开选择。下表均为工单假设下的规划值。

| 旧端预览 | 可选配置 | 首选 TP / DP / PP | KV Cache | 预计每卡余量 |
|---|---:|---|---:|---:|
| 单前端 | 11 | 4 / 1 / 1 | 8 GiB | 28.45 GiB |
| 外置 DP | 7 | 2 / 2 / 1 | 16 GiB | 7.57 GiB |

两份首选的分块阈值均为 1024，主测四档 Prefill 轮数下界均为 756、175、115、64。轮数相同无法判断哪组更快。外置 DP 需要留意更低的单卡余量。两个预览都停在布局与真实硬件复核前，未派发短测或性能任务。未开启开关时的旧端、目标端首选均与此前结果相同。

## 设备、请求和逐进程证据

1. [引擎适配器](../scripts/switch_ascend_engine.py)按现场授权的有序映射，将连续的 TP × PP 个逻辑设备分给一个副本。子进程在导入框架前只收窄自己的 `ASCEND_RT_VISIBLE_DEVICES`，保留外层物理列表与完整母租约。检查分区、实际设置、模板、EOS 与 PID，禁止重复设备、越界下标和继承其他 DP 组。父进程不改设备可见性。
2. [协调器](../scripts/switch_ascend_replicas.py)将第 i 个槽位分给 `i % dp`，各副本分别持有自己的控制管道。并发步进，只调用仍有请求的副本。每组核对原始请求、内部分配 ID、分词结果、输出顺序、缓存和结束状态。只有全部工作进程本组记录读完后才允许下一组。空闲副本没有调度步，仍然必须有启动、激活、退出和计费记录。
3. [探针桥接](../scripts/switch_ascend_replica_probe.py)为每个本地引擎单独安装原有可卸载观察器。私有原件保留本地进程坐标、设备、激活和合同。回放按原授权重建全局 Rank 和设备编号，对照工作进程状态、样本、源码、调度及输入摘要。缺副本、跨副本请求、篡改映射和末 Rank 失败均拒绝整组。
4. 0.30.0 的 `v1/engine/core.py` 在 PP 大于 1 时使用批队列。一次前端调用可以提交工作后空返回，也可同时提交下一步并取出前一步结果。[队列观察](../scripts/switch_ascend_pipeline.py)核对源码与队列深度，按实际入队和出队的调度内容校验对应的 Rank 窗口。保留工作进程的原始时间戳，继续检查 TP 交集、PP 因果关系、跨副本首步重叠和可见 token 时序。非采样阶段允许没有采样输出。队列重排、遗漏工作、错配或提前提交均作废。
5. 父端统一持有[租约](SWITCH_ASCEND_SETTLEMENT.md)。占用成本包括空闲设备和清理时间。异常时尝试取消未完成的本组请求并关闭全部子引擎。任一清理结果不明时保留失败和未结记录，禁止复用租约。外部调度方仍须强制执行硬截止并独立确认资源释放。

## 可复核边界与回退

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_ascend_control*cases.py'
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_ascend_partition_cases.py'
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_ascend_replica*cases.py'
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_ascend_pipeline_cases.py'
~~~

[联合测试](../tests/switch_extras/switch_ascend_replica_probe_cases.py)用两个独立的前端进程和四个工作进程运行四档短测，分别覆盖 TP2 × DP2 和 PP2 × DP2。模型、调度、设备和生成输出由 CPU 夹具提供。进程、管道、通信、时钟、实例方法安装及恢复实际执行。待真机核实设备隔离、通信初始化、全 Rank 采样与回退、真实峰值和资源结清。未证明端到端加速或精度无损。

在 Linux Python 3.12.16 上禁用设备后端，重跑上面后三条命令对应的 27 项测试，全部通过。复核中出现过两类失败。

- 把一次前端步进当成一次工作进程提交时，PP 先入队、后返回的样本无法配对。现在按 FIFO 校验提交和取回，保留提前返回、乱序和遗漏的反例。
- 启用队列启动检查后，旧分区夹具缺少对应队列，PP2 进程在就绪前被拒绝。只在测试进程中固定夹具源码并构造队列。已占用的队列和深度不符的队列仍须拒绝就绪并关闭进程。生产环境继续核验原框架源码。

撤销时先停止本次派发，确认每个进程已停用补丁并卸载探针，排空并关闭引擎，独立复核本次分配结清。下次不传开关，重建单前端方案。代码回退使用对应提交的 `git revert`。保留原始失败证据，运行器变更后重新审核身份、配置和报价。观察器仍按[可移除交付包](SWITCH_ASCEND_DELIVERY.md)管理，未修改官方镜像和框架。
