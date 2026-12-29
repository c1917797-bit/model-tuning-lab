# 从 msprof 导出识别下一步复核方向

在仓库根目录读取一次已经导出的任务时间线。脚本仅使用标准库和仓内 [msprof20](../projects/qwen38-stable30-20261221/analysis/msprof20.py) 的设备任务解析、秩映射、阶段窗口和时间并集算法。它不连接设备，不调用采集器，不改写输入。

~~~sh
python -B scripts/switch_profile.py examples/switch_profile/compute --expected-ranks 4
python -B scripts/switch_profile.py examples/switch_profile/communication --expected-ranks 4
python -B -m unittest discover -s tests/switch_extras -p switch_profile_cases.py -v
~~~

将目录参数换成有权使用的离线导出目录，把 expected-ranks 改成实际参与该次采集的秩数。原始导出与运行日志应留在仓库外。Python 入口为 `analyze(folder, expected_ranks=4)`。

## 需要哪些文件

- 每次只选一组采集。脚本递归查找 CSV，优先使用 task_time，其次 kernel_details、op_summary。只消费首个命中的文件族，避免把同一任务的多张表当成多次执行。若要检查另一族的形状信息，请将该族和对应窗口单独放入一个输入目录。
- 任务表需要设备或秩、任务类型、名称或 OP Type、起点以及持续时间或结束时间。支持 ns、us、ms、s，按列头单位转换成整数纳秒。相同设备分散在多个任务表时停止，防止跨采集拼接。
- 推荐在根目录放 [steps.csv](../examples/switch_profile/compute/steps.csv)，使用同一时钟域下的 step、start_us、end_us、phase、tokens，必要时加 device_id 或 rank 列。没有该文件时识别 step_trace 表。若每个 worker 的设备均重映射成 0，可使用 msprof-rankN 子目录及对应 windows.json。两种窗口不能同时指定。各秩需要相同步骤标签与 token 数，阶段窗口不得重叠。
- 无步骤边界时，仅分析每秩首尾可见任务之间的范围，阶段标为 unlabeled。汇总排除显式 warmup 和 verify 窗口，分阶段结果仍完整保留。导出缺秩、任务无计时、各秩主导类别不一致或归因不清时，dominant 为 unknown，先检查采样。窗口中完全没有任务时拒绝将整段当成 gap。
- 只输出公开算子族或匿名标签、局部秩顺序、时长和摘要。inputs 包含相对文件名摘要、长度和原始字节 SHA-256。evidence_sha256 绑定文件集合及内容，parser_sha256 标识解析器。未声明 synthetic 的文件也需要单独核对硬件、框架、checkpoint、负载、采样完整性及原始证据。

## 比例与上限如何解读

在每个秩的阶段窗口内按起止事件扫描。并行的同一类任务只计算一次，同一算子跨流重叠也不重复计时。仅有一类活动时计入 compute、communication 或 memory。只有显式的 HCCL、HCOM 或集合通信被计入通信。memory 表示 DMA 等搬运活动，不能仅凭时长判定带宽饱和。无法拆分的融合通信或其他任务计入 unknown。多类同时活跃计入 overlap。没有观测到任务的部分记为 gap，原因可能是采样缺失、等待或其他未跟踪的工作，需另查主机与调度轨迹。

features 先在每秩按窗口时长归一化，再对各秩等权平均。四项比例加上 overlap_fraction 和 unknown_fraction 合计为 1。各秩时长不能相加当作模型墙钟。rank_span_spread_us 仅描述各秩窗口总跨度的极差，不能说明跨设备时钟已同步。phases 按阶段给出独立摘要与候选热点。

hotspots 按只有该算子族活跃的时间份额 exclusive_fraction 排序。task_segments 统计裁剪后片段，跨两个窗口的任务会形成两个片段。设独占份额为 f，serial_speedup_ceiling 为 1/(1−f)，仅表示其他区间不变且可完全消除该独占时间的理想串行估算。f 为 1 时返回 null。通信规约的累加时长、通信独占时长及该估算都不能证明存在相同大小的可消除关键路径。

## 用两组人工构造的时间线复核

| 四秩样例 | 计算独占 | 通信独占 | 搬运独占 | 空白 | 交叠 |
|---|---:|---:|---:|---:|---:|
| [compute](../examples/switch_profile/compute/kernel_details.csv) | 62.5% | 9.5% | 8% | 10% | 10% |
| [communication](../examples/switch_profile/communication/kernel_details.csv) | 5% | 67% | 8% | 10% | 10% |

两份文件均显式标记为合成数据。在通信样例中，每秩 200 微秒窗口内的通信任务原始时长之和为 214 微秒。去除同类交叠后并集为 154 微秒，扣除 20 微秒与计算的交叠，独占为 134 微秒。这里没有声称模型可缩短 134 微秒。

计算样例的 silu_mul 独占份额是 52.5%。只有显式 SiLU 乘法标签、两个同形同类型的操作数、四秩覆盖及与目标图一致的形状和精度才可用于选择下一项验证。示例为 [16,64] FP32。单一打包输入、形状冲突或缺字段会使形状和精度为空。还需依据 [架构与源码分析](SWITCH_GRAPH.md) 检查实际语义、布局、数据依赖和执行路径。采样建议不构成设备授权或部署许可。

对 [Qwen3Next 的门控归一化](SWITCH_HYBRID.md)，两种输入形状须分别绑定 Prefill 和 Decode。配对归因核验各阶段的逐秩事件、时间窗口和代码行。模型目录之外的显式源码可用 `--model` 指定，在来源表中用 `@model` 引用。
