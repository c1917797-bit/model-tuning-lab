# 从设备时间线到主机与依赖归因

申报单一形状的源码热点时，先[逐秩核对原始区间与 TP 调用](SWITCH_PREFILL_EVIDENCE.md)。若只有局部依赖图，可保留诊断，省略没有完整时间证据的源码声明。

[switch_profile](SWITCH_PROFILE.md) 统计每秩观测时间。要回答“哪次主机下发与哪次执行有关”，还需同一轮的事件记录、时钟校准和依赖证据。[归因工具](../scripts/switch_attribution.py)读取离线侧车，复用 [flow_rank30](../projects/qwen38-stable30-20261221/analysis/flow_rank30.py) 的区间并集覆盖、秩间离差与最近秩分位数计算。它不访问设备、不采集系统日志。

在仓库根目录执行以下示例。示例 CSV 和 [事件侧车](../examples/switch_attribution/compute.json) 均为人工构造的数据。fixture 函数只接受与本地合成样例完全一致的报告，并使用本地检出的 CSV 字节摘要，兼容不同系统换行。

~~~python
import sys
from pathlib import Path
sys.path.insert(0, "scripts")
from switch_profile import analyze
from switch_attribution import attribute

profile = analyze(Path("examples/switch_profile/compute"), expected_ranks=4)
report = attribute(profile, Path("examples/switch_attribution/compute.json"))
print(report["features"], report["rank_tail"], report["source_map"])
~~~

## 侧车约定

1. schema 为 switch-events/v1。profile_sha256 对应离线 msprof 报告的 evidence_sha256，synthetic 与其一致。所有事件使用已校准的共同相对纳秒坐标 correlated_ns，span_ns 为观察窗。时钟未校准或无法确认同一轮次时，不应制作跨域侧车。时钟字符串本身不能证明校准。
2. events 记录 id、kind、start_ns、end_ns 与直接前驱 deps。排队 queue 需要入队和派发事件，CPU 下发 launch 需要实际 API 区间，图编译 compile 需要编译器事件。只填有证据的时段。跨流重叠任务不要互设因果边。直接前驱须已结束，重复、缺失、自环、逆序和重叠依赖将被拒绝。
3. 计算 compute、通信 communication 和搬运 memory 需要提供 rank 和匹配的热点 label。rank 是报告中的 rank_index。程序按秩核对片段数、累计时长和活动区间并集上限。只接受报告中可复核的热点。通信需用 collective 标明同一调用，各秩各一次且算子标签一致。先在每秩求本地持续时间，再比较各秩离差。并列最长不归给某一秩，时长较长也可能是等待其他参与者。
4. 可选 memory 中，capacity_bytes 是每秩容量，peak_bytes 按报告秩序排列。每个 capacity 事件要有 requested_bytes 和同域相对纳秒的 [allocation 分配证据](SWITCH_REWRITE_ALLOCATION.md)。实际申请与当时活跃字节之和必须超过总容量，还要核对释放、重试成功和同秩消费的依赖路径。仅凭运行峰值与申请量无法证明当时的容量不足。历史记录缺少该证据时按原版本复查，不能把峰值补写成当时占用量。
5. sources 绑定已观测热点、形状、精度、仓库相对路径、从 1 起算的源码行号和统一 LF 后的源码 SHA-256。只读指定的仓内源文件。输出的 calls 统计侧车中各秩的事件次数。操作者仍需核查调用关联和进程实际加载版本。摘要不能证明某条源码确已在生产热路径执行。

对可生成的 `silu_mul`，还要用 Python AST 核对乘法表达式的起始行。只接纳能静态解析到 `torch.nn.functional.silu(gate) * up` 的唯一直接调用，允许明确的导入别名，要求调用位于无分支函数或方法内。示例 [modeling.py](../examples/switch_graph/modeling.py) 的第 16 行满足此条件。把行号改成第 1 行的文件说明或第 14 行的投影调用，即使文件摘要正确也会被拒绝。

同一文件出现多处匹配、导入名被遮蔽、乘法次序相反、动态激活函数或非 Python 实现时，须先独立复核。缺少明确调用点时可省略该条 sources，保留时间线分析，不据此生成算子。其他标签仍只检查文件、行、形状与精度，不能从中推断已验证算子语义。

## 如何读路径和潜力

按结束时间排序，在有证据的依赖边上计算最长工作时长链。只对该链求和，缺失区间进入 unattributed_fraction。多个等长路径时，按事件 ID 作固定选择。源映射中的 critical_fraction 和 features 都以总观察窗为分母。未归因部分不小于最大单项或主项并列时返回 unknown。空白时段不自动分配给 CPU。

样例总窗为 200 微秒，最长链包含排队 4、编译 2、下发 19、计算 125 和搬运 16 微秒。剩余 34 微秒保留为未归因。虽然出现 8 条通信事件，不能把通信累加到链上。将计算耗时理想地置零后重算最长链，另一条分支限制了机会，链长从 166 降至 80 微秒。若未归因时间保持不变，理想上限为 200/(200−86)≈1.75 倍。该估算只对应声明的依赖图，不代表实测加速。缺失依赖、未采样事件及设备行为变化都可能改变结论。

~~~sh
python -B -m unittest discover -s tests/switch_extras -p switch_attribution_cases.py -v
~~~
