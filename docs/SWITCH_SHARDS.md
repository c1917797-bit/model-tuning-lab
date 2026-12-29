# 用 CPU 核对并行切分的数值一致性

把 [联合搜索](../scripts/switch_space.py) 的候选配置交给 [check](../scripts/switch_shards.py)。它按 TP、DP、PP 三元组去重，对每种组合执行同一组小张量计算。脚本没有计时器，不初始化分布式后端，不读取真实模型或设备信息。

在仓库根目录的 CPU PyTorch 环境中执行以下示例。

~~~python
import json
from pathlib import Path
import sys
sys.path.insert(0, "scripts")
from switch_space import enumerate_space
from switch_shards import check

case = json.loads(Path("configs/switch_joint.json").read_text(encoding="utf-8-sig"))
report = check(enumerate_space(case))
print(report["checked"], report["skipped"], report["max_abs"])
~~~

## 对照方法

参考路径将 9 个请求按原顺序拼接，以 FP64 连续执行 8 层带残差的门控前馈网络。每层由两路 8→64 投影、SiLU 乘法及 64→8 下投影组成。输入和各层权重由固定整数序列构造。参考路径不切块、不切层、不切张量。

1. DP 按请求号轮流分配完整请求，最终按请求号恢复顺序。请求长度为 1、3、7、8、9、13、16、17、31，分区路径按块长 8 计算，得到 17 个块，其中 7 个是不满 8 的尾块。
2. PP 依层序等分为相邻阶段。每次跨阶段复制激活，核对传递后的结果。所有阶段在同一进程内依次执行。
3. TP 同步切分门控和上投影权重的列，然后切分下投影权重的对应行。各张量分区在本地计算 SiLU 和乘积，下投影的部分和相加后只添加一次残差。

逐元素检查形状、有限性和误差，绝对与相对容差均为 1e-11。结果包含参考输出摘要、各分区请求数、尾块数、阶段交接次数、局部求和次数和最大绝对误差。任何可表示组合的对照失败都会中止。检查最多接收 128 项，单轴最大 8、总逻辑分区最多 16，且 TP 和 PP 必须分别整除 64 和 8。超出范围的组合会列入 skipped。checked 为 0 时没有通过证据。

此检查仅验证小型前馈网络的分区运算。实际通信、流水线重叠、吞吐、KV 状态和线上质量仍需独立证据。运行以下测试可核对故意漏加一个张量分区、打乱输出顺序、错误维度与尾块处理。

~~~sh
python -B -m unittest discover -s tests/switch_extras -p switch_shard_cases.py -v
~~~
