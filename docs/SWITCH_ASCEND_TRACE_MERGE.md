# TP 短样本逻辑状态还原

[聚合器](../scripts/switch_ascend_trace_merge.py)服务于[逐层对照](SWITCH_ASCEND_TRACE.md)。输入是同一次前向、同一请求、同一层、同一有效长度下的各 Rank 状态。调用方负责从真实块表选出有效槽，核实 TP 组成员、顺序及请求身份，仅把这些槽的 CPU 切片交给聚合器。只看等形张量的值无法证明 Rank 顺序或来源。不得将分页池、填充槽或其他请求的数据当作分片。

```python
from switch_ascend_trace_merge import make_layout, merge

layout = make_layout(case)
states = merge(shards, layout=layout, kind=kind)
```

`case` 须来自同一个已复核工单。布局只取目标模型的数据类型、关键维度和基线 TP 数。仅支持单个 TP 组，DP 和 PP 均为 1。`shards` 按组内 Rank 从 0 开始排列。输出为连续 CPU 张量，随后由观察器对逻辑张量计算指纹。函数保留输入精度，拒绝非有限值、缺少分片、形状或数据类型不一致。

| 状态 | 每个 Rank 的输入 | 还原方法 |
|---|---|---|
| `full_attention` 的 `key` 和 `value` | [1, 本地 KV 头数, 有效长度, 头维] | 按头拼接。若 TP 大于总 KV 头数，要求连续 Rank 组按相同倍数复制单头。先逐字节核对全部副本，再每组保留一份 |
| `linear_attention` 的 `conv` | [1, 本地 Q、K、V 通道总数, 有效历史长度] | 各 Rank 先拆开 Q、K、V，再按投影分别拼接，最后组成完整 Q、K、V |
| `linear_attention` 的 `recurrent` | [1, 本地 V 头数, K 维, V 维] | 沿 V 头拼接。允许全组一致的 FP32 状态或模型原精度 |

[仓内 27B 配置](../configs/switch_joint.json)的 TP4 每个 Rank 有 1 个 KV 头、4 个线性 K 头、12 个线性 V 头。Q、K、V 分别占 512、512、1536 个通道。直接拼接四块也会得到 10240 个通道，但第 513 个通道已经把第一块的 K 放在第二块的 Q 位置。测试用完整逻辑张量反向切片，再逐值比对还原结果。只校验形状会漏掉该错误。

物理布局归一化由读取端完成。只有确定本地通道按 Q、K、V 连续排列时才适用此方法。若设备以 [V 维, K 维] 保存递归状态，应根据已核实的实现转换轴，即使两维相等也要核实。卷积层可保留完整核宽或仅保留后续步所需的核宽减一列。聚合时保留实际宽度，禁止填补、裁剪或混用。具体服务所需的宽度由上层逐步验证。量化、交错通道、线性头复制或不均匀切分均须额外适配。聚合器支持核验的布局仍受上层调度与服务准入条件约束。

## 离线复核

```sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_ascend_trace_merge_cases.py' -v
```

[专项测试](../tests/switch_extras/switch_ascend_trace_merge_cases.py)覆盖 TP1、TP2、TP4，两步缓存交接、单 Rank 单值变化、复制副本的符号位差异、非方形 K/V 维度及错误分片。27B 维度用例只构造所需缓存张量，不加载权重。通过测试仅说明给定布局下 CPU 聚合符合约定，仍须在目标服务核验实际通信组、缓存布局、逐进程激活、回退与资源释放。
