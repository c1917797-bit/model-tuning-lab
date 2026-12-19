# TokenWeave + ALT 的跨流恢复

[TokenWeave 图 7b 和 §4.1](https://arxiv.org/pdf/2505.11329v5#page=6)让一片归约与归一化同另一片计算重叠。本次把这一思路用于[既有 ALT 分片布局](ALT.md)的恢复成本。两个投影均保留，末次 AddNorm 之后的通信流可以独立拼接残差并还原 norm2。主流继续分片计算 QKV 或 QKVZ，最后才汇合。这是对原流水的昇腾适配假设，论文没有给出这一改动的收益。

## 依赖和存储

- A 为冻结 `tw19altlive` 的原实现。B 只改 `tw_lean.py` 中的返回张量分配、恢复顺序及对应等待。权重、行切点、两处各两次 HCCL、原生算子、首末层逻辑顺序、62 条中间残差边均保持不变。
- 主流在最后一次 Down 提交归约前分配两个返回地址，最后一片的 ready 事件保证通信流写入前已有的主流读写已完成。通信流先用 `cat(out=)` 写入分片残差，末层另按逆置换恢复。随后拼接 norm2 并用 `index_select(out=)` 还原。临时拼接张量只在通信流使用。主流等待每片对应的 AddNorm2，保留其值直到 Q1 也提交完毕，再向通信流发回消费完成事件。主流还原 Q 后才等待另两项，三个返回地址都属于主流。异常退出先双向收尾，不重试归约。
- 额外提前持有两个目标地址可能抵消并发收益。审查两个臂独立的 `peak_bytes` 与 `retained_peak_bytes`，报告常规和全保留批峰值。量纲是每秩相对该组开始时的活跃分配增量。CPU 模拟只校验依赖、分配顺序、逐位拒绝和 63 段接管，无法替代 yyp 对原生 out= 支持、实际重叠或显存峰值的验证。

## 运行和判读

CPU 运行 `python -B -m unittest test_tail21`。设备回放沿用[TP4 协议和 MAIN 命令](paper21_TASO.md#yyp-本机执行与复核)，在新目录保存下列七份文件。冻结的 `paper21_replay.py` 仅提供测量协议，其摘要及新入口均进入计划。运行时无需 `paper21_flow.py`。

```bash
for file in tail21_flow.py tail21_replay.py tail21_owner.sh paper21_replay.py alt_edge.py depth_replay.py depth_owner.sh; do
    cat "$src/$file" > "$file"
done
bash -n tail21_owner.sh
python3 -B tail21_replay.py "$C" > plan.json
```

新标签用 `tw21-tail-<唯一后缀>`。在相同 MAIN 载荷中调用 `tail21_owner.sh`，其位置参数顺次为 runtime、C、pin、Q38_TW_LIB、Q38_FFN_LIB、Q38_VARIANT。释放并验证原始清单后运行 `python3 -B tail21_replay.py "$C" "$owner/results"`。检查 1920 项真实 BF16 位型和有限性，失败立即停止。对每帧查看 `tail_restore_vs_alt`。设备时间与含连发等待的墙钟配对中位节省均为正、分别至少赢 7/12、两种顺序结论一致且常规峰值不增，才建议进入后续验证。四帧全来自 Q32，只判断投影局部增量。
