# 从 GDN 热点到可回退的单项对照

[反馈诊断](SWITCH_FEEDBACK.md) · [单列卷积](SWITCH_CONV_KERNEL.md) · [短序列递归](SWITCH_CHUNK_KERNEL.md) · [交付包](SWITCH_GDN_DELIVERY.md) · [能力边界](SWITCH_READINESS.md)

## 什么时候才值得改算子

仅适用于已有的随机微型 Qwen3Next CPU 探针。原生实现继续作为对照，关闭上轮门控归一化补丁。先只读重放 `improve`，核对模型、原始负收益、两阶段热点和追查结果。每个候选只改变一个位置，不叠加。

- Prefill 的最大已追踪项须为分块递归，存在补齐，且两种顺序下 65 个输入的耗时中位比都高于 64 个输入。保留矩阵形状和归约顺序，只缩短单块内补齐区的串行循环。边界跳变只能提出假设，不能证明优化有效。
- Decode 的最大已追踪项须为卷积更新，且检查过的实际计算量大于使用量，二者的差等于丢弃量。只计算最后一列，保持缓存和激活布局。减少乘加次数并不保证端到端加速。
- `--kind auto` 仅选择符合条件的项目。强制选择 `--kind chunk` 或 `--kind conv` 也要通过上述检查。代码使用两个受审专用实现，无法从任意轨迹生成通用内核。

## 复现和回放

从仓库根目录执行。使用 [CPU 配对研究](SWITCH_HYBRID_STUDY.md)及反馈目录。需要固定版本的本地依赖、源文件和原始记录，禁止下载模型。输出放在仓库和输入目录以外。

~~~sh
python -B -X utf8 scripts/switch_loop.py gdn-screen --probe ../tiny-hybrid --study ../tiny-study --feedback ../feedback --out ../gdn-screen
python -B -X utf8 scripts/switch_loop.py gdn-screen --probe ../tiny-hybrid --study ../tiny-study --feedback ../feedback --replay ../gdn-screen
~~~

[入口](../scripts/switch_gdn_screen.py)核对 Git 提交和相关源文件，按候选保存计划、独立进程记录、原始计时、复采窗口、成本流水、报告和 ZIP。已有输出目录只读复核。回放逐项重建决策、检查摘要与打包字节，不重新执行模型。不完整的目录保留用于排障，不能覆盖或择优重测。

## 预先规定的判据

1. 使用 PyTorch 2.8.0+cpu、Transformers 4.57.6、FP32、单线程、批量 1。固定 5 个输入 token，贪心生成 4 个 token。禁用、启用、移除临时副本后重启各用独立进程。逐层输出和缓存必须与参考逐字节一致。第 0、2 层在启用时每请求合计命中 Prefill 2 次或 Decode 6 次，禁用和卸载时为零。
2. Prefill 另测 16、32、63、64、65、127、128 个输入，64 起走原生路径。Decode 另测 63、64、65、127 个输入后的更新。分别核对原生、干预中和恢复后的状态。所有检查通过才启动[计时进程](../scripts/switch_gdn_worker.py)。
3. 每项独立测 24 对，交替原生先跑和候选先跑，每次先暖机一轮。按每对的候选值除以原生值减一，报告中位数、绝对中位差和两个顺序的中位数。吞吐用 4 除以生成 4 个 token 的总秒数，首 token 和后 3 个 token 平均间隔单列。包含模型前向和贪心选词，不包含包加载、哈希校验、分词和服务排队。
4. [决策](../scripts/switch_gdn_compare.py)要求两个顺序的吞吐变化中位数均为正，至少 16 对提升，否则为 `hold_throughput`。通过后，若任一顺序的首 token 或平均解码间隔中位变化为正，记为 `hold_latency`。全部通过也仅进入 `independent_cpu_review`。此规则是工程筛查，不能给出统计显著性或生产承诺。
5. 再单独做 4 对带探针的复采。目标份额只计算所在阶段 GDN 窗口内的独占时间。未归因耗时不小于首项或首项并列时，不判定热点转移。每条记录均禁止部署，不写入正式服务经验库。
