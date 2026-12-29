# 短输入优化能否复现

[第一轮筛查](SWITCH_GDN_SCREEN.md)使用单条短提示。通过筛查的 `chunk` 进入独立复核。使用原生实现对照，复用同一份已通过激活与卸载检查的 ZIP，不把被拦截的卷积补丁叠加进去。继续默认关闭。

## 预先规定的方案

- 复核对象为 141,376 个随机参数的 Qwen3Next，单线程、CPU、FP32、批量 1，PyTorch 2.8.0+cpu，Transformers 4.57.6。核对原有输入、负反馈、两项筛查的完整记录和归档字节。选择依据只来自上轮结果。
- 分别使用 5、16、32、48、63、64、65、120 个输入 token。按固定种子域、长度、变体和位置生成 16 条新的 token 序列，不使用上次的提示或循环扩展。每次生成 4 个 token。为分离进程差异，三个全新进程顺序运行相同的 16 条输入。每个进程每条输入做 4 对计时，原生先跑和候选先跑各两对，长度顺序按轮次打乱。
- 每个进程在计时前对两种实现分别采集一次逐层状态和 GDN 热点。校验第 0、2 层分派、每步贪心输出、logits、隐藏状态、KV、卷积和递归状态。计时后重新获取全部原生状态并与最初参考比对。各进程参考也要相等。每个计时样本先热身一次，计时不含探针、模型加载、打包和哈希。
- 以长度为单位复用[上轮判据](SWITCH_GDN_SCREEN.md)，两个顺序的吞吐配对变化中位数均为正，至少 16/24 对改善，两个顺序的首 token 和平均解码间隔均不得退化。每个进程和每个提示也分别要求吞吐中位数提升且首 token 不退化。保留各分组数据，无加权抵消。仅对被测试的离散长度作 CPU 判定，不自动选择长度阈值。
- 64 及以上必须全部回退，保留计时以观察分派开销，任何正变化均不记为算法收益。模型位置上限为 128，示例服务配置上限为 64。输入加输出超出示例配置时只测试直接调用。没有服务、业务流、NPU、模型质量或跨代结论。

## 执行和复核

在仓库根目录，使用与上轮相同的本地输入。独立复核只从上轮筛查回放开始。已有输出目录只读复核。失败保留原始文件。新采集使用空的新路径。

~~~sh
python -B -X utf8 scripts/switch_loop.py gdn-holdout --probe ../tiny-hybrid --study ../tiny-study --feedback ../feedback --screen ../gdn-screen --out ../gdn-holdout
python -B -X utf8 scripts/switch_loop.py gdn-holdout --probe ../tiny-hybrid --study ../tiny-study --feedback ../feedback --screen ../gdn-screen --replay ../gdn-holdout
~~~

[入口](../scripts/switch_gdn_holdout.py)记录源版本、输入、成本流水和三份进程回执。[工作进程](../scripts/switch_gdn_holdout_worker.py)只加载固定本地 CPU 模型和已核验的归档。[重算逻辑](../scripts/switch_gdn_validation.py)检查分派、顺序、时钟、权重和参考摘要。复采份额仅限所在阶段的 GDN 窗口。
