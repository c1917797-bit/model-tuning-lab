# Qwen3Next 原生解码卷积缓存检查

[卷积检查器](../scripts/switch_conv_history.py)仅处理受审核的微型随机 CPU 夹具。它先用 [switch_improve.run](../scripts/switch_improve.py) 回放配对试验及原生 GDN 复采，要求 Decode 的首项是 `causal_conv1d_update` 且指令为 `inspect_convolution_history`。其他阶段的热项、未完成的复采或调整过的反馈不能触发本检查。全程关闭生成算子，无服务放行、设备动作或优化排名。

## 执行与回放

使用同一份 `--hybrid --operator-probe` 制品、原配对试验和反馈目录。若配对试验在反馈目录内部生成，省去 `--study`。输出可选独立空路径或反馈目录下的 `followup/convolution`。请保留这些本地证据，不要提交原始数据。

~~~sh
python -B scripts/switch_conv_history.py --probe PROBE --study STUDY --feedback FEEDBACK --out FEEDBACK/followup/convolution
python -B scripts/switch_conv_history.py --probe PROBE --study STUDY --feedback FEEDBACK --replay FEEDBACK/followup/convolution
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_conv_history_cases.py' -v
~~~

首次执行以单线程 CPU 加载已核对的两份权重分片，沿用固定五个提示 token 和三个单 token 解码步骤。观察第 0、2 层原生 Python 函数的入口、卷积后且激活前、返回时三个位置，不替换模块方法或算子。已有调试器或覆盖率追踪器时拒绝覆盖。观察结束后检查模型权重、logits、生成 token、所有层隐藏状态及缓存摘要与原生参考相同。

* `raw.json` 仅为本随机微型夹具保留逐步 FP32 历史、输入、拼接结果、更新后缓存、卷积和激活，采用小端字节与 Base64。另有状态摘要、源码行、脚本身份、反馈摘要和存储关系，不保存权重值或进程地址。这类激活数据应限本地使用，不能移用到真实请求。
* `report.json` 汇总核对结果。回放不运行模型。它先复核上游证据，再从原始分片重建权重摘要，用 NumPy FP64 逐通道滑窗点积和显式 SiLU 独立检查数值。每个位置的绝对容差为 `1e-6`，相对容差为 `1e-5`。历史与拼接、缓存移动及前后状态摘要逐字节核对。存储关系来自采集时的实测布尔值，回放可核对其一致性，无法重新观测已经释放的内存。

## 解释逻辑代价

固定源码 `modeling_qwen3_next.py` 第 695 行调用第 418 行的原生回退函数。第 428 至 431 行将 4 列历史和 1 列新输入拼为 5 列，把末 4 列写回原缓存，使用宽度 4 的逐通道卷积产生 2 列，仅取最后 1 列做 SiLU。缓存原址更新与新建拼接张量可以同时发生。

在 544 通道、两层各三步的六次调用中，按已核实的输入输出形状计算，卷积逻辑乘加数为 26,112 次，其中 13,056 次对应未进入激活的首列。拼接结果和缓存写回的逻辑字节数分别为 65,280 与 52,224。该统计没有计入读流量、内部缓冲、指令实现或调度开销，不能直接换算内存带宽、算子耗时、端到端加速比或设备收益。观察器本身会增加运行开销，诊断过程不做计时。
