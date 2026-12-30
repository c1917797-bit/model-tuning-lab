# 缓存多 token 续接的修复与复核

当单步解码正常、第二次多 token 预填充却开始偏离完整前缀时，先保留原始失败，再检查状态交接。只在已证明的模型、输入形状和运行时上判断能否复用。

## 如何复现

在仓库根目录使用本地 Transformers 4.57.6、PyTorch 2.8.0+cpu 和已检出的 Git 源码。命令使用全新输出路径。模型由固定种子 719 在本地初始化，FP32 单线程，17 个合成 token。不会读取生产权重、下载模型或访问设备。

~~~sh
python -B -X utf8 scripts/switch_prefill_probe.py --out prefill-probe.json
python -B -X utf8 scripts/switch_loop.py prefill-state --probe prefill-probe.json --out prefill-review
python -B -X utf8 scripts/switch_loop.py prefill-state --probe prefill-probe.json --replay prefill-review
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_prefill_*cases.py'
~~~

[原始探针](../scripts/switch_prefill_probe.py)与[复核命令](../scripts/switch_prefill_review.py)分开保存。命令先核对输入版本，在独立原生进程中重新生成完整报告。若结果与原报告不一致，停止构建。输出包含 `review.json` 和 `delivery/`。回放会按记录的 Git 提交核对源码、重建归档字节、复算决策，并在新进程中再次运行。工作进程号允许变化，过程内的身份、事件和包摘要必须相符。观察结果需逐项一致。离线任务耗时单独记录，不代表推理时延。

## 先定位，再选择干预

本例两个线性注意力层位于第 0 和第 2 层，中间为完整注意力。固定版本的原生路径只在单步续接时同时使用两种历史。带缓存的多 token 调用进入普通预填充分支，重建卷积槽且没有向分块递归传入先前状态。因而首块和单步解码都可能通过，下一段连续输入仍会失真。

[独立进程试验](../scripts/switch_prefill_worker.py)对每个 Batch 重新预填充前 8 个 token，在第 9 至 16 个 token 上逐项清零历史作对照。参照值由独立的原生完整前缀计算。每种干预使用新的缓存。所有评估都核对三层输出、四个线性注意力缓存、两个 KV 缓存、logits 和每个位置的首选 token。误差容限 `1e-5` 仅用于该微型 CPU 模型。

| 保留的状态 | 应核对的现象 |
|---|---|
| 两项都清零 | 第二块的 logits 应重现未修复的原生偏差 |
| 仅卷积 | 卷积窗口连续，但递归仍从空状态开始 |
| 仅递归 | 递归有初值，但卷积窗口缺前缀 |
| 两项都保留 | 各层、缓存和 logits 均在容差内，首选 token 一致 |

只有分别保留单项都失败且完整保留通过时，才把两项历史都列为本例所需。任一反例不再成立，复核停止，重新定位差异。不要自行把差异归因于算子性能。

在 [本轮记录](SWITCH_READINESS.md) 中，只保留卷积时第二块的首选 token 全部一致，但最大 logits 偏差约为 0.0102，远超容差。即使逐位置首选 token 一致，也要复核各层与缓存，尤其要测试仍需连续写入多列的第二块。

## 如何选择切分

[选择器](../scripts/switch_prefill_choice.py)只接受完整跑过的切分，核对每个步骤的累计前缀长度、输入形状、误差、首选 token 和整行汇总。固定输入长度为 17，最后 1 个 token 单独执行。对已通过的方案，先最小化模型调用次数，再优先原生。次数只作为离线筛选成本。每个 Batch 1、5、8、16 单独选。

| 单请求每次输入上限 | 选择 | 原生备选 |
|---|---|---|
| 16 | 原生 16＋1，共 2 次 | 同一方案 |
| 8 | 送审 8＋8＋1，共 3 次 | 原生 8 后逐个续接 9 次，共 10 次 |
| 7 | 缺少覆盖该上限的实测切分，继续检查 | 未确认 |

上限 7 的结论只表示本轮证据不足。不能把其他批量的记录、相邻长度或者任意前缀拼接成一次已验证运行。上限按单请求计，不能替代整体调度器的 token 预算、缓存容量和并行约束。

## 补测未覆盖的切分

使用[扩展命令](../scripts/switch_prefill_extend.py)重新执行原始四进程复核，再用不同的合成输入验证每个单请求上限。输入长度仍为 17，使用同一份已核对的插件。原始记录和补测记录独立保留。

~~~sh
python -B -X utf8 scripts/switch_prefill_extend.py --probe prefill-probe.json --review prefill-review --out prefill-extra.json
python -B -X utf8 scripts/switch_prefill_extend.py --probe prefill-probe.json --review prefill-review --replay prefill-extra.json
~~~

对于上限 `k`，前 16 个 token 至少要分 `ceil(16/k)` 次处理，再加最后一次单步。先比较所有已测的原生切分。原生已达到这个下界就直接复用。否则，才对按上限填满各块的候选启用补丁，逐步比较、卸载并复核。若候选失败，选择已验证的原生备选或报告缺口。

第二组输入上，上限 1、15、16 选原生。2 至 14 的候选送审。上限 7 补测了 7＋7＋2＋1，四档都通过逐层核对。原有 7 后逐个续接的原生方案也通过。没有计时，不能据此比较性能。

以上逐层对照只提供正确性证据。下一步用[配对计时与独立分析](SWITCH_PREFILL_TIMING.md)复核每个候选，查看哪些调用较少的切分需要退回原生。两份记录分开保存。

## 交付与回退边界

[交付脚本](../scripts/switch_prefill_delivery.py)复用原有 GDN 源码核验、归档和双重清单校验。单开关 `MST_PREFILL_STATE_ENABLE` 默认关闭。仅当试验进程显式开关为 1，进入这个模型实例的上下文后才生效。包无全局注册，不改框架文件。只接受约定的无掩码 `input_ids`、`past_key_values` 和 `use_cache=True` 调用。自定义掩码、其他模型、其他版本及多线程服务不在范围内。

- [运行时代码](../scripts/switch_prefill_runtime.py)沿用原生投影、深度卷积更新和分块递归。首块和单步解码走原生。多 token 续接将历史传给已有实现，全部层成功后才在调用方缓存发布结果。没有生成新算子。
- 关闭进程必须重现原生结果且没有激活事件。启用进程记录首次原生分流、首次命中和回退。退出上下文后在原模型重跑对照，清理临时安装，再在无插件的新进程复核。回退会恢复原生多 token 续接缺陷，因此实际选择需退回已通过的原生切分。
- 归档状态为 `partial-component`。无官方镜像摘要、生产服务逐进程激活或 NPU 证明，禁止部署。测试中用于拆分两类状态的清零逻辑只存在于试验进程，交付包中没有此选项。
- 固定批量仍使用[原始 357 行业务数据](../benchmarks/query_rewrite/README.md)，四档均保留主测和补测。先配对新原生与新优化，再配对老最优与重新运行的新优化。合成反例不计入这些表，也不计入独立精度、吞吐和时延验收。

[分块与 TP 调用核对](SWITCH_PREFILL_EVIDENCE.md) · [本轮记录](SWITCH_READINESS.md) · [联合优化入口](SWITCH_JOINT.md)
