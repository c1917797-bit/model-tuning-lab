# 定位原生 GDN 内部耗时

[模块级诊断](SWITCH_HYBRID_STUDY.md)将 GDN 和其中的门控归一化分开计时。当 GDN 成为主要耗时组时，可用[原生 GDN 诊断脚本](../scripts/switch_gdn_profile.py)继续区分投影、重排、卷积、分块与逐步递归。该流程只观察已核对的随机小型 Qwen3Next CPU 模型，不启用候选算子，不计算性能收益。

## 采集与回放

使用 [Qwen3 混合模型示例](SWITCH_HYBRID.md)中 `--hybrid --operator-probe` 保存的制品。需要完整的模型、分片、轨迹、算子目录和双形状交付包，保存于受信的本地目录中。归档中的补丁只参与制品复核。下面的输出目录须为新目录。

~~~sh
python -B -X utf8 scripts/switch_gdn_profile.py --probe ../tiny-hybrid --out ../gdn-native
python -B -X utf8 scripts/switch_gdn_profile.py --probe ../tiny-hybrid --replay ../gdn-native
~~~

Python 接口 `run(probe, out=path)` 生成记录，`run(probe, replay=path)` 重算，均返回报告字典。回放会重新审核输入制品、上游源码摘要、采集脚本及留存记录，不运行模型。新采集应另用新目录并单独记录任务日志。

采集复用 [switch_hybrid_study](../scripts/switch_hybrid_study.py) 的来源检查和严格装载。固定本地 Transformers 4.57.6 的 PyTorch CPU 回退路径、单线程 FP32、批量 1、五个输入 token 和三次单 token 解码。一次原生预热通过后采集三轮，再移除观察函数并运行一次原生复核。每轮都要求权重、隐藏态、卷积与递归缓存、KV、logits 和贪心输出摘要与原生参考一致。

## 如何读报告

`raw.json` 包含逐轮状态指纹、每次 GDN 调用及内部事件的起止纳秒和实际张量形状。只在第 0、2 层的实例上临时包装调用，返回原始对象，遇到异常也会尝试恢复。一次完整请求包含 2 个 Prefill 和 6 个 Decode 窗口。三轮合计 6 个 Prefill 和 18 个 Decode 窗口，各自按固定顺序检查七次内部调用。

| 调用 | Prefill | Decode |
|---|---|---|
| `in_proj_qkvz`、`in_proj_ba` | 两个投影 | 两个投影 |
| `fix_query_key_value_ordering` | 拆分与整理头布局 | 同左 |
| 卷积 | `conv1d`，不含随后的裁剪和激活 | `causal_conv1d_update`，包括状态更新与激活 |
| 增量规则 | `chunk_gated_delta_rule` | `recurrent_gated_delta_rule`，读取前一步状态 |
| `norm` | 两个 `[20,128]` 输入 | 两个 `[4,128]` 输入 |
| `out_proj` | 输出投影 | 输出投影 |

`report.json` 按 `profile.prefill` 和 `profile.decode` 汇总。`gdn_ns` 只累计该阶段 GDN 的完整调用窗口，包含内部归一化。`groups` 中各项的 `exclusive_ns` 是互不重叠的直接子调用耗时，`share` 的分母为该阶段 `gdn_ns`。`unattributed_ns` 保留掩码、拼接、门控运算、缓存写入、其他未单列操作和观察开销。它与已记录子调用时间相加应等于 `gdn_ns`。`dominant_tracked` 只表示所记录调用中的最大项，解读时需同时查看 `unattributed_share`。

`source_line` 来自已核对源文件 `Qwen3NextGatedDeltaNet.forward` 中的唯一调用点。独立函数另有 `definition_line`。分块函数的 `source_chunk_size` 从冻结源码的默认参数提取。五个输入 token 按 64 的分块长度推算应补齐 59 个位置，`inferred_padding_tokens` 保存这一推算，不能据此认定相同比例的耗时可消除。

结果固定为 `offline`、`synthetic=true`、`service_evidence=false`、`deployment_permitted=false`。观察会改变执行开销，不能直接比较先前轮次的占比，也不能推断 NPU、长序列或真实服务表现。

## 最小回归

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_gdn_profile_cases.py' -v
~~~

测试使用构造的纳秒值，核对残差与占比、错误分支、缺失和重叠调用、状态漂移、异常恢复及无前向回放。
