# 小型 Qwen3Next 的 CPU 对照与复采

[离线采集脚本](../scripts/switch_hybrid_study.py)比较同一模型的原生执行和临时启用的[门控归一化算子](SWITCH_GATED_NORM.md)。联合报告将结果固定为 `offline`、`synthetic=true` 和 `diagnostic_only`。实测对象是随机权重的小型 CPU 模型，不能用于认定生产模型收益、NPU 性能、服务达标或上线资格。

## 运行

使用已安装的本地 CPU PyTorch、Transformers 4.57.6、Safetensors 及仓库测试依赖。先按[检查点说明](SWITCH_CHECKPOINT.md)准备带两种算子形状的独立制品。如果已有相应目录，直接从第二条命令开始。输出目录须为新目录，放在模型目录和代码仓之外。

~~~sh
python -B -X utf8 scripts/switch_qwen_cpu.py --hybrid --operator-probe --out ../tiny-hybrid
python -B -X utf8 scripts/switch_hybrid_study.py --probe ../tiny-hybrid --out ../tiny-study
python -B -X utf8 scripts/switch_hybrid_study.py --probe ../tiny-hybrid --replay ../tiny-study
~~~

`--replay` 复核输入制品、脚本版本和原始记录，重算报告，不执行模型前向。若要重新测量，请用 `--out` 指向另一个新目录。实际评估按仓库规则独立保留任务日志。计时时应避开其他占用 CPU 的任务。

## 采集顺序

1. 调用 `switch_qwen_cpu.audit` 并对照 `cpu-report.json`、源与目标内容摘要、原生轨迹、算子包、命中和回退证据。校验成功后才从本机已审实现构造模型，严格装载两份目标分片，核对整个 `state_dict` 摘要。固定 FP32、批量 1，PyTorch 算子内和算子间线程数均为 1。
2. 依次运行原生、补丁、恢复原生三次检查。将三层隐藏态、卷积和递归状态、KV 缓存、logits 与贪心输出摘要逐步对照原生基准。每次请求的补丁路径必须命中 `20x128` 两次、`4x128` 六次，回落和设备调用均为零，退出后恢复原始方法。
3. 计时采用六对交错顺序。奇数对先原生后补丁，偶数对反向。各轮在已选路径下先预热一个完整请求，换空缓存后再测一个请求。算子注册、预热、状态散列和卸载都在计时区间外。五个输入 token 固定为 `[7, 99, 51, 6, 12]`。首次前向产生第一个 token，之后复用缓存做三次解码。每次前向包含贪心选择，输出摘要在计时结束后核对。
4. 另做两对正反顺序复采，在独立请求中启用 PyTorch 模块钩子。每步检查 17 个模块调用，共 68 条事件。分组统计 GDN、全注意力、普通 FFN、MoE、门控归一化和普通归一化。MoE 以整个模块计，内部专家不重复计时。GDN 和全注意力的耗时分别扣除嵌套的门控归一化和 Q/K 归一化时间。

## 解读文件

`raw.json` 包含固定协议、三次逐层检查、每个对照臂的预热和实测数据。`stamp_ns` 是同一单调时钟上的起点和四个输出完成时刻。`step_ns` 是第一步及三次后续间隔。`dispatch` 计入该臂的预热和实测，预热命中单独记录。模块事件仅出现在复采请求中。

`report.json` 由原始记录重建。`timing` 只使用未挂诊断钩子的六对实测请求。

| 字段 | 计算方法 |
|---|---|
| `first_token_ms` | 首次前向至贪心输出完成的毫秒数，不含分词、排队和网络 |
| `mean_decode_interval_ms` | 最后三个输出间隔的算术平均值 |
| `output_tokens_per_second` | 4 除以本次完整前向窗口的秒数 |
| `median` | 两条路径分别取六个请求的中位数 |
| `paired_relative_changes` | 每对按补丁值除以原生值再减 1 |
| `median_paired_change` | 六个相对变化的中位数。时延为正表示变慢，吞吐为正表示增加 |

`profile.prefill` 和 `profile.decode` 各自列出两条路径的模块调用量、输入形状分布、独占纳秒数与占该阶段总时间的比例。`unattributed_ns` 保留未被钩子覆盖的耗时。`dominant_changed` 仅描述占时最大的已观察模块组是否变化。钩子本身有开销，不用这部分时长计算吞吐，也不能由占比变化推断因果。

原始记录摘要能检测留存后的变化，无法认证采集者或机器环境。下列测试只使用构造的时钟记录，核对回算、排除预热、嵌套计时、异常数据拒绝及回放不执行模型。

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_hybrid_study_cases.py' -v
~~~
