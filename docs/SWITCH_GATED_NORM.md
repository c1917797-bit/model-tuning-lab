# Qwen3Next 的门控 RMSNorm

CPU 接入范围是本地 Transformers 4.57.6 中 `Qwen3NextRMSNormGated.forward`。源码位于 `transformers/models/qwen3_next/modeling_qwen3_next.py`，SHA-256 为 `ce8dd330895e7b589a773e3aa1574f3f6b1749ad052d0b55efc94a0dc8502dd4`。第 770 行在 GDN 中调用该层。归一化和门控位于第 77 至 83 行，热点归属为第 81 行的乘法。可选外部融合类、整个 GDN 递推以及其他源码版本均未覆盖。

## 识别与生成

[静态图](../scripts/switch_graph.py)检查完整源码身份、门控表达式和配置，不导入待分析的模型文件。配置或其 `text_config` 需含 `linear_value_head_dim=128` 和 `rms_norm_eps=1e-6`。两个输入均为 `[rows,128]`，rows 为 1 到 4096 的整数，输入、门与权重同为 FP32 或 BF16。使用与[子图覆盖](SWITCH_GRAPH.md)一致的已审核目录，填入以下内容。

| 字段 | 取值 |
|---|---|
| class_name | `Qwen3NextRMSNormGated` |
| inputs | 例如 `{"hidden_states":[20,128],"gate":[20,128]}` |
| dtype | `float32` 或 `bfloat16` |
| source_sha256、config_sha256 | 对本地源文件和配置按 `switch_graph._read(path)[1]` 计算 |
| options 中的 pattern | `["mul",["rms_norm_weight","$hidden_states"],["silu","$gate"]]` |
| implementation | `rms_norm_gated` |

目录需有审核、证据、以小时计的选项成本和交互项。覆盖选择若命中复用实现，生成列表为空。只有选中的 `mode="new"` 整段匹配才生成任务。联合入口还检查热点、形状、dtype、Rank 覆盖和来源。每种形状有独立的生成任务，可在交付时组合。

~~~sh
python -B scripts/switch_graph.py MODELING.py CATALOG.json --config CONFIG.json
python -B scripts/switch_codegen.py generate TASK.json --out OPERATOR
python -B scripts/switch_codegen.py verify OPERATOR
python -B scripts/switch_patch.py build OPERATOR --binding BINDING.json --out DELIVERY
python -B scripts/switch_patch.py verify DELIVERY --binding BINDING.json
~~~

`TASK.json` 取自上一步的 `generation_tasks` 中唯一匹配项。外部绑定包含同一 `task`、`module="transformers.models.qwen3_next.modeling_qwen3_next"`、`owner="Qwen3NextRMSNormGated"`、`entry="forward"`、`backend="cpu"`、对应 `source_sha256`、独立审核摘要 `review_sha256` 和 `reviewed=true`。缺少官方镜像及实验来源信息时两个静态交付校验器仍会报告未通过，CPU 数值测试不能补齐这些证据。

## 预填充和解码共用一个补丁

将预填充任务放入 `BOTH.json` 的 `task`，解码任务放入同一绑定的 `decode_task`，审核范围需要涵盖这两个任务。两者需要相同的源码、类型和 epsilon，形状和图摘要分别不同。分别生成两份算子后执行以下命令。

~~~sh
python -B scripts/switch_patch.py build PREFILL --decode-dir DECODE --binding BOTH.json --out COMBINED
python -B scripts/switch_patch.py verify COMBINED --binding BOTH.json
~~~

`switch_patch.build(prefill_dir, out, binding=binding, decode_dir=decode_dir)` 在写入前核对两份输入。一个 ZIP 的 `operator/` 和 `decode_operator/` 目录分别存放两份算子，共用启动器、开关和一个方法补丁。每份注册使用任务摘要区分命名空间，第二份注册失败会撤销第一份。校验时仅需绑定和交付目录。以 20×128 和 4×128 为例，启用进程在同一实例上分别调用两种形状，检查非连续门、异常秩回退和退出后原生前向。报告的 `probes.enabled.hits` 应为 `{"20x128":1,"4x128":1}`，回滚事件中 CPU 命中与回退计数应各为 2。单形状模式省略 `decode_task` 和 `--decode-dir`。

## CPU 执行、停用与回退

[生成器](../scripts/switch_gated_norm.py)为实际矩阵形状和类型生成 TorchScript 与可移除的 PyTorch CPU 注册。先用 FP32 `torch.rms_norm` 做无权重归一化，将中间值转换回输入精度后乘权重，再乘 FP32 的 SiLU 门值，最后转回输入类型。独立检查用显式平方、归约与倒平方根计算参考值，覆盖单行、尾块、零值、小值、大值和非连续门，并故意破坏输出确认校验生效。

对于可信且已经加载的 CPU 实例，可用下列接口接管多个形状。调用者提供真实模型和输入。

~~~python
model.eval()
with torch.no_grad(), switch_patch.applied_norm(
    model, [prefill_package, decode_package], enabled=True
) as check:
    output = model(**inputs)
assert check.restored
print(check.hits, check.stats)
~~~

省略 `enabled=True` 时不写实例。启用后只修改模型中符合身份的归一化层实例，退出和异常路径恢复原方法。训练、有梯度、CPU autocast、形状或精度不符、epsilon 不符、非连续隐藏状态、超出范围或非有限输入回到原生计算。门可使用普通正步幅、行间不重叠的非连续视图。测试热调用时应检查各形状命中数和回退数。

版本包 `mst-switch-rms-norm-gated-1.0.0` 沿用单开关 `MST_GATE_PATCH_ENABLE`。默认关闭，显式设为 1 才在新进程中接管已绑定类。可调用 `mst_switch_patch.rollback()` 恢复，设为 0 重启可停用，移除启动器及补丁 PYTHONPATH 后重启可卸载。包校验从受信模板重建并逐字节比对，以独立的关闭、启用和卸载重启进程核对真实类结果、调用事件和源文件身份。

## 可复现反例

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_gated_norm_cases.py' -v
~~~

在本地 CPU、PyTorch 2.8.0+cpu、固定种子 7 的 20×128 随机输入中，先门控再归一化的 FP32 最大偏差约 4.92。BF16 若将中间回转推迟到最后，最大偏差为 0.03125。生成路径与本地 HF 类在该样本上逐元素一致。以上仅验证 CPU 局部数值、调度与恢复。另见[随机小模型的 CPU 对照与复采](SWITCH_HYBRID.md)。未测任务质量或设备表现，生成器拒绝将此 CPU 包作为设备评分输入。
