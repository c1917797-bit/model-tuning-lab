# 混合注意力检查覆盖哪些权重

[检查点清单](SWITCH_CHECKPOINT.md)在[读取分片](SWITCH_WEIGHTS.md)时校验字节和偏移，再按 [Qwen 层布局](../scripts/switch_hybrid_layout.py)核对文本权重。检查器本身不加载模型代码。

## 两类验证证据

- **Qwen3Next** 使用本地 Transformers 4.57.6 的 `Qwen3NextForCausalLM` 创建随机 CPU 权重并写出真实 Safetensors。三层依次为线性注意力、全注意力、线性注意力。第 0 层使用普通 MLP，另两层各有 4 个路由专家和 1 个共享专家，每个 token 选择 2 个路由专家。测试核对了 45,136 个参数、66 个张量，未核实张量数为 0。存储摘要与 [state_dict 摘要](../scripts/switch_state_capture.py)一致。
- **Qwen3.5 稠密文本** 使用独立构造的二进制形状样本，覆盖 `qwen3_5_text` 及 `qwen3_5` 包装下的分离投影。双层样本检查 28 个文本张量。另加的视觉和 MTP 张量仍计入 `unverified_layout_tensors`。这项测试没有运行 Qwen3.5 模型或验证任何正式权重。

## 线性注意力

记隐藏宽度为 `H`，键投影总宽度为 `K = linear_num_key_heads × linear_key_head_dim`，值投影总宽度为 `V = linear_num_value_heads × linear_value_head_dim`。`N` 表示值头数，`C = 2K + V`。值头数须为键头数的正整数倍。

| 层内参数 | Qwen3Next | Qwen3.5 稠密文本 |
|---|---|---|
| 输入投影 | `in_proj_qkvz.weight` 为 `[C + V, H]` | `in_proj_qkv.weight` 为 `[C, H]`，`in_proj_z.weight` 为 `[V, H]` |
| 两个逐头系数 | `in_proj_ba.weight` 为 `[2N, H]` | `in_proj_b.weight`、`in_proj_a.weight` 各为 `[N, H]` |
| 深度卷积 | `[C, 1, linear_conv_kernel_dim]` | 同左 |
| `A_log` 与 `dt_bias` | 各为 `[N]`，没有 `.weight` 后缀 | 同左 |
| `norm.weight` | `[linear_value_head_dim]` | 同左 |
| `out_proj.weight` | `[H, V]` | 同左 |

文本权重沿用词嵌入的 BF16、FP16 或 FP32 类型。仅 `A_log` 和 `dt_bias` 可在低精度权重中单独以 FP32 保存。这里校验的是存储参数。运行中的卷积及递归缓存仍需[逐层对照](SWITCH_STATE.md)。

## 全注意力、路由和边界

Qwen3Next 的 Q 投影固定包含输出门控，行数为 `2 × num_attention_heads × head_dim`。Qwen3.5 稠密布局默认启用门控，显式 `attn_output_gate` 决定实际宽度。K、V 由键值头数决定。输出投影输入宽度只计注意力头，Q 与 K 的归一化向量长度均为 `head_dim`。启用 `attention_bias` 后逐项核对四个投影的偏置。

Qwen3Next 第 `i` 层仅在 `i` 不属于 `mlp_only_layers` 且 `(i + 1) % decoder_sparse_step == 0` 时使用专家。检查路由器、共享专家门控、所有编号专家和共享专家的三项投影，分别采用 `moe_intermediate_size` 与 `shared_expert_intermediate_size`。普通 MLP 使用 `intermediate_size`。

遇到未支持的量化、其他专家架构、打包权重、未声明的文本层参数或包装配置冲突时停止。物理清单只计实际存储张量，绑定词嵌入时按逻辑别名核对输出头摘要。视觉、MTP 等额外张量仍会被全量散列，并按[辅助分支约定](SWITCH_AUXILIARY.md)分别检查声明、形状、处理器和来源。未核实计数只涵盖文件里实际出现的张量，零计数不能证明未提供的分支可运行，也不代表服务验收。

## 本地复核

在仓库根执行以下命令。真实 CPU 样本要求已安装 PyTorch、Safetensors 和 Transformers 4.57.6。缺少对应依赖时该项会标为跳过，其他合成反例仍独立运行。

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_hybrid_layout_cases.py' -v
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_checkpoint_cases.py' -v
~~~
