# Qwen3-VL 视觉参数布局参考

[形状函数](../scripts/switch_vision_layout.py)依据本机 Transformers 4.57.6 的 `Qwen3VLVisionModel` 实现。它只生成该实现的存储参考，不加载模型、权重、处理器或外部代码。Qwen3.5 及其他版本即使形状相同，仍需要各自独立的来源、配置、权重和输入契约证据。此参考不证明 MTP 权重布局、模型质量或设备表现。

## 调用与审核边界

`expected(vision, hidden)` 接收已解析的 `vision_config` 字典和文本模型隐藏维度，返回不含 `model.visual.` 前缀的完整参数名到形状列表的映射。缺少显式几何字段、非正整数、布尔值混作整数、尺寸溢出、冲突的布局选项或已知压缩配置都会触发 `ValueError`。函数没有校验族名、实现身份、文件字节或参数精度。接入方应先绑定该布局版本，再逐项核对名称全集、维度、精度与来源，不能仅按张量数认定兼容。

下表中 `D=depth`、`H=hidden_size`、`F=intermediate_size`、`C=in_channels`、`P=patch_size`、`T=temporal_patch_size`、`N=num_position_embeddings`、`M=H×spatial_merge_size²`，`O=out_hidden_size` 必须等于 `hidden`。

| 名称 | weight | bias |
|---|---|---|
| patch_embed.proj | [H,C,T,P,P] | [H] |
| pos_embed | [N,H] | 无 |
| blocks.i.norm1、norm2 | [H] | [H] |
| blocks.i.attn.qkv | [3H,H] | [3H] |
| blocks.i.attn.proj | [H,H] | [H] |
| blocks.i.mlp.linear_fc1 | [F,H] | [F] |
| blocks.i.mlp.linear_fc2 | [H,F] | [H] |
| merger.norm | [H] | [H] |
| deepstack_merger_list.j.norm | [M] | [M] |
| 两种合并器的 linear_fc1 | [M,M] | [M] |
| 两种合并器的 linear_fc2 | [O,M] | [O] |

主合并器先归一化再拼接，DeepStack 先拼接再归一化。必须显式提供 `deepstack_visual_indexes`，无深层输出时为 `[]`。本参考接受严格递增且落在 `[0,D)` 的层号。存储名中的 `j` 从零顺序计数，与绝对层号分开。若选中 K 层，共有 `9 + 12D + 6K` 个张量。深度上限为 4096，每个头的宽度 `H/num_heads` 必须是 4 的倍数，位置表行数须为完全平方数。

位置表边长和实际输入网格是不同的量。实际图像或视频网格在合并前还需核对空间维度整除关系、分块顺序、归一化与视觉 token 计数。不能从模型默认值补齐处理器参数。例如本地 `auto/image_processing_auto.py` 第 161 行把 Qwen3-VL 映射到 Qwen2-VL 图像处理器，其慢速实现的默认分块边长为 14，而 Qwen3-VL 视觉配置默认值为 16。独立的 tokenizer、图像及视频预处理配置仍需核验。

## 可复现的 CPU 对照

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_vision_layout_cases.py' -v
~~~

[测试](../tests/switch_extras/switch_vision_layout_cases.py)包含三个纯形状用例和一个可选的本地模型对照。缺少对应依赖或版本时跳过模型对照。运行前核验以下已安装文件的原始字节。

| transformers/models/qwen3_vl/ | SHA-256 |
|---|---|
| modeling_qwen3_vl.py | `dd63ed3b124232735b3dca1bfa28f9d6b0d3f7182afcb75dde8f3e724b2b22da` |
| configuration_qwen3_vl.py | `177fd0a4dc1b08307c08ca72cf26b8d7dc028ab6ab5975bf650fc14ab8132a83` |

本地实测使用 PyTorch 2.8.0+cpu、单线程 FP32、随机种子 7、eager 注意力。配置为 D=2、H=16、F=32、2 个头、C=3、P=T=2、空间合并边长 2、O=24、N=16、DeepStack 选取第 0 层。输入是随机的 `[16,24]` 已分块张量和 `grid_thw=[[1,4,4]]`。主输出和深层输出均为 `[4,24]`。全部 39 个存储项与推导一致，共 16,704 个参数。按键排序、无空白的形状 JSON 摘要为 `20d9332393b7df3449de0cdc8c7108e47f92cb249aba7017da974744635800e8`。

对照另用展平卷积权重做线性投影，并分别复算两类合并器的归一化、线性层和 GELU。它检验了随机小样本的形状与这些局部计算，未验证真实图像、训练权重或完整多模态请求。
