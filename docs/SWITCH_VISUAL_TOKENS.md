# 展开后的视觉输入与临时显存预算

[计数函数](../scripts/switch_visual_tokens.py)接收处理器已经给出的网格。它不读媒体或模型，不推断缩放、采帧、填充、占位符和时间文本。每条工况的 `input_tokens` 应是一个请求最终送入语言模型的长度。调度器与 KV 缓存按此长度计费一次，不能再加一遍视觉位置。

## 混合工况

在 `case.model.vision_config` 提供符合[参考布局](SWITCH_VISION_LAYOUT.md)的完整配置。`out_hidden_size` 必须与 `case.model.structure.hidden_size` 相等。空间合并边长为 2 时，下面这条工况中每个请求有 16 个非视觉位置、4 个图像位置和 12 个视频位置。

~~~json
{
  "input_tokens": 32, "output_tokens": 4, "batch": 2, "weight": 0.5,
  "vision": {
    "text_tokens": 16,
    "items": [
      {"kind": "image", "grid_thw": [1, 4, 4], "tokens": 4},
      {"kind": "video", "grid_thw": [2, 4, 6], "tokens": 12}
    ]
  }
}
~~~

`item_tokens(vision, kind, grid_thw)` 按单项计算，`vision` 参数为模型的 `vision_config`。设处理后网格为 `[t,h,w]`，空间合并边长为 `m`。每项含 `t×h×w` 个分块，合并后为 `t×(h/m)×(w/m)` 个位置。图像要求 `t=1`。尺寸已经按时间与空间分块，不能再次除以 `temporal_patch_size` 或 `patch_size`。返回的 `frames` 为各项处理后时间组数之和，不能据此还原原视频帧数。

`inspect(case)` 对纯文本工况集合返回 `None`。混合时按 `workloads` 原顺序返回列表，文本行是 `None`，视觉行含逐项结果和单请求汇总。纯文本行须省略 `vision`。显式空值、缺项与未知视觉字段都会被拒绝。

- 各项 `tokens` 必须逐项相等，互换图像与视频的位置数即使总和相同也会报错。高和宽必须分别能被 `m` 整除。
- `text_tokens` 包含每个非视觉嵌入位置，包括起止标记、视频时间文本与提示词。它加各项位置数必须等于 `input_tokens`。此处仅检查计数一致性，真实预处理器和 token 序列仍需单独核验。
- 每次接受 1 至 256 条工况，每个视觉请求有 1 至 256 项。网格三维、声明计数与批大小都要求正整数且不超过有符号 32 位上限。单批总分块数也受此上限约束。单批临时显存须能用有符号 64 位字节数表示。超限或格式错误抛出 `ValueError`。模型最大上下文与调度限制由上层检查。

## 临时显存估算

`workspace_bytes` 是按参考 eager 计算安排给出的单请求估算，无法保证覆盖任一后端的实际峰值。`batch_workspace_bytes` 直接乘工况的 `batch`，不按 TP、DP、PP 分摊。跨工况或更大并发需要调度器按实际同时在途的请求另行预算。

记 `P` 为分块总数、`V` 为合并后总位置数、`A` 为最大的单个时间组空间面积 `max(h×w)`。视觉宽度为 `D`、中间层宽度为 `F`、头数为 `H`、投影输出宽度为 `O`，保留 `K` 个 DeepStack 输出。每块的输入元素数 `L=in_channels×temporal_patch_size×patch_size²`。每元素字节数 `b` 取自模型精度，FP16、BF16 为 2，FP32 为 4。

| 单请求 `workspace_parts` | 字节数与假设 |
|---|---|
| packed_pixels | `4PL`，按 FP32 打包输入预留 |
| patch_embeddings | `PDb`，初始视觉投影 |
| rotary | `8P(D/H)`，两份 FP32 旋转位置表 |
| visual_embeddings | `VOb`，主合并器投影 |
| deepstack | `KVOb`，供文本层使用的深层输出 |
| peak_stage | 下面三个工作阶段的最大值 |

`workspace_stage_bytes` 记录三个阶段供复核。依次执行的层复用工作区，预算不再乘层数。

| 阶段 | 字节数与假设 |
|---|---|
| attention | `6PDb + (2b+4)HA²`，QKV、旋转后的 Q 与 K、注意力输出及最大时间组的稠密分数与归一化暂存 |
| mlp | `P(D+2F)b`，残差与激活前后缓冲 |
| merger | `2V(Dm²)b`，空间打包后的宽向量与中间缓冲 |

将视频网格换成 `[1,8,6]` 后，位置和分块总数不变，最大空间面积从 24 增至 48，稠密注意力的二次项变成原来的 4 倍。融合注意力、并行分块、混合精度、设备卸载和内存复用都可能改变峰值。该预算未涵盖权重、语言层激活和 KV、媒体解码、主机预处理、后端额外工作区与分配器碎片。

## 本地 CPU 对照

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_visual_tokens_cases.py' -v
~~~

[测试模块](../tests/switch_extras/switch_visual_tokens_cases.py)中的 `fixture()` 提供上述混合样例。`with_vision(case, row=0)` 深拷贝一份现有规划样例，给指定行添加同样的两个网格，保留原总长度、批大小与权重，并将小视觉塔输出宽度对齐文本模型。该测试辅助函数不重新绑定模型身份，样例仅供本地测试。

本地使用 [Transformers 4.57.6 源码指纹与小模型配置](SWITCH_VISION_LAYOUT.md)和 PyTorch 2.8.0+cpu，FP32 单线程、种子 7。将随机分块张量 `[16,24]` 和 `[48,24]` 分别送入 `Qwen3VLVisionModel`，主输出与第 0 层 DeepStack 输出分别得到 `[4,24]` 和 `[12,24]`。合并运行的两个输出均为 `[16,24]`，分别与分开运行后拼接的结果通过 `torch.testing.assert_close`。该样例的临时显存估算是单请求 55,808 字节、两请求 111,616 字节，没有采集显存实测值。

缺少指定依赖或版本时会跳过 CPU 对照，同版本源码指纹有差异时会失败。此对照只检验参考视觉塔的随机输入与输出行数，不证明处理器行为、真实检查点、其他 Qwen 版本、整模正确性或设备性能。
