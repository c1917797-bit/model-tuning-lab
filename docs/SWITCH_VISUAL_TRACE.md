# 逐请求核验视觉输入和特征写入

[验证器](../scripts/switch_visual_trace.py)按 Transformers 4.57.6 的 Qwen3-VL 约定，复核私有记录中从处理后网格、输入位置到主层和 DeepStack 特征的顺序。它先调用[视觉计数器](SWITCH_VISUAL_TOKENS.md)，再检查每个请求。仅按总长度判断会漏掉同长度图像交换、不同帧调换和深层特征写错位置。

验证器只检查记录之间的一致性。**摘要可以人为构造，不能证明服务运行、原始媒体身份、模型质量或设备表现**。调用方须从独立来源冻结模型与处理器身份，逐请求绑定参考输入，并保留私有原始记录以便回放。任何一处绑定缺失时，保留待审状态。

## 私有记录与公开摘要

`verify(case, trace)` 接收已解析的私有 JSON，成功时返回 `switch-visual-summary/v1`，失败抛出 `ValueError`。输入根对象需要下列字段。

| 字段 | 约束 |
|---|---|
| `schema` | `switch-visual-trace/v1` |
| `config_sha256`、`weight_index_sha256` | 分别匹配 `case.model` 同名字段 |
| `vision_config_sha256` | `digest(case.model.vision_config)` |
| `processor` | 处理器描述，`digest(processor)` 必须匹配 `case.model.visual_processor_sha256` |
| `workloads` | 按原工况顺序只列视觉行，每行含 `workload_sha256=digest(w)`、`requests` |

文中的 `digest` 使用仓库的 `switch_trial.digest`。请求数组必须完整覆盖固定批的 `w.batch`，或通过 `switch_traffic.distribution` 核对后的 `traffic[i].concurrency`。纯文本集合无需调用，提交视觉记录会被拒绝。

结果包含 `trace_sha256`、`processor_sha256`、`tokenizer_bundle_sha256`、视觉工况数 `workloads`、请求数 `requests`、全部已核请求累计的 `visual_tokens`，并固定 `service_evidence=false`。另有 `prompts[digest(w)]` 供调用方按下标和参考请求逐一核对。公开汇总应去掉 `prompts`。计划和回执均不需要原始媒体、输入序列或逐行特征。

`prompt_sha256(processor, request)` 对处理器摘要、整段实际 `input_ids`、按顺序的媒体描述计算摘要。描述覆盖网格、媒体与分块字节摘要、视频帧率和采样索引，排除下标、特征、写入位置以及运行时信息。同一个请求在不同执行里可复用这一身份。交换同长媒体或修改普通文字会改变身份，须与另行冻结的参考输入对照。仅靠本次重算无法发现来源和写入记录同时被替换。

## 处理器身份

- `source_sha256` 固定为已核对的 `transformers/models/qwen3_vl/processing_qwen3_vl.py` 原始字节 SHA-256 `efd8d64aaf608aad1ffb3e6d503d6a99e5227d007df95c1d9fa905d998cda4a9`。
- `tokenizer_files` 是分词器与预处理文件名到文件摘要的映射。`special_ids` 依次为根配置和文本配置的特殊 ID 字典，按 [checkpoint 清单](../scripts/switch_checkpoint.py) 的规则保留所有以 `_token_id` 或 `_token_ids` 结尾的字段。若有 `case.checkpoints`，必须满足 `digest([tokenizer_files, special_ids]) == case.checkpoints.target.tokenizer_bundle_sha256`。
- `vocab_size` 给出输入 ID 上界。图像、视频和视觉起止四个特殊 ID 必须在范围内、互异，且各处声明相符。`image_processor` 和 `video_processor` 都含 `patch_size`、`temporal_patch_size`、`merge_size`，逐项对齐视觉塔。
- `timestamp_pieces` 将十进制字符串形式的 ID 映射为**解码后**的 ASCII 片段，保留空格。需独立核对该表与分词器的关系。支持多个片段组成一个时间文本。若一个 token 跨越普通文本与时间文本边界，当前严格路径会拒绝。

## 每个请求的检查

`index` 从零顺序计数，`input_ids` 是去除 padding 后的实际完整序列，`items` 按提示中的顺序排列，`inserted` 来自文本模型实际接收的特征与位置。每项含 `index`、`kind`、`grid_thw`、`media_sha256`、`pixels_sha256`、`features`。前两个摘要分别绑定原始媒体和分块输入字节。网格必须逐项等于工况，不能靠总分块数替代。

1. 图像必须有一对起止标记，中间恰为该项的图像占位数。视频需要额外记录 `fps`、`frames_indices`、`total_num_frames` 和 `sampled_frames`。索引应严格递增且落在原视频帧数以内。只接受明确的正帧率和时间分块、空间合并边长均为 2 的视频配置。
2. 参考实现按两个采样帧为一组，末组落单时重复末帧。用组内首尾帧各自除以帧率再取均值，按 Python 一位小数生成 `<0.2 seconds>` 这类时间文本。每组都必须紧接独立的起止标记与对应数量的视频占位，组间不得夹杂其他 token。检查所有额外、缺失和错序的视觉特殊 ID。
3. 每项 `features` 为主投影和各个深层输出依次排列的数组。每层含 `layer`、`dtype`、`width` 和 `rows`。主投影层号约定为 -1，其他源层号是 `deepstack_visual_indexes` 中的绝对视觉层号。用 `row_hashes(data, dtype, width)` 对转换到目标精度的小端连续行优先字节逐行取 SHA-256。每行宽度须等于文本隐藏维度。
4. `inserted.positions` 为完整序列中的零基视觉位置。`inserted.features` 每层含 `layer` 和 `rows`。主输入层仍为 -1，其后按文本模型第 0、1 等连续层接收的加数记录。按提示顺序逐项拼接源行并逐层比较。相同字节的重复行无法仅凭摘要区分。

## 离线复现

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_visual_trace_cases.py' -v
~~~

[测试模块](../tests/switch_extras/switch_visual_trace_cases.py)的 `trace_for(case)` 会给测试样例写入构造的处理器摘要。仅供集成反例使用，不能拿它替代独立的处理器审核。

本地 CPU 对照使用 PyTorch 2.8.0+cpu、Transformers 4.57.6、单线程 FP32 和种子 7。使用真实 `Qwen3VLProcessor`、`Qwen2VLImageProcessor`、`Qwen3VLVideoProcessor` 及带自建 9 项小词表的 `Qwen2TokenizerFast`，关闭缩放与再次采帧。输入为随机图像 `[3,8,8]` 和视频 `[4,3,8,12]`，帧率 2，帧索引 0 到 3。沿用[小视觉塔](SWITCH_VISION_LAYOUT.md)并选择两个 DeepStack 层，随机文本解码器为两层、隐藏宽度 24、三个注意力头。

视觉塔先算图像再算视频，提示要求视频在前。实际网格分别为 `[1,4,4]` 和 `[2,4,6]`。实际输入 27 个位置中有 16 个视觉位置，`Qwen3VLModel` 输出形状为 `[1,27,24]`。测试从视觉塔和文本入口分别采集行摘要，另逐元素检查两个解码层写入前的状态加上对应视觉加数后，恰等于下一层入口。调换第二层行顺序会触发拒绝。缺少依赖或版本不符时跳过模型测试，同版本源码指纹有差异时失败。此对照使用内存中的随机参数和自建词表，没有验证任何正式模型权重、服务、设备或其他 Qwen 版本。
