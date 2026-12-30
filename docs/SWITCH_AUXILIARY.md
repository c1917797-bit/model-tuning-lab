# 换模型时核对 MTP 与视觉分支

先看[维护者的换模决策](../.agents/skills/ascend-inference-tuning-loop/references/switch-p0.md)。这一步回答的是是否值得继续接入验证。所有检查都只读本地文件，不导入模型目录中的代码，也不会发起设备试验。

## 三种输入能决定什么

| 已有证据 | 处理 | 仍需核查 |
|---|---|---|
| 两个配置和已审实现目录 | [组件签名](SWITCH_SIGNATURE.md)过滤错误复用，按代价求覆盖。`transition.json` 中的 `auxiliary_requirements` 分别列两端适用的参考布局及预计规模。 | `needs_weights` 是配置推导。无法借基线回执替代辅助分支的实际权重与身份。 |
| 两端都有已冻结的完整文件目录 | [内容核对](SWITCH_CHECKPOINT.md)扫描实际张量。分别检查 MTP 层、视觉编码器、图像和视频输入。 | 分支缺失、形状不符、输入不匹配、未知张量、没有独立参考均返回 `review_checkpoint`，不给调优准入摘要。 |
| 两端布局及来源已审 | 继续分词器变更、覆盖、接入工单和基线检查。 | `shape_match` 仅表示存储和规定的静态输入检查通过。运行时缓存、视觉处理、MTP 草稿接受率、质量和设备收益要另验。 |

**反例。** 在 `e18cff913`，两个辅助分支都声明却都没有存储张量时，`unverified_layout_tensors` 为 0，仍可进入 `profile_and_tune` 诊断。新增图像预处理文件也不会使旧冻结记录失效。现在按声明和实际内容双向检查。原始计数仍只统计真实存在的物理张量，整支缺失在 `auxiliary` 中单独标明。任何一个模型的缺失都需处理。

## 本轮复核的范围

本地两份历史配置分别标记为 Qwen3.6-27B 和 Qwen3.8-27B，均为 `qwen3_5` 包装、64 层文本、1 层 MTP、27 层视觉。两端配置在这些字段上一致，仍需要复核版本相关的模型与图接口。下表**仅为参考布局的推导值**，推导阶段未扫描完整预训练权重。后续已[按固定版本扫描分片](SWITCH_ASCEND_ONBOARD.md)，并对照[独立实现的含类型参数表](SWITCH_ASCEND_AUX_REVIEW.md)。缺少 Qwen3、Qwen3.5 和 Qwen4 目标版本的完整本地发布制品。不会从名称、相同尺寸或相同文件索引认定模型版本。

| 假设 | 预计张量数 | 元素数 | 形状字典 SHA256 |
|---|---:|---:|---|
| 共享嵌入、稠密全注意力 MTP | 15 | 424,699,392 | `8b5070eb3416d3a49f3f8dc3db9323e762698d37f84c18cefbab320bbd8f5b01` |
| Qwen3-VL 风格视觉布局，不含 DeepStack | 333 | 460,730,096 | `04ce2a0a8e1164367cd734e43af02debb8444c6b28dcbf7f8d9bc14e3c688d74` |

- [MTP 参考实现](../scripts/switch_auxiliary.py)只描述一种明确的存储约定。先确认共享嵌入且无专用嵌入，按文本宽度 H 核对两个输入归一化向量、形状为 H × 2H 的投影和最终归一化。逐层复用[文本布局](../scripts/switch_hybrid_layout.py)中的全注意力、门控、偏置及三项稠密前馈投影检查。只接受 1 至 256 层和单一前缀。专用嵌入、不同宽度、线性草稿层和其他布局留待审核。初次核对只用独立构造的二进制样本。后续使用同版 vLLM 的声明与 Transformers 全注意力层交叉核对。MTP 实际运行仍待验。
- [视觉参考](SWITCH_VISION_LAYOUT.md)有独立的本地 Qwen3-VL CPU 前向和状态字典对照。这个结果仅适用于所列源码。其他模型需要自己的实现参考，不能因参数形状相似而沿用验收。
- 检查图像、视频以及视觉开始和结束四个 token 的 ID 各不相同且实际在词表中。如分词器明确给出对应字符串或 ID，还要一致。图像与视频处理器都必须给出 `patch_size`、`temporal_patch_size`、`merge_size`，与编码器的空间、时间和合并尺寸相符。单独的 `preprocessor_config.json`、`image_processor_config.json`、`video_preprocessor_config.json` 或 `processor_config.json` 中的嵌套处理器都按文件字节冻结。改变处理器后必须重审凭据。两端发生输入变化还需按工况更新目标参考。
- [独立二进制样本](../tests/switch_extras/switch_auxiliary_cases.py)有 28 个文本、15 个 MTP、21 个视觉张量。通过完整目录、CLI 规划与只读回放。保留缺整支、少一层、维度转置、错误类型、重复前缀、额外张量、预处理冲突及旧摘要反例。构造的输入只能证明检查程序在这些条件下的行为。

## 复核与重放

1. 按[双端文件流程](SWITCH_CHECKPOINT.md)先生成两份清单及 pin。查看 `auxiliary` 的 `status`。重点看 `missing`、`undeclared`、`unsupported`、`ambiguous_prefix`、`layout_mismatch` 和 `input_mismatch`。差异清单分别给出缺失、多余、形状或类型不合项的总数及最多三个例子。
2. 针对 `shape_match`，从独立受信实现导出分支参数名、形状和存储类型，核实实现源码与审阅记录的出处。在原已审实现目录中为每个存在的分支添加 `auxiliary_layouts[side][role]`，两层键分别为 `source` 或 `target`、`mtp` 或 `vision`。未给对应项会提示 `need_independent_reference`。过期或不匹配的证明直接拒绝。只用配置文件时不要传该项。
3. 每项需要 `reviewed=true`、对应 `profile`、完整清单的 `manifest_sha256`、独立参考的 `layout_sha256`、实际实现原件的 `model_source_sha256`、独立审阅材料的 `review_sha256`。布局摘要用 `switch_trial.digest` 计算，输入是去除分支前缀的完整参数名字典，值为 `[维度列表, 存储类型]`，类型取 `BF16`、`F16` 或 `F32`。它包含类型，与上表的纯形状摘要不同。凭据的真实性须在目录审阅时确认，单凭摘要无法认证作者、原件或执行结果。不能把待查权重的摘要当作独立参考。
4. 运行[联合入口](SWITCH_JOINT.md)的 `joint plan`。证据核对与复放用同一版本，历史脚本摘要不匹配时回原提交。完整回放不会复用旧的文件扫描结论。

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_*.py' -k switch_auxiliary_cases -k switch_vision_layout_cases -k switch_aux_signature_cases
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_calibrate_update_cases.py' -v
~~~
