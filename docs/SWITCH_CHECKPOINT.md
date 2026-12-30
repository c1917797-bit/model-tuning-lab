# 换模前核对权重和分词器

若要从两个目录直接运行离线检查、精度比较、性能对照和反馈，使用[双模型一条命令](SWITCH_PAIR_RUN.md)。以下入口用于只生成待审清单或复核单端制品。

[审计结论](SWITCH_READINESS.md) · [准入代码](../scripts/switch_checkpoint.py) · [分片读取](SWITCH_WEIGHTS.md) · [逐层状态](SWITCH_STATE.md)

混合模型另见 [Qwen3 到 Qwen3Next 的 CPU 接入与回放](SWITCH_HYBRID.md)和[张量布局范围](SWITCH_HYBRID_LAYOUT.md)。

若声明 MTP 或视觉分支，先按[辅助分支检查](SWITCH_AUXILIARY.md)准备独立布局参考。两端都需核对。缺失整支时可能没有任何未核验的物理张量，仍会停在 `review_checkpoint`。

## 两个模型一起准备

用[双模型入口](../scripts/switch_pair_intake.py)一次扫描两个本地目录。它只读本地文件，不导入模型目录中的代码，也不会生成算子、启动推理或批准上线。清单放在模型目录和工作树之外。指定 `--out` 时只创建新文件，已有文件保持不变。

~~~sh
python -B -X utf8 scripts/switch_pair_intake.py OLD_CONFIG.json NEW_CONFIG.json
python -B -X utf8 scripts/switch_pair_intake.py OLD_DIR NEW_DIR
python -B -X utf8 scripts/switch_pair_intake.py OLD_DIR NEW_DIR --source-id OLD_NAME OLD_REVISION --target-id NEW_NAME NEW_REVISION --out ../pair-review.json
~~~

按材料选择其中一条。每次都先核对[指定的 357 行原文](../benchmarks/query_rewrite/README.md)，生成固定 Batch 1、5、8、16 的空验收表。新模型原生与新优化版、老模型最优与新优化版要独立测量。预检时八项均为未测，不能据此签发质量或速度结论。

| 现有材料 | 可得到的结果 | 仍需核验 |
|---|---|---|
| 两个配置文件 | `need_checkpoints`，报告组件签名变化、删除和两端的辅助分支要求 | 完整权重、分词器和版本来源。组件签名相同只说明值得检查复用 |
| 两个完整目录 | `need_identities`，检查权重内容、关键形状、分词器和辅助分支，比较权重内容是否相同 | 从独立发布记录核实名称和修订版本 |
| 目录及两个身份声明 | `draft.case` 中含两端清单摘要和目标模型字段，`draft.catalog` 中含两个配置摘要与配对摘要 | 优先处理布局缺口和分词器变化。即使检查通过，仍需独立确认来源与实现清单 |

不能把旧目录和新配置文件混用。目录内缺少材料或分片损坏时直接失败，不会自动降为配置比较。名称和版本是调用者的声明，`reviewed` 与 `release_identity_verified` 固定为假。

**如何进入联合流程** 在独立复核材料后，将草稿的 `case.checkpoints` 和 `case.model` 对应字段放入工单，按实际情况另填框架、硬件约束、工作负载和目标。将 `draft.catalog` 的三个摘要与独立审核的实现目录逐项核对。不要沿用旧模型的批准状态。运行 [joint plan](SWITCH_JOINT.md) 时传入原始双目录，仍会重新核对文件和选择最小代价的可用方案。已有审核材料时可直接使用联合入口，避免重复扫描大型权重。缺少框架绑定时先查上游支持，只有确认实现缺口才进入算子开发。

[回归用例](../tests/switch_extras/switch_pair_intake_cases.py)覆盖完整权重、切换分词器、缺失身份、分片损坏及改名冒认的边界。以下保留单端清单命令供复查。

## 复现一次完整的 CPU 检查

在仓库根使用已有 CPU 测试环境。小模型演示另需本机的 Transformers、tokenizers 和 safetensors。使用新的私有输出目录，不下载模型。

~~~sh
python -B -X utf8 scripts/switch_qwen_cpu.py --out ../tiny-check
python -B -X utf8 scripts/switch_qwen_cpu.py --replay ../tiny-check
python -B -X utf8 scripts/switch_checkpoint.py ../tiny-check/target --name tiny-random-qwen3-cpu --revision fixture-1
python -B -X utf8 scripts/switch_loop.py joint plan ../tiny-check/case.json --source-config ../tiny-check/source --target-config ../tiny-check/target --implementations ../tiny-check/implementations.json --out ../tiny-route
python -B -X utf8 scripts/switch_loop.py joint plan ../tiny-check/case.json --source-config ../tiny-check/source --target-config ../tiny-check/target --implementations ../tiny-check/implementations.json --replay ../tiny-route
~~~

同一组随机权重，两份配置仅模拟框架版本差异。预期分流为 `review_integration`，上游接口仍需独立审核。不要在工作树内保存权重、源码快照和运行回执。无需可选模型依赖也可运行[二进制文件与 CLI 反例](../tests/switch_extras/switch_checkpoint_cases.py)。

## 真实制品如何接入

1. 在可信、稳定、无链接的本地目录中保留配置、分词器和分片。对每端用 `switch_checkpoint.py DIRECTORY --name NAME --revision REVISION` 生成 `manifest` 与 `pin`。名字和版本需从可核验的发布记录取得。哈希只能检测冻结后的内容变化。将待查文件自行生成的摘要当作可信来源有冒认风险。
2. 审核两份清单及来源后，将两端的 `pin` 分别放入 `case.checkpoints.source` 和 `case.checkpoints.target`。用 `switch_trial.digest(case["checkpoints"])` 冻结到实现目录的 `checkpoints_sha256`。两份原始配置摘要仍要分别绑定到实现目录。未审来源不得据此宣称某代模型已核实。
3. 目标 `model` 按清单填写 `name`、`revision`、`config_sha256`、`weight_index_sha256`、`parameter_count`、`max_position_embeddings`、`dtype`。架构和结构按 `switch_arch.inspect_config` 的 `model_type` 和 `features` 填写。分片索引按原始字节计算。单文件无索引时用 `digest(["standalone", shards_sha256])` 作内部标识。计数基于存储元素，对声明绑定且相同的词嵌入与输出头去重。额外缓冲区可能影响参数估算。
4. 将目录直接交给上面的 `joint plan`。执行和回放都会重新读取两端文件。提供冻结摘要后，改为单独的配置文件、删除目录参数、更换同名分片、篡改模板或使用不同的逐层权重摘要均不可通过。只用配置文件和无制品摘要的旧清单可重放旧决策，标记为 `config_only`。该路径无法进入带换模绑定的联合服务调优。
5. 分词器包有变化时停在 `review_tokenizer`。按目标版本重做每个工况的样本和答案核验，将按工况顺序的参考摘要列表写入已审实现目录的 `target_references`，再重建工单与基线。外部策略的 `references` 必须一致。审核者需核实答案来源，工具不能从摘要判定答案正确。策略和经验记录同时区分实际权重与分词器，避免在词表变化后沿用旧模型的经验。

## 校验范围

- 全量读取 [Safetensors](../scripts/switch_weight_files.py) 内容，不导入模型目录代码。索引检查和分片内容检查分开。校验 Qwen 稠密文本词嵌入、输出、归一化、前馈、全注意力投影形状及类型，考虑门控 Q 投影。可识别部分混合模型的线性注意力 QKV、Z 及输出布局。缺少显式输出头的绑定模型按逻辑别名构造状态摘要。
- 要求 `tokenizer.json` 有 token 到 ID 的词表，还需 `tokenizer_config.json`。核对扩展词表、BOS、EOS、PAD、UNK 及嵌入上界，允许词表填充。可选生成配置、模板、特殊词和词表文件均按字节绑定。未知的相关旁文件需要单独审核。摘要一致无法证明模板渲染、分词行为或生成质量一致。
- 支持限定的 Qwen3Next 路由与共享专家、普通 MLP、混合递归层和 Qwen3.5 稠密文本分离投影。其他 MoE、量化、远端自定义加载和特殊存储布局需另建规则。额外张量仍会被全量校验内容，未核验形状的数量单列为 `unverified_layout_tensors`，联合换模入口会阻止带剩余布局的服务调优。视觉、MTP 和真实权重的数值质量依然需要专门验收。对旧投影及引擎计划参阅[双侧分片摘要](SWITCH_WEIGHTS.md)。
