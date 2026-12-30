# 换模前用原始请求检查分词和整批容量

关闭分块预填充时按[完整输入和最重副本](SWITCH_CAPACITY_GUARD.md)检查单步预算。保留全部 357 行及尾部补位，禁用的块长不消耗实验名额。

[原始语料与四档协议](../benchmarks/query_rewrite/README.md) · [预检代码](../scripts/switch_rewrite_preflight.py) · [容量修复搜索](../scripts/switch_rewrite_search.py) · [逐请求回放](SWITCH_REWRITE_METRICS.md)

## 何时停止

缺少分词器、原始格式无法无损编码或权重身份不符时，记录需补的制品。缺少任一批宽、任一臂显存或上下文不足、补位压垮调度时，先处理配置，再决定是否申请卡时。任何命令都不会切换设备或启动模型服务。通过预检后仍须单独取得设备授权、核对运行环境及正确性。

| 已有材料 | 可做的事 | 仍然缺少 |
|---|---|---|
| 仅新旧配置 | `joint plan` 继续检查架构、复用和接口，`fixed_batch_benchmark.encodings.status` 返回 `needs_checkpoint_pair` | 生产分词器、权重与实测 |
| 本地配置和分词器 | `joint rewrite tokenize DIR` 逐行核对原文，报告主测和补测的最短、最长和 P95。已冻结三臂身份时可进一步做容量诊断 | 真实权重和布局核对 |
| 完整本地权重和三臂设置 | `preflight --verify-weights` 核对权重和 Tokenizer，复算三臂四档。检查 `engine_inputs_checked` | 授权环境下的真实执行、资源和质量证据 |
| 冻结计划和回执 | 用 `report` 重算预检约束并逐请求核对实收序列和输出 | 独立检查运行方的可信度、客户端和设备证据 |

### 核对 357 个行号背后的输入

同一分词器下，357 个行号对应 335 种原文。预检时先逐字节解码还原，再在[容量检查](../scripts/switch_rewrite_capacity.py)中对主测和补测一起[核对映射](../scripts/switch_rewrite_dataset.py)。相同原文的长度和输入 ID 摘要须相同。一个非空输入 ID 序列也只能对应一种原文和一个长度。保留全部重复行，不把补位算作新样本。各分词器分别建表，不能跨词表直接比较 ID。仅有长度的容量估算仍可用于诊断，不可用于正式验收。

在 `2320f8b89` 上，用原文件的 357 个行号和文本摘要构造离线反例。将新分词器的 335 种文本都登记为同一个 32-token 序列，同时按该记录生成模拟计划、逐 Rank 轨迹及回执。旧版显示覆盖 357 行，`rank_steps_checked`、`valid_outputs`、`front_gate` 都为真。模拟数据没有获得真机准入。修复后在创建计划时即拒绝。只把主测的一条序列挪给补测中的另一种文本，同长度和不同长度也均拒绝。输入矛盾时应从受信原件重新分词和准备计划，保留旧失败记录。

离线复核使用两套检查。第一套在仓库默认检查中核对原文件和重复分布。第二套用合成数据重建回执，检验不同分词器和同一分词器下的边界。均无设备操作。

~~~sh
python -B -X utf8 -m unittest discover -s tests -p 'test_switch_rewrite_contract.py'
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_rewrite_prompt_identity_cases.py'
~~~

这项检查只能识别互相矛盾的记录。仍须核对实际生产分词器、权重身份、受信计划和引擎收到的输入，不能从摘要数量推断性能或精度。

## 准备文件

在完整克隆根目录执行。以下路径指向本机受信目录。保留初始计划和预检输出两个版本，使用新的输出文件名。

~~~sh
python -B -X utf8 scripts/switch_loop.py joint rewrite inspect
python -B -X utf8 scripts/switch_loop.py joint rewrite tokenize NEW_DIR
python -B -X utf8 scripts/switch_loop.py joint rewrite tokenize OLD_DIR
python -B -X utf8 scripts/switch_loop.py joint rewrite plan --arms arms.json --out plan.json --max-tokens 512
python -B -X utf8 scripts/switch_loop.py joint rewrite preflight plan.json --profiles profiles.json --new NEW_DIR --old OLD_DIR --verify-weights --out checked.json
~~~

`arms.json` 由三臂实际制品和运行时身份构成。使用 [checkpoint 清单](SWITCH_CHECKPOINT.md) 的 `weights_sha256` 和 `tokenizer_bundle_sha256`，分别作为每臂的 `model_sha256`、`tokenizer_sha256`。保留实际运行时摘要、硬件摘要和卡数。目录仅有配置和分词器时去掉 `--verify-weights`，只做预估。不要为了通过检查提供假的制品身份。

`profiles.json` 的 `new` 和 `old` 分别是两套 [switch-space/v1](SWITCH_SPACE.md) 对象。`configs` 的三个键是实际设置。可从现有规划文件生成，示例中 Python 变量均来自各自真实配置。

~~~python
profiles = {
    "new": new_case,
    "old": old_case,
    "configs": {
        "new_native": new_native_config,
        "new_optimized": new_optimized_config,
        "old_best": old_best_config,
    },
}
~~~

- 复核模型架构、配置摘要、权重索引、参数量、精度、上下文上限、运行框架、硬件和可行域限制。预检从明确的本地配置补齐未声明的层序和视觉塔。两个模型的硬件描述须一致。若有辅助分支，复用[已审布局参考](SWITCH_AUXILIARY.md)，把 `auxiliary_layouts` 放在 profiles 顶层。`source` 对应旧模型，`target` 对应新模型。
- 保留每个案例的 `baseline` 限制和合法工作负载结构。固定文本检查会用真实编码结果、输出上限和协议批宽重算负载。独立保留到达流、视觉请求和显式草稿历史，不要套入固定文本案例。
- 每臂设置含 `switch_space.AXES` 的 14 项。可另加布尔 `chunked_prefill`，缺省继承该模型案例的设置，均未给出时按启用处理。不同臂可以单独开关。实际生效的 14 项和分块开关由 [激活回调](SWITCH_REWRITE_CAPTURE.md)独立读取并计算摘要，不能照抄计划值。运行时摘要还须覆盖引擎、插件等未列入 14 项的设置。
- 保存的 `checked.json` 含逐行编码摘要、原始案例、容量决策以及按需生成的权重清单。文件可能包含内部模型信息，留在仓外。不要往配置里写账号、密钥、原始提示或服务凭据。完整预检前核对本地目录稳定，所有大文件散列都在性能计时外完成。

## 怎样读结果

检查每臂每档的 `longest`、`peak_step_tokens`、`hbm_headroom_gib` 及 `reasons`。最长输入可能出现在最后 37 行。补位也消耗调度资源。具体估计见[容量模型](SWITCH_REWRITE_CAPACITY.md)。采用均衡分流、整批每步按声明的块大小推进的假设。预算不足时，有的后端能延迟部分请求，仍需作为不同调度方案测量，不能直接宣称整批按预期执行。

`configuration_review` 在各臂自己的 `space` 与 `max_trials` 范围搜索。按改变的配置项数从少到多枚举，当前值可以不变。保持卡数、请求顺序、固定批宽、生成上限、Graph、GDN、MTP 和分块开关。先用现有显存与拓扑估计剔除不可行布局，然后复核全部主测及补测组。没有预先通过的基线也能搜索修复方案。此前的预测和两步前瞻仍负责性能选点。

| 状态 | 操作 |
|---|---|
| `keep_configuration` | 当前配置通过容量检查，继续看权重与布局缺口 |
| `review_configuration` | 找到最少改动项数的一个可行候选，复核建议及余量，更新运行时身份后重新准备三臂计划 |
| `budget_exhausted` | 达到离线候选数限制，仍有未检查组合 |
| `no_feasible_configuration_in_domains` | 已检查允许变动的各项及组合，当前范围未找到可行修复 |

建议只针对容量。它不会改动正在使用的配置，也不代表吞吐最优。变更对照时重新冻结并配对计时。没有显存估计时保持空值，不记为 0。预检通过不能证明卡上实际可用显存、引擎调度或权重已挂载。

## 本轮复核和失败边界

1. 用原始 357 行复现了所有请求都自报一个输入 token 仍然能进入跨代对比的问题。采集和回放现要求检查两端真实分词，并按请求核对引擎实收输入 ID 摘要及长度。测试中移除预检、等长换 ID 或少一个 token 都会失败。同一提示重复行之间的不同输出、生成到上限却标为自然停止也会阻止放行。
2. 使用[本地测试词表](SWITCH_REWRITE_TOKENIZER.md)和两套极小生成权重走完本地预检。主测最长 15,301，尾部最长 15,324，后者在第 353 行。预留 512 个生成位置，最大上下文 15,360 时最坏短缺 476。按分块 1,024、单副本、每步预算 8,064，Batch 8 与 16 首步分别超出 128 和 8,320。只允许调整上下文和调度预算到 16,384 时，第三次检查找到两项同时更改的可行方案，剩余 548 个上下文位置，首步预算最小余量为零。这些数字仅属于测试用字节词表，禁止套给生产 Qwen。
3. 单独用[极小随机 Qwen3](SWITCH_REWRITE_CPU.md)核对流式事件和 KV 状态，使用 81 条合成短提示。该诊断不能代替实际业务请求。生产 checkpoint、授权引擎和质量评测仍需独立验收。

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_*.py' -k switch_query_rewrite -k switch_rewrite
python -B -X utf8 scripts/switch_rewrite_cpu.py
~~~

旧版未绑定输入 ID 的引擎回执仅可在原提交回放，不允许补写字段充当新证据。复核时另行比对原始计划摘要与执行方记录。修改计划并同步改写回执无法仅靠自报摘要可靠识别。
