# Qwen3.6 27B → Qwen3.8 27B 离线换模

有完整权重时，先用[自动 CPU 换模](SWITCH_PAIR_AUTO.md)执行三组文本推理和性能诊断。下文的 `large_offline` 接口用于计划、工单和审阅独立服务证据。两条路径的结论分开保存。

在仓库根执行。两个路径依次指向旧、新模型的本地目录，也可以都指向配置文件。输出目录应在模型和 Git 工作树之外。无需网络、NPU、模型自带代码或在内存中创建 27B 模型。

~~~sh
python -B -X utf8 scripts/switch_pair_run.py OLD NEW --out ../pair-private
~~~

[入口](../scripts/switch_pair_run.py)遇到 `qwen3_5`、仅有元数据的目录、超出微型 CPU 加载器范围的已支持检查点或显式 `--large`，都会进入 [large_offline](../scripts/switch_large_pair.py)。500 万参数只限制微型前向。大模型入口做接入、调优计划和原始证据回放。它不会启动服务、采新时钟或下发任务。

## 输入逐步补齐

| 已有材料 | 此次能完成的工作 | 仍须确认 |
|---|---|---|
| 两个配置文件 | 比较组件签名，按层序展开权重，估算缓存和容量，生成固定批配对日程 | 模型来源、分片和词表 |
| 两个目录都没有权重 | 额外核对可选的 `model.safetensors.index.json`、实际键集合、分片名、声明总字节和本地词表 | 索引只有名称，不能证明形状和内容 |
| 两套完整本地目录 | [逐块读取](../scripts/switch_weight_files.py) Safetensors，单块 1 MiB。核验分片、偏移、形状、精度、词表和辅助分支，计算内容摘要。给 `--source-id NAME REV --target-id NAME REV` 可填充 `intake.draft` | 独立版本凭据、辅助布局、控制组和实现审核 |
| 已审工单、实现目录和集成原件 | [最小代价覆盖及准入](../scripts/switch_transition.py)，同一次成功准入共享内存里的清单，每端扫描一次。对照正式配置、基线及必要的目标参考 | Profiling、实际三臂运行身份与原始执行记录 |
| 本地实验原件及独立摘要 | 重算联合选点、四档性能、三臂质量及失败反馈 | 物理来源、部署审批、真实服务验收 |

存在分片时必须能核验两套完整目录。部分传输、缺失分片或改名不能作为完整输入。当前支持范围由[检查点布局](SWITCH_CHECKPOINT.md)与[辅助分支](SWITCH_AUXILIARY.md)决定，其他架构和量化格式仍可能需要新的适配。

只有两份原配置的 SHA-256 同时匹配[已存的配置级目录](../configs/switch_qwen36_qwen38.json)，才自动回放该配置的覆盖及[历史正反例](../scripts/switch_reviewed_history.py)。工时来自过往评估，历史权重索引不能证明本次输入。复用 KV 等组件，先检查模型和图接口。历史单层 K/V 切分失败要保留。不会据此重写算子或预判收益。

[布局核对](../scripts/switch_large_layout.py)区分 48 层线性注意力和 16 层全注意力，按候选 MTP 和视觉布局分别估算。遇到共享 BOS/EOS 时，[兼容分词](../scripts/switch_large_tokens.py)仍要求原始词表检查通过、明确的生成停止集合、关闭自动特殊符号、ChatML 位置逐一相符和原文往返一致。将结果里的 `stop_contract` 原样绑定到对应运行臂。冲突的元数据或缺失的终止凭据必须复核，不能靠修改原配置放行。

[容量筛选](../scripts/switch_large_search.py)默认沿用[历史负载模板](../configs/switch_joint.json)和硬件假设。使用布局和实际库存中较保守的权重上界，计入复制的视觉与 MTP 权重和可能的 FP32 增量。未验证的 MTP、图、GDN、前缀缓存开关关闭。目标词表可用后，按 357 条原文的实际长度、四档主批和补批检查分片负载、上下文与 token 预算。预估不等于峰值测量。候选按容量筛选，没有实测排序时不选赢家。

## 接回原来的联合优化和评测

~~~sh
python -B -X utf8 scripts/switch_pair_run.py OLD NEW --out ../pair-private --case CASE.json --implementations CATALOG.json --integration INTEGRATION.json
python -B -X utf8 scripts/switch_pair_run.py OLD NEW --out ../pair-private --case CASE.json --implementations CATALOG.json --integration INTEGRATION.json --evidence ENGINE.json --evidence-sha256 FILE_SHA256
~~~

纯复用方案省略 `--integration`。需要改接口时使用 `transition.integration_request` 对应的实际集成凭据。新增本地运行时逻辑继续走 [Monkeypatch](../.agents/skills/runtime-monkeypatch-delivery/SKILL.md) 的激活、精度、性能和回退验收。本入口不会安装补丁。仅当画像和源码定位指向算子时才走[原有算子生成与验证路径](SWITCH_JOINT.md)。

私有记录位于 `OUT/CONTEXT_SHA256/序号.json`。从 `record.facts.rehearsal.template` 取 [ENGINE.json](../scripts/switch_large_evidence.py) 骨架。空值需要真实凭据，不能填占位摘要。摘要为独立留存的文件原始字节 SHA-256。文件里的本地路径相对当前工作目录解析。下列材料分阶段提交，每次都保留对应的原件。

1. **选下一组实验。** 可以先仅提供 `{"schema":"switch-large-evidence/v1","tuning":{"profile_dir":"LOCAL_PROFILE"}}`。可选 `events`、`model` 指向事件及源码，`policy` 是冻结的离线策略，`receipts` 是依次执行的联合筛选原件。传入有效筛选结果后，`after` 和可选 `after_events` 支持复查瓶颈变化。[选点器](../scripts/switch_large_rank.py)复用已有特征、迁移估计、贝叶斯更新和前瞻。独立 CSV 或合成轨迹仅供诊断。若与正式计划一起提交，必须有非合成筛选记录，最后一组处理参数须与优化臂一致。
2. **固定三臂。** 以同一 schema 提供 `arms` 和 `profiles`。填好硬件、卡数、运行时、模型与词表绑定。后者包含已审的 `new` 工单、同硬件的 `old` 工单、`configs` 和适用时的 `auxiliary_layouts`。配置键是 `new_native`、`new_optimized`、`old_best`。两条控制臂等于各自工单的 baseline。旧版是否最优需由外部基线证据证明。返回 `record.facts.plan`，供原有[离线采集器](SWITCH_REWRITE_CAPTURE.md)使用。未授权时到此停止。
3. **复算性能。** 增加顶层 `receipts` 数组，先给新原生与新优化的主测、补测，再给旧最优与重新运行的新优化的主测、补测。允许两段或四段。另交 `accounting` 原始[任务清单和封账记录](SWITCH_REWRITE_TASK.md)。复核每个 rank 的调度步和输出。每个 Batch 1、5、8、16 单独用前 320 行计时，后 37 行补齐覆盖，分别补 0、3、3、11 行。预热 1 轮，正式 3 轮，默认最多生成 512 个 token。两组对照的每档请求吞吐中位数和合并值均须严格改善，首字、逐 token 和端到端延迟等可比指标不得退化。打平、缺测和不稳定均无胜者。
4. **复算精度。** 357 条原文答案为空，不作质量标签。四段性能记录有效后，先附 `freeze_quality`，包含[质量规格](SWITCH_REWRITE_QUALITY.md) `spec`、数据路径映射 `paths` 和可选敏感类别数组 `sensitive_categories`，默认含 `sensitive`。保存 `quality_contract` 和独立的 `quality_contract_sha256`。再用 `quality` 替换冻结请求，提供 `contract`、`contract_sha256`、`paths`、`execution`。依次复核新原生、新优化、旧最优各自的 GSM8K、LongBench-v2 和有标签业务集三轮原始答案。区分新原生相对旧版的变化与优化引入的损失。最终候选对两个基线都必须过门槛，敏感分组单独检查。跨词表证据不足时保留复核状态。
5. **经验回流。** 复用私有输出目录。每次重算当前证据，核对既有摘要链和历次决策。相同输入连续提交保持幂等。失败配置在同一模型、词表、工单、数据与代码上下文中从可用集合剔除，命中下一次选点时暂停该建议。成功只列为待审，不自动训练、推广或部署。附 `--replay RECEIPT_SHA256` 和同样的原始输入复核指定记录。摘要与本地历史无法独立证明采集来源，应异地留存可信摘要。

[端到端测试](../tests/switch_extras/switch_large_pair_cases.py)使用本地构造的文件检查路由、清单复用、错误身份和失败反馈。运行全部大模型专项可用以下命令。

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p "switch_large_*cases.py"
~~~
