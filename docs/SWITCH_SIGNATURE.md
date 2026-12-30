# 模型切换时的组件复用检查

[配置分析](../scripts/switch_arch.py)先比较组件签名，再把仍可用的实现交给[最小代价覆盖](../scripts/switch_planner.py)。
对于标为 `reuse` 的候选，只要其中一个组件发生变化，整项就会被排除。
组合实现被排除后，未变化的组件仍可通过目录中的独立候选复用。
缺少覆盖时需要补充经过审阅的实现或拆分候选，不能由此推断必须开发新算子。

## 影响范围

包装层与 `text_config` 的字段分别参与比较。离线检查不假设运行时会优先使用哪一处取值。
字段缺失与显式取值分开处理。下表列出代表性变化，所有行都需要复核 `model` 和 `graph`。

| 配置变化 | 还要复核的组件（存在时） |
|---|---|
| `attn_output_gate`、`output_gate_type`、`partial_rotary_factor`、滑窗设置 | 全注意力、缓存、MTP |
| `num_attention_heads`、`num_key_value_heads`、`head_dim` | 全注意力、缓存、MTP |
| GDN 的键值头数、头维度或 `linear_conv_kernel_dim` | 线性注意力、缓存、MTP |
| `rms_norm_eps`、层序或尚未归类的 `linear_*` 参数 | 两条注意力分支、缓存、MTP |
| 内外层的 `hidden_act` | 前馈、线性注意力及其缓存、MTP |
| `mamba_ssm_dtype` 等递归状态设置 | 线性注意力、缓存、MTP |
| `kv_cache_dtype`、最大位置、缓存开关 | 缓存、MTP |
| `mtp_use_dedicated_embeddings` | MTP |
| 文本前馈宽度或专家路由设置 | 前馈、依赖前馈的 MTP |
| 图像或视频 token ID、视觉投影、合并尺寸、`language_model_only` 开关 | 视觉 |
| 仅改变 `transformers_version` 或增加未知字段 | 由模型与图接口复核，未知字段的组件依赖仍需人工确认 |

仅移动配置位置时，根对象及文本对象中的字符串 `_name_or_path` 不改变组件签名。
原始配置文件的 SHA-256 仍须匹配目录，迁移后的配置需要重新审核。
组件签名只描述配置依赖，不能证明权重、分词器、运行时、精度或服务可用性。
[接入分流](SWITCH_TRANSITION.md)仍需检查实现、基线及相应证据。

外层与内层的 MTP 层数、共享设置、视觉配置和同一视觉 token ID 显式冲突时停止。[差异与反例](../tests/switch_extras/switch_aux_signature_cases.py)覆盖独立复用、缺省和冲突。签名不替代[文件与输入核验](SWITCH_AUXILIARY.md)。

线性注意力的值头数必须是键头数的整数倍。仅对已核实的投影维度和卷积核宽度分开计算依赖。其余共享字段仍保守复核。外层前馈宽度与激活设置也会影响候选筛选。签名不决定同名字段冲突时的优先级，权重核验仍可拒绝配置。

例子见[混合架构反例](../tests/switch_extras/switch_arch_branches_cases.py)。单改线性卷积核宽度 4 到 5，全注意力的投影形状未变。旧版误排除独立的全注意力复用项，最优解估价 4.0 小时。新版选择复用全注意力、适配递归状态和复核接口，合计 2.1 小时。估价来自合成目录，不能用作真实工时或加速结论。后续遇到[算子容量限制](SWITCH_GRAPH.md)仍要保留完整的[四档业务验收](../benchmarks/query_rewrite/README.md)。

## 离线复核

在仓库根目录使用已安装 SciPy 的 CPU 环境运行下列测试。

```sh
python -B -m unittest discover -s tests -p 'test_switch_arch.py'
python -B -m unittest discover -s tests/switch_extras -p 'switch_signature_cases.py'
python -B -X utf8 tests/switch_extras/switch_arch_branches_cases.py -v
python -B -m unittest discover -s tests/switch_extras -p 'switch_decisions.py'
python -B -m unittest discover -s tests/switch_extras -p 'switch_transition_cases.py'
python -B -m unittest discover -s tests/switch_extras -p 'switch_integration*.py'
```

[回归测试](../tests/switch_extras/switch_signature_cases.py)使用临时小配置。
在 `6f173bb43` 中，逐项改变门控开关、门控类型、旋转比例或递归状态精度，都只会标记模型和图变化。
修复后，覆盖求解会排除受影响的组件，保留独立的 FFN 和视觉候选。
如果缺少兼容的缓存实现，求解前就会报告缺口。

用本地留存的 Qwen3.6-27B 与 Qwen3.8-27B 配置复核
[投影目录](../configs/switch_cch910.json)和[引擎目录](../configs/switch_engine.json)，
两份配置仅 `transformers_version` 不同，仍选中 `reuse-kv`、`reuse-unchanged` 和 `verify-runtime`。
目录估算为 1.6 小时。未测量接入工时，未运行设备实验。
