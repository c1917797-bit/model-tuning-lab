# 视觉请求与多步草稿的离线核验

[联合规划](SWITCH_JOINT.md)读取视觉和 MTP 汇总时，原始记录可以进一步核实输入身份、草稿成本、接受前缀和回退。原始记录不得随计划归档。审核只检查记录之间的一致性，不能证明目标 checkpoint 或设备真实执行。

## 如何复核

1. 用[视觉契约](SWITCH_VISUAL_TRACE.md)和[草稿契约](SWITCH_DRAFT_TRACE.md)整理私有记录。可以参考[构造用例](../tests/switch_extras/switch_aux_trace_cases.py)中的 `example`。汇总历史必须与逐轮复算一致。
2. 顶层 `schema` 为 `switch-aux-trace/v1`。`target_sha256` 用 `switch_speculation.target_sha256(case)` 计算，`runtime_sha256` 对应实际运行配置。`references` 依次列出每个工况的有序请求，逐条保留 `id`、`prompt_sha256`、`answer_sha256`。工况内的条数须对应固定批宽或流量并发。不同工况不得共用同一组参考记录。
3. 有视觉请求时提供 `visual`，并把 `switch_trial.digest(trace["visual"]["processor"])` 写入 `case.model.visual_processor_sha256`。处理器的词表和特殊 token 要与目标配置一致。验证实际网格、媒体顺序、占位位置和各层特征写入，确保视觉请求和参考输入逐条匹配。有草稿历史时提供 `draft`，逐轮核对输出、成本和证据编号。未触发的字段要省略。
4. 先执行预检，将输出的 `auxiliary_trace_sha256` 写入 case 顶层再生成策略和计划。摘要基于规范 JSON 对象，文件字节哈希不能代替。联合计划及回放必须提供相同的原始记录。预检时可加 `--before` 指定历史截止点。

~~~sh
python -B -X utf8 scripts/switch_aux_trace.py CASE.json PRIVATE.json
python -B -X utf8 scripts/switch_loop.py joint plan CASE.json PROFILE --aux-trace PRIVATE.json --out NEW_DIR
python -B -X utf8 scripts/switch_loop.py joint plan CASE.json PROFILE --aux-trace PRIVATE.json --replay NEW_DIR
~~~

保留[旧汇总协议](SWITCH_AUX_PLANNING.md)的规划功能。绑定原始记录后，缺文件、摘要漂移、运行时或参考身份不符、跨角色复用历史证明均会阻断复核。计划仅写派生统计和摘要。服务策略不能使用该离线扩展。

## 排序反例

以各自关闭草稿的速度为 1，估算每工况、每轮的有效相对速率。分子为有效解码 token 数乘以原生单步成本，分母为总轮数乘以原生单步和草稿加验证成本两者的较大值。用整数比保留精度。对每一工况，取候选最慢速率 a 和对照最快速率 b，计算 `(a-b)/max(a,b)`，最后取各工况最小值。重复编号不自动构成配对。缺数据的工况至多得零分，保留已经观察到的退化。每个工况的比较结果也进入联合预测特征。

[反例](../tests/switch_extras/switch_draft_contrast_cases.py)的对照两类速率为 0.5 和 1.875，候选均为 1.5。直接比较两组各自最小值会错误加分。逐类比较得到 +66.67% 和 −20%，后者限制排序。加入另一项两类都改善的候选后，即使其最低绝对速率略低，规划仍选它。这里的比值只用于筛选，不代表模型提速。

## 可复核结果

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_*.py' -k switch_aux_trace -k switch_draft_trace -k switch_visual_trace -k switch_draft_contrast -k switch_cpu_draft
python -B -X utf8 scripts/switch_cpu_draft.py
~~~

[极小 Qwen3 CPU 前向](SWITCH_CPU_DRAFT.md)覆盖部分接受、全部接受、拒绝及短尾裁剪。两次请求共核对 50 个 KV 张量。视觉侧用本地构造的小模型验证输入位置。合成多工况样本只检验审计和选点，不能填入[实际换模性能矩阵](../benchmarks/query_rewrite/README.md)。
