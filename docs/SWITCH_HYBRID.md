# Qwen3 到混合注意力模型的离线接入

**本例保留原生实现，关闭生成的 CPU 补丁。** 上游已有 Qwen3Next 的六类接口。独立的算子缺口练习验证了双形状分派、准确性和回退，但两轮 CPU 对照都没有显示稳定的吞吐提升。GDN 仍是 Prefill 和 Decode 中耗时最多的已观测模块组。

[维护者入口](../.agents/skills/ascend-inference-tuning-loop/references/switch-p0.md) · [三项算法和十项能力的完整核对](SWITCH_READINESS.md) · [联合入口](SWITCH_JOINT.md)

后续的[自动反馈与诊断记录](SWITCH_FEEDBACK.md)从这次负收益出发，实际完成原生 GDN 复采、长度边界和卷积历史检查。

## 复现一次换模

在已安装 Transformers 4.57.6、PyTorch 2.8.0+cpu、Safetensors 及测试依赖的仓库目录执行。只读本地源码。新输出目录放在仓库外。示例用随机权重、小词表和预设的 CPU 成本，独立生成 Qwen3 和 Qwen3Next 两套制品。没有下载权重、启动服务或使用设备。

~~~sh
python -B -X utf8 scripts/switch_qwen_cpu.py --hybrid --out ../tiny-mixed
python -B -X utf8 scripts/switch_qwen_cpu.py --hybrid --replay ../tiny-mixed
python -B -X utf8 scripts/switch_loop.py upstream --source ../tiny-mixed/source --target ../tiny-mixed/target --model ../tiny-mixed/modeling_qwen3_next.py --costs ../tiny-mixed/costs.json --case ../tiny-mixed/case.json --out ../draft.json
python -B -X utf8 scripts/switch_loop.py joint plan ../tiny-mixed/case.json --source-config ../tiny-mixed/source --target-config ../tiny-mixed/target --implementations ../tiny-mixed/implementations.json --out ../mixed-plan
python -B -X utf8 scripts/switch_loop.py joint plan ../tiny-mixed/case.json --source-config ../tiny-mixed/source --target-config ../tiny-mixed/target --implementations ../tiny-mixed/implementations.json --replay ../mixed-plan
~~~

1. [权重检查](SWITCH_HYBRID_LAYOUT.md)读取双侧配置、分词器、索引和分片。目标使用两份分片，141,376 个参数、66 个张量。线性注意力、全注意力、线性注意力各占一层。第一层为普通 MLP，另两层均为四个路由专家选二并配共享专家。布局测试还使用了不同宽度的样本，张量数相同不代表权重相同。
2. [上游目录生成器](../scripts/switch_upstream.py)按已核对的完整源文件摘要、符号和参数生成模型、图、缓存、全注意力、线性注意力和 FFN 六类接口。检查 FFN 时保留稠密和共享路径。输出草案为 `reviewed=false`，直接提交给规划器会被拒绝。示例中的 `implementations.json` 专用于本地合成验证，六项费用均设为 1，不能据此估算实际接入工时。常规接入仍需独立审核实现、成本、模型及权重身份。
3. [最小代价覆盖](SWITCH_SIGNATURE.md)选择六个已有接口适配，停在 `review_integration`，没有算子请求。遇到专家调度间隔、路由归一化或层序变化时重新审查。接口名相同不足以放行新版本。
4. [CPU 模型检查](../scripts/switch_hybrid_cpu.py)严格装载目标权重，比较目标模型的 token ID 入口和预计算嵌入入口。每条路径重复三次，每次一次 Prefill 加三步 Decode。72 条逐层观测中，GDN 调用 48 次，唯一的全注意力层更新 KV 24 次。检查贪心输出、logits、隐藏态、卷积、递归状态和 KV。状态摘要为 `51f62f690d45b864586d584306d5f6238b42dad9c358936fb6214f56d8da772e`。新旧模型不要求逐元素相同，旧模型最优版的业务比较仍待验收。
5. 单独输入 16 个 token，在 CPU 上按元素数与元素字节数统计缓存。KV 为 2,048 字节、卷积为 17,408 字节、递归状态为 32,768 字节，合计 52,224 字节，与[逐项估算](SWITCH_HYBRID_BUDGET.md)一致。此数值不含分配器开销和高水位。未覆盖专家切分。

## 何时才生成算子

默认路径不会生成补丁。额外执行下列命令，模拟两个明确的算子缺口，检查[门控 RMSNorm](SWITCH_GATED_NORM.md)从图匹配到整模调用的正确性。CPU 探针的请求由测试显式指定，不能充当真实的设备热点证据。

~~~sh
python -B -X utf8 scripts/switch_qwen_cpu.py --hybrid --operator-probe --out ../tiny-hybrid
python -B -X utf8 scripts/switch_qwen_cpu.py --hybrid --operator-probe --replay ../tiny-hybrid
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_hybrid_route_cases.py' -v
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_phase_signature_cases.py' -v
~~~

[联合分流](../scripts/switch_joint.py)另用[构造的 msprof 时间线和依赖事件](../tests/switch_extras/switch_hybrid_route_cases.py)验证以下约束。

- `RmsNormGated` 与普通 RMSNorm 分开。只有计算为主、独占时间为正、各秩签名完整且关键路径有可释放时间才继续。预热和验证窗口不参与形状识别。
- 两个阶段分别指定相同精度的输入，如 `{"prefill":[20,128],"decode":[4,128]}`。外部源码用 `--model` 指定，来源表中的 `@model` 须核对摘要和代码行，本例为第 81 行。侧车事件须按秩、阶段、起止纳秒与采集时间线逐条匹配，窗口保留阶段间的空隙。缺锚点、压缩时长、重复阶段和错秩不能通过。
- `--catalog` 分别给出 `prefill` 和 `decode` 两个审过的图目录。双阶段匹配都通过后才能写图和生成代码。若没有同时绑定两个生成任务的 `--binding`，停在 `review_patch_binding`。合成工况不能提交为服务证据。服务调优还须核实采集回执与运行时身份。

一个 ZIP 包含两个形状。单开关 `MST_GATE_PATCH_ENABLE` 默认为关闭。独立进程验证禁用、启用、卸载重启，启用探针故意触发两次错误维数回退。在整模单次前向序列中，Prefill 命中 2 次、Decode 命中 6 次，非预期回退为 0。禁用、启用和恢复的逐步输出与状态全部匹配。事件角色、补丁摘要、两种形状的逐步计数或回退状态变化会导致回放失败。CPU 包的 SHA-256 为 `1c25ebcf3039b375d22528d16ec68a3e2e5c28191b561c63e17ef1d1ceb11839`，`npu_candidate=false`。

## 反例与下一次决策

按[计时与复采协议](SWITCH_HYBRID_STUDY.md)在上述目标上进行两轮 CPU 对照。第二轮在加强进程日志检查后重新生成制品。两轮的状态和补丁包摘要相同，各有六对交错请求，批量 1，输入 5 个 token，输出 4 个。表中两条路径各取中位数，最后一列单独对各对的相对变化取中位数。计时不包括采集钩子、排队、分词、网络与注册。

| 轮次 | 指标 | 原生 | 补丁 | 配对变化 |
|---|---|---:|---:|---:|
| 首轮 | 首个输出耗时 ms | 10.450 | 11.077 | +6.97% |
| 首轮 | 平均解码间隔 ms | 3.503 | 3.878 | +14.45% |
| 首轮 | 输出 token/s | 190.86 | 174.36 | −9.44% |
| 复测 | 首个输出耗时 ms | 11.677 | 11.008 | −2.65% |
| 复测 | 平均解码间隔 ms | 3.715 | 3.831 | +3.09% |
| 复测 | 输出 token/s | 183.01 | 174.89 | −3.49% |

首轮六对和复测四对的吞吐下降。复测挂钩后，门控归一化占 Prefill 观察窗口的比例从 1.17% 变为 5.35%，Decode 从 2.91% 变为 10.50%。两阶段最大已观测耗时组均为 GDN。钩子有额外开销，不能直接把比例解释为端到端关键路径。下一步先定位 GDN 内部的卷积、递归和算子调用开销，保留原生对照。当前仅能判断该 CPU 测试未显示稳定收益。

| 本地证据 | SHA-256 |
|---|---|
| 首轮 CPU 报告，旧版校验器 | `afbba38ff499bc90878ef304d6e7d3b0b61b0acb1ee1bdc6c7e117ae52d23544` |
| 复测 CPU 报告 | `d878f4ec62d534d06fbe2b34d1ce9473405ac5403c6936304b31f6f2ed0f531a` |
| 复测 raw.json 文件 | `227d76f8c2f0aef849847d7e4c8dd8593eed2626bb85a3dfdd54d8af936daf7e` |
| 复测报告内 raw_sha256，规范化 JSON | `90d0dd11633a24b85b4c8b4f853ec22d9d73f3f73284862f3f78bc1d3485a618` |
| 3.6 到 3.8 配置回放，3 个文件 | `a9b5f93e895b85f59c5ffe0605c4ad9b432e9882321e619f309155c727f421b0` |
| 合成通信回放，7 个文件 | `6492543b0c70dc80e72fd15823ce29b75fe18edf4a0cb34ea74dd580d4f9a402` |
| 合成计算回放，28 个文件 | `cbd55b144583944bdb4c4c4168af33572004eb178b896fe75744bb67638b8f08` |

计时记录保留在本地，重新测量不会复现相同时间。报告回放按原始记录和脚本版本重算。首轮摘要仅留作历史，当前校验器对应复测。两个诊断结果都不进入服务性能预测或跨模型收益库。

## 能力边界

| 目标 | 已支持的部分 | 仍需解决 |
|---|---|---|
| 最小代价覆盖和能力 1–3 | 审查源文件及接口，分阶段归因，优先使用上游，确认缺口后才生成。 | 只覆盖已核实的实现版本。设备采集、其他融合类、真实调用依赖仍待验证。 |
| 多任务预测、贝叶斯选点和能力 4–8 | 既有联合搜索、预算约束、两步前瞻及复采。改正 PP、MTP 的缓存估算后，两条示例各从 768 项中留下 28 个候选。 | CPU 对照不作为服务训练标签。估计概率、卡时、显存峰值和服务吞吐缺少同工况校验。 |
| 迁移收益校准和能力 9 | 保留负例和适用条件，运行时间留出。8 条通用跨模型记录全部弃权，合格联合目标为 0。 | 不能证明校准优于零迁移或最近邻，需要经审核的跨模型配对结果。 |
| 能力 10 和上线门槛 | 单开关、可撤销的 CPU Monkeypatch，验证逐层状态和独立进程恢复。 | 尚无该算子的 NPU 实现。仍需真实模型、精度、业务负载及另行授权后的设备验收。 |
