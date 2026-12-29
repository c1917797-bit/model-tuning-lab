# 确定性短样本与逐层状态核对

[接入复核](SWITCH_ADAPTATION.md) · [实际人时与重选](SWITCH_ONBOARDING.md) · [卡时核算](SWITCH_ACCOUNTING.md) · [长期目标](SWITCH_GOAL.md)

## 先执行一个真实 CPU 前向

下列用例调用本机 Transformers 的 Qwen3 类，初始化三层随机权重，用 Safetensors 保存为两个分片，再在 CPU 上严格加载。用本地 tokenizers 的 WordLevel 示例词表编码五个 token。原生路径传 `input_ids`，上游接口路径先查嵌入再传 `inputs_embeds`。两条路径使用同一份参数、单线程 FP32 和贪心解码。程序关闭网络加载，不使用预训练权重或生产分词器，未启动服务。该结果只能检验数据、接口和证据采集逻辑。

使用已有 [CPU 测试环境](../tests/switch_extras/README.md)和可选的本地 Transformers 安装。本轮验证环境为 PyTorch 2.8.0+cpu、Transformers 4.57.6。运行时会将实际 Embedding 接口源码快照和测试材料放进新建的本地目录。不要把它们加入 Git。

~~~sh
python -B -X utf8 scripts/switch_qwen_cpu.py --out ../tiny-qwen-probe
python -B -X utf8 scripts/switch_qwen_cpu.py --replay ../tiny-qwen-probe
~~~

[示例入口](../scripts/switch_qwen_cpu.py)先构造小型模型专用的配置和实现目录，求解组件覆盖，再从签名和实际源码核对上游调用点。用[本地文件核验](SWITCH_CHECKPOINT.md)绑定磁盘索引、张量、分词器和内存中的状态。每条路径独立执行三次，每次一次 Prefill 及三次 Decode，共 72 条逐层记录。回放先核对保存的每一步和原始结果摘要，再用固定种子创建新模型执行一次。新运行的调用 ID 和结果包摘要必须变化，输入、运行时、接口及模型状态摘要必须保持一致。终态为 `independent_review_required`，没有自动签发审阅记录。

## 接入已加载的可信 CPU 模型

1. 在冻结 case 前调用 [probe_spec](../scripts/switch_state_capture.py)，传入已加载且处于 eval 模式的 CPU 模型、单条 token ID 列表与真实词表大小。把结果写入 `case["state_probe"]`。输入、权重字节、提示长度、解码次数、重复次数和词表大小都进入接入请求。原有模型权重索引仍须独立核验。
2. 按[联合入口](SWITCH_JOINT.md)给出新旧配置和已审实现目录。请求中的 `layer_types` 来自目标配置的逐层顺序。仅普通全注意力模型可在配置允许时推导层序。混合模型缺少层序时停止。
3. 在独立目录放入 `bindings.json` 和接口源码。调用 `capture(folder, case, work, model, tokens, native=..., adapted=..., runtime_sha256=..., author=...)`。两条受信调用均接收 model、当前 input_ids、上一步的 cache，返回包含 logits 与 past_key_values 的对象。每次重复从空缓存开始。程序不执行用户目录中的 Python 文件。采集器只接受 CPU 张量，回调由调用者实现和审阅。
4. 默认按 `model.model.layers` 观察解码层。其他布局可传 `modules` 列表及 `reader(cache, index, kind)`。读出的是逻辑状态，须按请求、有效 token 和头序恢复。不要把物理页、填充槽或并行分片当作完整状态。采集器用临时 forward hook 获取实际层输出，离开时卸载，异常路径也清理。没有改动框架文件或新增推理优化。
5. 预检失败不进入推理。采集完成后自动调用 `prepare`，只生成待审结果。需要继续时，按[接入审阅要求](SWITCH_ADAPTATION.md)独立检查并重建。CPU 材料只支持离线诊断。

## 明细与回放约束

`native.trace.json` 和 `adapted.trace.json` 使用 `switch-state-trace/v1`。每臂绑定请求、运行时、输入、权重和采集器。适配臂额外绑定选中实现和接口记录。每轮有独立的 run_id。每一步按输入、输出 token、末位 logits、逐层状态及解码前读取的缓存摘要复核。原始 token、logits 和状态张量不进入明细。摘要仍可能暴露短输入或小范围 token，不得对外公开原件。

| 观测对象 | 检查内容 |
|---|---|
| 隐藏层 | 每层恰好执行一次，顺序与配置一致。Prefill 覆盖整个输入，Decode 每步一个 token。 |
| 全注意力 | 分别核对 K 和 V，形状为批量 1、KV 头数、有效序列长度、头维。每次解码增加一个位置。 |
| 线性注意力 | 分别核对卷积窗口与递归矩阵。前者按输入通道和卷积核宽度排列，后者按值头、键维、值维排列。递归状态允许以 FP32 保存。 |
| 连续性 | 每个 Decode 输入等于前一步生成的 token。进入 Decode 前读取的逻辑缓存必须等于前一步结束时的内容。 |
| 重复性 | 先检查同一臂全部重复，再比较两臂。按层和张量角色比较形状、dtype 与有序字节 SHA-256。只支持严格一致判定。 |

状态采集沿用 [HYPIC 的逻辑缓存快照经验](../deliveries/hypic-v2p2/2.2.0/source/vllm_hypic_plugin.py)和已有 [CPU 递归更新](../scripts/switch_cpu.py)。当前 CPU 读取器支持动态 K/V、成对缓存及卷积和递归状态列表。它不会还原特定生产引擎的分页或跨卡布局。规划检查这些逻辑形状，真实执行的分片映射和进程覆盖仍须另行核实。

[纯数据复核](../scripts/switch_state_trace.py)从明细重算原汇总，核对 native 与 adapted 两臂。旧汇总仅支持未启用逐层协议的离线诊断。服务适配必须有已冻结的逐层约定及独立采集明细。模拟、CPU 汇总或重复调用标识不能用作真实服务凭证。采集器摘要和签名绑定不能替代独立的原始证据审阅。

## 反例与回归

- 在 [CPU 状态测试](../tests/switch_extras/switch_state_cases.py)中，两组递归矩阵前两次读出完全相同。第三次改用另一查询方向，原生路径选择 token 1，受损路径选择 token 0。仅比较前两个输出会漏检。
- 另一反例在最后一步改变缓存中的一个 V 值，所有输出 token 和 logits 仍相同。`first-difference.json` 定位到第 2 个 Decode、从零编号的第 1 层、value。不会生成可供审阅通过的结果。
- [接入回归](../tests/switch_extras/switch_integration_cases.py)覆盖漏层、重复运行、调换层序、缓存交接和来源漂移。服务格式测试使用隔离 JSON，不调用服务。
- 首次 Qwen3 CPU 回放暴露出目录重排问题。JSON 对象换序时目录摘要相同，原先求解列顺序却会改变。现在按候选名称稳定排序，另有[反例测试](../tests/switch_extras/switch_transition_cases.py)。

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_*.py' -k switch_state -k switch_integration -k switch_transition -k switch_onboarding -k switch_holdout -k task_cost_files
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_*.py'
python -B -X utf8 scripts/verify_main.py
~~~

## 本轮复核记录

全仓离线检查 203 项、CPU 专项 233 项通过。维护者规则路由 14/14，对照主分支无退化。原有两份实验仍待独立复核。没有把模拟工时、模拟租约或小模型采集写入正式经验库。

| 长期目标中的能力 | 本轮检查和验收边界 |
|---|---|
| 1–3 诊断、定位和选择方向 | 通信与计算分别回放。新增精度异常的首个步骤、层和张量角色定位。真实服务的热点与关键路径仍待采集。 |
| 4–6 配置、负载和成本 | 延续硬件筛选及混合流量协议。用独立审核的人工区间校准最小成本覆盖，核对固定批与混合流量的租用时段，保留缺证项。 |
| 7–8 选点和复采 | 回归多任务预测、基于预计卡秒的前瞻及复采。新增的实际成本仅在回放预测完成后挂接，避免把当次实测泄漏给选点器。尚未证明单位卡时收益。 |
| 9 迁移与失败经验 | 联合时间留出的合格服务记录为 0。通用跨模型留出另有 8 条全部弃权。误差、负迁移率和节省量仍无法估计。 |
| 10 交付与回退 | 既有 CPU Monkeypatch 示例的激活和回退通过，设备候选标志为 false。本轮改动为离线工具，未新增推理补丁，未更改官方框架。 |

对照提交 `ad485f274`。Qwen3 小模型两次独立运行的 states_sha256 均为 `076c70cdfe982dcce8d926b659713d225fd007502eb1460a896f0df65362eb99`。按[三组回放](SWITCH_JOINT.md)另核对 38 个清单文件。下表给出同一环境下的 report.json SHA-256。

| 输入 | 离线结论 | SHA-256 |
|---|---|---|
| 留存的 Qwen3.6-27B 与 Qwen3.8-27B 配置 | 仍需核对实际 model、graph 接口和权重 | `a1138d0f2eed66f0ef8ad886e5bac49d1dd30d9bc8e50087faaf1ac2663a5882` |
| 合成通信轨迹 | 27 个可行候选，先试配置 | `99316869e8524d58701cbc3c4b8ee9811597187c990299b465f2c3a1e1592cad` |
| 合成计算轨迹 | 27 个可行候选，CPU 插件启用与回退通过 | `000335888625cb2f3988a817cccc27b705b1315c5fe1c811e7bd03fa3b86fe45` |

下一阶段应补齐真实 checkpoint 目录的索引、分词器和分片内容检查，并标定预测费用与可比实测。经过新授权才可验证设备服务的缓存还原、性能、质量、激活和回退。没有实际接入工单或租约时保留未知，不能从上述示例推断生产性能、节省人时或卡时。
