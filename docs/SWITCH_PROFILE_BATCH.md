# 从独立筛选样本自动选择诊断批

[接续器](../scripts/switch_ascend_handoff.py)用新模型原生与全部候选的校准合同生成 `profile_plan`。[宿主](../scripts/switch_ascend_host.py)默认从已审核的筛选原文重建同一批输入。用户无需另外拼装 Profiling 的 token ID。只在[授权与结算条件](SWITCH_ASCEND_HOST.md)满足后才可执行实采。旧模型仍走自己的对照流程。

## 选批和审核

1. 用[独立训练题](SWITCH_ASCEND_SCREEN_SOURCE.md)构造四组筛选负载，保留原始位置、真实长度、原文与分词摘要。排除公开精度留出集与正式 357 行。审核前没有答案时也可选批，正式筛选的原生参考仍需单独取得。
2. [选批器](../scripts/switch_ascend_profile_batch.py)合并相同 DP 下最严格的单副本约束。各个请求须留出 129 个输出 token 的上下文。普通入口仍要求单步容纳全部输入。启用 `target_replicas` 后，冷缓存、PP1、MTP 关闭的同步配置可跨多步处理同一批原文。逐配置、逐副本核对请求数和非空约束。启用分块时每个请求首步占用 `min(输入长度, prefill_chunk)`，以后每步不会超过首步。禁用时计入完整长度。容量预测、配置兼容性与运行时调度仍独立核验。
3. 枚举每组可用的整数请求数，上限取四档中的最大档 16。先覆盖更多不同输入长度，再保留更大的业务权重总和，随后最小化样本比例与目标权重的总变差距离。距离等于四组比例差绝对值之和的一半。并列时优先更大批次。组内按原始顺序等距取样，禁止按答案或性能挑选。
4. 将长请求优先放到较轻的副本，任何一种 DP 的轮转分配超限都要回溯。只合并在所有布局中落入相同副本的位置。找出一个共同可行顺序后冻结，新原生与各次复采逐请求沿用。多副本搜索最多尝试 131,072 个放置状态，超限报错，不能据此认定没有可行排列。此顺序不保证实际时延最短。
5. 查看 `counts`、`missing_groups`、`total_variation` 和 `layouts`。存在多步配置时，按配置摘要查看 `chunk_plans` 和共享算法摘要 `chunk_planner_sha256`，按[逐步证据](SWITCH_PROFILE_SYNC.md)核实实际执行。部分覆盖必须注明缺失长度。不存在共同方案时在短测前报错，复核候选或更换独立原文并重新审批。不能把不同请求拼接、填充、重复或截断。同步批不重放到达间隔、缓存命中与真实输出长度，不能代替固定批、在线并发或精度验收。

[校准转报价](../scripts/switch_ascend_calibration.py)重建计划，把整个计划与选中请求的有序摘要写入受审核的 case。宿主按逐组参考顺序重新分词，复核词表、可逆性、目标分词器版本、重复与留出交叉，并在仓外保存不含原文的计划。显式提供 ID 时仍要与计划一致。目标多副本的 [Rank 回执](SWITCH_PROFILE_SYNC.md)还要匹配该有序摘要。等长替换、打乱、换候选或遗失原件都会中止对应流程。

## 预测与失败反馈

计算各候选的 `i % dp` 实际分组，组内长度降序排列，缺位按零计算。每一列取组间最大值和最小值，分别加总为 U 和 L。Prefill 使用长度平方，Decode 使用长度。形状差异取 `(U-L)/(U+L)`。信号只折减首次减少通信的正向排序提示，并进入后续多任务预测和两步前瞻。全 Rank 与末尾轨迹仍需独立核实。形状相同不会证明通信是唯一瓶颈。

[周期控制器](../scripts/switch_cycle_engine.py)在首次采集前合并固定批失败与同一审核版本的公开精度否决，按报价过滤。不再尝试已否决配置，全部被否决时不启动基线。已付记录按[原始否决清单](../scripts/switch_cycle_veto.py)重放，后来的否决只能拦截后续工作，丢失已有否决证据时要求复核。公开精度否决与固定批反馈合并展示，独立保留来源。不同审核版本不能直接沿用精度放行结论。

## 离线复核和回退

在已具备两套本地模型、独立数据目录和未定价接入草稿时，可以运行[双端分词预检](../scripts/switch_profile_preview.py)。省略 `--lengths` 使用原草稿。下面的四个长度只用于检查样本可用性。预检选择同等卡数、冷缓存、PP1、MTP 关闭的各 DP 度首个候选。调整长度或更换候选须重建完整工单，禁止复用原审核、费用或参考答案。

~~~sh
python -B -X utf8 scripts/switch_profile_preview.py \
  --source "$OLD" --target "$NEW" --draft "$DRAFT" --lengths 192 160 144 96 \
  --gsm8k-train "$GSM_TRAIN" --gsm8k "$GSM_TEST" --longbenchv2 "$LONG_JSON" \
  --mmlu "$MMLU_DATA" --humaneval "$HUMAN_GZ"
~~~

2026-12-30 用 Qwen3.6 27B 和 Qwen3.8 27B 的真实分词器做 CPU 检查。四组独立训练题分别为 1、5、8、16 条，共 30 条逐题原文回解且双端 ID 一致。四组等权的诊断批各取一条，顺序为 192、160、96、144。原生 TP4/DP1 汇总 592 个 token，TP2/DP2 分别为 288 和 304。两种布局均使用每副本 32 个序列、16384 个批处理 token、1024 个分块 token 的规划上限。有序输入摘要为 `21a61e8eeae7c1676ead639d493754e94f823d7c3b5fc5188948f2023775c94a`。这些长度只覆盖短输入。没有执行推理，不推断长上下文、业务精度或换代收益。

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_profile*cases.py'
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_ascend_profile_inputs_cases.py'
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_ascend_target_cases.py'
~~~

本地反例包含 900、100、900、100 的顺序造成单副本 1800 个 token 超过 1024 的限制，重排后各 1000。另有两组请求数量、长度和与平方和都相同但分布不同的反例。合成时钟和 CPU 测试只说明实现行为。

回退前停止新派发并核对已有释放和费用。用原版本回放历史日志，保留失败记录。切换版本后重建工单、定价、宿主身份及审核。启用观察器仍需默认关闭、单开关和独立卸载的 [Monkeypatch 验收](SWITCH_ASCEND_DELIVERY.md)。
