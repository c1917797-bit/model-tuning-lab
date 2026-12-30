# Weave 主线 · Qwen3.8-27B

**当前验证 `q38_weave 0.3.1rc1+zone515`。** 同一份 wheel 已通过两档数值和三轮整模性能验证。开源 LongBench v2 全量精度尚未签收，当前构建只用于复验。

[在测源码](candidates/q38_weave/0.3.1rc1+zone515/plugin/src/q38_weave/) · [在测 wheel](candidates/q38_weave/0.3.1rc1+zone515/plugin/wheels/q38_weave-0.3.1rc1+zone515-py3-none-any.whl) · [逐文件校验值](candidates/q38_weave/0.3.1rc1+zone515/plugin/SHA256SUMS) · [原始候选](candidates/q38_weave/0.3.1rc1/plugin/) · [现场交接](../../.agents/HANDOFF.md)

## 这一轮要证明什么

在同一套 vLLM 和 vLLM-Ascend 0.30.0 上，两组都用 BF16、TP4、原生前缀缓存和 MTP3。A 使用原生服务，B 只多加载 `q38_weave`。插件将混合预填充中的部分投影计算与跨卡通信重叠，沿层传递分片残差，并对支持的 GDN 布局尝试直接写出。需要核实四个进程确实执行了相应路径。

下表只列 `+zone515`。`+mixed439` 旧版的 32K 原题退步、64K 三轮未过以及 128 题诊断结果见[历史记录](../../.agents/HANDOFF.md#3-recent-progress)。

| 输入档位 | 候选数值 | 正式整模性能 | 开源 LongBench v2 |
|---|---|---|---|
| 32,768 | [统一版四卡数值通过](../../.agents/HANDOFF.md#3-recent-progress) | 三轮中位 +19.23%，通过 | 待全量复核 |
| 65,536 | [统一版四卡数值通过](../../.agents/HANDOFF.md#3-recent-progress) | 三轮中位 +15.47%，通过 | 待全量复核 |

性能测试每轮同时放行 32 条请求，各固定输出 512 个 token。三轮正式配对的整模输出吞吐增益中位数要求 **32K ≥10%、64K ≥15%**，同时报告 TTFT、TPOT 和 E2E。两档分别核对全量和达长子集，插件相对精度损失须严格小于 1%。按原生答对数 A 与插件答对数 B 计算 (A−B)/A，要求 A > 0 且 `100*(A−B) < A`。另报准确率百分点差。同时报告 B ≥ A 是否成立，争取逐题零回退。两档共用一个独立 monkeypatch wheel，全部通过后交付一份含两组完整命令的 HTML 报告。逐题退步、自由调度逐 token 差异、同序原生重算和算法实际命中分别记录。

[作答格式与计分检查](tools/tokenweave_20261218/longbench_answer_check.py)保留全部 503 题，锁定公开原始 `0shot.txt`、原答案提取规则、128 个输出 token 上限与正常 EOS。无法提取选项仍计错。追加格式要求的结果只作诊断，不用于签收。

[完整验收协议](../../.agents/INFERENCE_GOAL.md) · [任务与恢复条件](../../.agents/TASKS.md) · [公开数据集](https://huggingface.co/datasets/zai-org/LongBench-v2)

## 已交付与历史对照

| 需要做什么 | 使用哪个版本 | 证据范围 |
|---|---|---|
| 复核已交付的安装包 | [0.2.0 冻结包与安装说明](releases/q38_weave/0.2.0/README.md) · [原报告](reports/Q38_WEAVE_020_RELEASE.md) | PC+MTP1 两档分别提升 11.57% 和 15.50%。仅适用原测试条件。 |
| 排查新协议下的旧版行为 | [0.2.0 的 PC+MTP3 复测](../../.agents/HANDOFF.md#旧版在新协议下的复测) | 保留 32K 的 GDN 回退和 64K 的首次数值差异。 |
| 查解除物理卡号绑定的改动 | [0.3.0 设备映射版](releases/q38_weave/0.3.0/README.md) | 安装、设备选择与混合批命中检查。 |
| 避免重复尝试已测过的方案 | [旧阶段交接](../../.agents/history/20261229/README.md) · [开发目录](plugin/q38_weave/README.md) | 0.2.1 的显存管理、0.2.2rc 系列的调度和 0.2.3rc1 的排序实验。仅供定位与回溯。 |

维护时只在本页更新候选入口和验收结论。进程、故障和下一步写入交接，运行日志与各轮证据按版本留存。旧版在新协议下复测也须标清版本。
