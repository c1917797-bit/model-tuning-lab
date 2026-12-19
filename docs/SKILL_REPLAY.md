# 16 项 Skill 的真实记录回放

本轮使用已有 HYPIC 实验记录、原始控制器输出、Git 修订和当前维护工具，逐项检查以前标为 `partial-evidence` 的 16 项。每项都有可复算的输出。历史记录保留原判，设备证据缺失的部分继续保留。

## 复核方式

在包含完整历史与归档标签的克隆中执行以下命令，环境准备见[仓库入口](../README.md#新电脑首次检查)。

```sh
python -B scripts/replay_skill_workflows.py --json
python -B -m unittest discover -s tests -p test_skill_replay.py
python -B scripts/verify_main.py
```

[回放脚本](../scripts/replay_skill_workflows.py) 读取[归档工作流](https://github.com/c1917797-bit/model-tuning-lab/tree/ac44722b6d4c18af564728981eaed7629948dcea/.agents/workstreams/hypic-npu03-cpu-binding-fix-20261007)，不导入历史运行时代码。JSON 列出文件、来源提交、复算值和当前 Skill 正文摘要。摘要用于识别本次评审版本，正文改动后需重新审阅。检查器执行的是明确写出的判断，未评估模型对自然语言指令的泛化能力。

[测试](../tests/test_skill_replay.py) 另用当前启动器和加载器运行 CPU 子进程。它检查真实记录被删改后是否仍会得到错误的通过结论。历史实验中的失败只要被正确识别，回放就能通过。

## 同源码的性能和质量

来源为 `4429e35177979c874bf053ab29789e4773f39b22`，对照组关闭 HYPIC，实验组开启 HYPIC。物理 0–3，单副本 TP4。性能使用 32768 输入、16384 共享、固定 1024 输出、并发 16，三轮每组每轮 40 条。下表从发布的四位小数分轮值重算。相对变化为实验组中位数除以对照组中位数再减一，末位舍入可与原报告相差 0.0001 个百分点。

| 指标 | 对照组中位数 | 实验组中位数 | 相对变化 |
| --- | ---: | ---: | ---: |
| 加权 TPOT（毫秒） | 74.7991 | 58.3311 | −22.0163% |
| TTFT P95（秒） | 89.4044 | 45.0214 | −49.6430% |
| 输出吞吐（token/s） | 102.0650 | 134.4750 | +31.7543% |

r19 质量按原合同关闭思考，最大输出 2048、自然结束、并发 32、三轮。当前默认值见[质量 Skill](../.agents/skills/ascend-model-quality-evaluation/SKILL.md)。基线和候选均复用原始结果，未重新评分。

- LongBench-v2 从 227/381 降至 219/381，下降 2.099738 个百分点。候选平均每轮答对 73 题，低于基线的 74–77 题。23 次对转错，15 次错转对。127 题中 13 题得分下降，8 题提高，106 题不变。四 worker 热证明为 134/381。保留 `REJECT_OR_QUALIFY`。
- GSM8K 从 3838/3957 到 3840/3957。此组是自然请求的安全性对照，不能证明显式分段热路径精度。
- 性能阶段记录了 120/120 热证明。性能与质量的请求分布不同，不能交换分母。没有新的上线授权。

## 每项验收的有效范围

下表中的“通过”仅指该行可复核的工作。复用已完成实验无需重复原波次。优先找回缺少的原始文件，旧实验缺少的事前决策只能在下一项独立任务中验证。

| Skill | 这次执行并通过的检查 | 未覆盖或禁止外推 |
| --- | --- | --- |
| chicaihong01-host-maintenance | 交叉核对控制器、独立审计与释放快照。20 次守卫采样中保留 2 条 NPU3 外来进程记录，自有服务释放，计分为零 | 主机当前拓扑、进程和端口需实时查询，旧释放收据不表示现在空闲 |
| ascend-npu-environment-orientation | 比对两份质量预注册、性能控制器、报告和原生包的源版本、镜像、模型索引及运行配置 | 缺完整驱动、固件、权重字节和当时的软件清单 |
| ascend-architecture-fit | 两份架构记录与冻结模型索引交叉核对。48 层线性注意力、16 层全注意力，允许分析 C1/C2，单副本不支持 C3 | 事后检查不能补签实施前决策 |
| ascend-source-map | 从原生包清单定位入口、开关、请求、状态、KV、调度和缓存模块，核对清单与启动器绑定 | 未取得全部外部源码或当前 worker 导入证明 |
| ascend-canary-implementation | 同一题开关两组均答 A，参考 D，均达到输出上限。仅开启组具有四 worker 热证明，正确拒绝放大 | 没有得到语义通过的 Canary，不能据此归因 |
| ascend-cannbot-profiler | 核对 7 次尝试，保留 4 次隔离失败和 1 次准入失败。复算 Prefill、Decode 各 4 个 rank 的空档、事件重叠与时间差 | 缺 Prefill r2 当时控制器的精确字节，不能证明 CPU 或 NUMA 因果关系 |
| ascend-benchmark-evidence | 从分轮表重算三项中位数、样本标准差、方向和相对变化，核对 240 条计分、12 条预热、1006 次守卫采样 | 不能从报告重新哈希主机上的每条请求 |
| ascend-model-quality-evaluation | 重算两数据集三轮总分、分母、均值范围与题目级变化，保留冷请求和原始判定 | 未重放逐响应评分器、全部分类及终止原因 |
| ascend-performance-optimization | 从独立的 CPU 绑核实验复算首轮相对均值降幅 81.224%，三轮相对中位数降幅 81.123% | 此项是旧源码关闭 CPU 绑核的局部改进，不能计入 HYPIC 收益 |
| ascend-inference-tuning-loop | 用 6 个连续提交核对计划、复用基线、唯一启动文件、冒烟、逐轮数据、决策与回滚方案，维持 partial_component | Git 顺序不能证明每阶段的远端推送时间 |
| runtime-monkeypatch-delivery | 当前模板实际运行 CPU 默认关闭、启用、禁用、移除后重启。历史原生包启停控制均返回，后续独立生命周期尝试因占卡终止 | 仍缺实际 NPU 卸载替换及重启，禁止晋级 |
| paper-to-ascend-reproduction | 核对预注册顺序与六阶段结果，拒绝错序、重复结果和混用不同源码 | 未复得同事原始实验的全部字节和逐请求记录 |
| paper-to-ascend-reporting | 将性能、质量、激活范围与归档总结交叉核验，保留分母、离散度和失败项 | 未验证当前主机上的恢复命令 |
| paper-to-ascend | 汇合架构、性能、质量与回退结论，保留局部收益、质量风险和禁止部署 | C3 未实现，整篇论文完整复现未获证明 |
| mst-experience-ingestion | 追踪 3 项真实经验到合并双亲和 6 个文件，重查当前计划模板和执行位，标出后续变化 | 仅覆盖这组已落地主线的修复 |
| mst-loop-engineering-framework | 对照过期任务和修复后任务，核对三层目标、同一运行句柄及交接。得到继续轮询的历史决策 | 不恢复旧控制器，不推断今天仍有该任务 |

## 证据入口

另见 [12 月设备记录复核](DEVICE_EVIDENCE.md)。这些结果不能替代 10 月版本的卸载与重启证据。

- [同源码六阶段报告](https://github.com/c1917797-bit/model-tuning-lab/blob/ac44722b6d4c18af564728981eaed7629948dcea/.agents/workstreams/hypic-npu03-cpu-binding-fix-20261007/HYPIC_CURRENT_SOURCE_PERFORMANCE_FINAL_20261013.md) 与 [r19 质量报告](https://github.com/c1917797-bit/model-tuning-lab/blob/ac44722b6d4c18af564728981eaed7629948dcea/.agents/workstreams/hypic-npu03-cpu-binding-fix-20261007/HYPIC_R19_FINAL_QUALITY_REPORT_20261012.md)
- [CPU 绑核独立决策](https://github.com/c1917797-bit/model-tuning-lab/blob/090892bc43dbcdc9a0db76815fd83651f6cc698c/.agents/experiments/exp-20261007-hypic-npu03-cpu-binding-fix.yaml) 与 [交接修复](https://github.com/c1917797-bit/model-tuning-lab/commit/494771a8157624d659f562837f380f166f499d8d)
- [原生生命周期终态](https://github.com/c1917797-bit/model-tuning-lab/blob/ac44722b6d4c18af564728981eaed7629948dcea/.agents/workstreams/hypic-npu03-cpu-binding-fix-20261007/OPERATIONAL_LIFECYCLE_TERMINAL_20261013.md) 与 [维护者修复证据](../.agents/workstreams/skill-repairs-20261013/integration-evidence.json)
