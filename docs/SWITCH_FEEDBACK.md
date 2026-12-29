# 负收益如何改变下一轮实验

后续的 [GDN 单项对照](SWITCH_GDN_SCREEN.md)使用这里的原始诊断，分别筛查短序列 Prefill 和单步 Decode 两个候选。

本轮保留原生 Qwen3Next CPU 实现，继续关闭门控 RMSNorm 补丁。[上轮配对实测](SWITCH_HYBRID.md)的复测数据让规划器跳过相同补丁，继续定位两个阶段的不同热点。本轮使用原生实现和只读诊断，没有新增推理补丁、服务标签或正式模型成绩。

## 复现一次反馈

在仓库目录使用已安装的本地 CPU 测试环境。需要 [双形状探针](SWITCH_GATED_NORM.md)和原始记录，所有输出目录放在仓库外。模型为小型随机 Qwen3Next，141,376 个参数，Transformers 4.57.6，PyTorch 2.8.0+cpu，单线程、FP32、批量 1。

已有 [CPU 配对研究](SWITCH_HYBRID_STUDY.md)时，执行下列两条命令。第二条只校验历史并重算，不能启动新的模型前向。

~~~sh
python -B -X utf8 scripts/switch_loop.py improve --probe ../tiny-hybrid --study ../tiny-study --out ../feedback
python -B -X utf8 scripts/switch_loop.py improve --probe ../tiny-hybrid --study ../tiny-study --replay ../feedback
~~~

从零复现时，先运行下列命令。没有提供 `--study` 时，第一次执行会在反馈目录下建立 `study/`，以后回放也应省略该参数。计时期间避免其他 CPU 密集任务。不同机器或轮次可能选择不同的诊断动作。

~~~sh
python -B -X utf8 scripts/switch_qwen_cpu.py --hybrid --operator-probe --out ../tiny-hybrid
python -B -X utf8 scripts/switch_loop.py improve --probe ../tiny-hybrid --out ../feedback
python -B -X utf8 scripts/switch_loop.py improve --probe ../tiny-hybrid --replay ../feedback
~~~

[反馈判断](../scripts/switch_improve.py)和[跟进执行](../scripts/switch_followup.py)各有独立的 `report.json` 和 `cost.jsonl`。前者在输出根目录，后者在 `followup/`。再次使用相同的 `--out` 会复核已完成的阶段。只有已复核第一阶段且整个跟进目录尚未建立时，才可新增后续诊断。若已有目录缺失记录或检查失败，保留现场并停止。需要新测量时使用新目录。

本轮复用了已有配对记录，在原生复采后追加两个跟进任务。随后分别用 `--replay` 和同目录 `--out` 再次运行。全部 11 个文件的字节摘要和修改时间均未变化。重算可以检出记录和约定不一致，不能验证采集者身份。原始状态、激活、权重和输出均保留在本地。

## 如何判断是否继续

1. 校验双侧制品和目标权重、源码、两种形状的插件包、预热与实测顺序、激活计数、原生及回退的逐步状态。由原始时间戳重算六对无钩子前向的首个输出耗时、平均解码间隔、输出吞吐。脚本和协议不一致即停止。
2. 按原生先运行、补丁先运行分为两组，各有三对。每对以补丁值除以原生值再减 1，两组各取中位数。此次吞吐分别为 −4.29% 和 −2.70%，六对合计的中位数为 −3.49%。规划器记录 `lower_throughput_in_both_orders`。吞吐方向矛盾、持平或任一组的时延中位数回退时也保留原生。即使各项均通过也只要求独立复核。该规则只决定接下来调查什么，不能推断统计显著性。
3. 单独查看原生模块采样。只有 GDN 独占耗时在已观测组中唯一最高、且高于未归因时间时，才对该阶段提出[原生 GDN 复采](SWITCH_GDN_PROFILE.md)。再按同样的未归因和并列限制选择内部调用。各轮钩子和分母不同，不将两次占比相乘，也不宣称端到端关键路径份额。
4. 只调度程序已实现且阶段相符的诊断。未覆盖的动作保留给审核者，不会根据报告中的文字执行命令、生成算子、改配置或部署。诊断结果带有 `synthetic=true`、`service_evidence=false`、`deployment_permitted=false`。记录一次成功诊断不代表补丁性能通过。

## Prefill 和 Decode 实测结果

三轮原生复采共 24 个 GDN 窗口、168 个内部调用。每轮都检查两层线性注意力、全注意力、卷积与递归状态、KV、logits 和贪心输出，并在恢复后复核。

| 阶段 | 最大已观测调用 | 占该阶段 GDN 窗口 | 未归因 | 自动跟进 |
|---|---|---:|---:|---|
| Prefill | 第 739 行 `chunk_gated_delta_rule`，6 次 | 86.04% | 4.65% | [长度边界](SWITCH_GDN_LENGTHS.md) |
| Decode | 第 695 行 `causal_conv1d_update`，18 次 | 28.47% | 21.73% | [卷积缓存](SWITCH_CONV_HISTORY.md) |

**Prefill** 使用相同前缀、独立空缓存和四轮正反交替顺序。表内每个实测值取单次前向中第 0、2 层分块函数耗时之和的中位数。补齐量根据已核对的 每块 64 个 token 的规则推算。65、127、128 超过示例服务设置的 64 token，均在模型自身的 128 位置上限内直接运行。

| 输入 token | 5 | 63 | 64 | 65 | 127 | 128 |
|---|---:|---:|---:|---:|---:|---:|
| 推算补齐位置 | 59 | 1 | 0 | 63 | 1 | 0 |
| 两层分块函数合计 ms | 6.695 | 8.181 | 8.474 | 10.341 | 12.774 | 11.278 |

64 到 65 的四个同轮比值均大于 1，中位数为 1.181。63 到 64 为 1.072，127 到 128 为 0.868。比值逐轮计算后取中位数。补齐量不能单独解释整段耗时。该边界属于上游 GDN 内部分块，不应据此直接设置服务的 Chunked Prefill 参数。

**Decode** 的独立数值检查覆盖两层各三个单 token 步骤。6 次缓存均在原存储上更新。卷积和 SiLU 与独立 FP64 滑窗计算的最大绝对误差分别约为 1.84e−9 和 1.27e−9。按原生实现，宽度 4 的逐通道卷积产生两列，仅保留末列。合计 26,112 个逻辑乘加中，13,056 个对应未使用的首列，拼接写入 65,280 字节，缓存回写 52,224 字节。实际设备流量、算子耗时和可消除比例仍未知。逐步递归也占 Decode 的 26.28%，应同时保留为候选原因。

下一轮优先检查只算末列能否保持缓存原址及逐步数值一致。若有本地运行时改动，按[可卸载 Monkeypatch 交付](../.agents/skills/runtime-monkeypatch-delivery/SKILL.md)独立打包、默认关闭、单开关，对照复测。不把当前诊断解释为已经提速。

## 三项算法与十项能力

| 项目 | 本轮检查 | 限制 |
|---|---|---|
| 架构差异和最小代价覆盖 | 回放 Qwen3.6 到 Qwen3.8 已留存配置，仍为 `review_integration`。通信示例仅选配置，计算示例独立验证 CPU 插件。 | 两份配置没有证明目标权重身份。不能用小模型替代 27B 验收。 |
| 多任务预测与两步前瞻 | [排序反例](SWITCH_CALIBRATION.md)验证未经舍入的选点分数。无正先验且按卡秒排序时，冷启动会尽量保留一次可支付后继。 | 合成预算 516.864 卡秒时，示例首选费用由 344.576 调至 258.432。没有据此推算真实节省卡时。 |
| 跨模型迁移校准 | [选点和留出](SWITCH_JOINT_TRANSFER.md)共用同一批已审材料，检查执行和内容重复、可见日期、运行时可比性及数值稳定性。 | 联合服务可比目标为 0。8 条通用跨模型记录全部弃权，无法证明哪种迁移方法更好。 |
| 能力 1–3、8 | 由原生 GDN 的真实 CPU 证据触发两个不同的诊断，输入形状、源码行、次数与输出均可复核。 | 缺少设备依赖轨迹、Rank 拖尾及端到端服务实测。 |
| 能力 4–7 | 联合示例各检查 768 个组合，28 个通过约束。保留业务分布、预算和目标约束，换对照后防止重复。 | 搜索空间有限，卡时、显存和业务流量仍待真实数据校验。 |
| 能力 9、10 | 负收益阻止相同试验重复执行，已有 CPU 补丁保持关闭。保留激活、回退及不确定性记录。 | 反馈只适用于已绑定的本地工况，不会给另一模型或 NPU 自动增加正负收益标签。 |

## 更换对照后如何避免重复

[联合入口](SWITCH_JOINT.md)在筛选通过和同工况复采后生成离线预览。[回归场景](../tests/switch_extras/switch_rebase_cases.py)使用 128、256、512、1024 四档 `prefill_chunk`，最初对照为 1024。128 未通过，256 通过并成为新对照。在相同瓶颈下，旧实现把 128 再次排到第一位。现在优先试尚未测过的 512，并在无新候选时停止。

- [对照历史](../scripts/switch_rebase.py)随 `next-policy.json` 保存前一轮对照、候选、通过状态、证据摘要和样本及 Rank 凭证摘要。绑定下一轮的 case、预算、指标、参考、运行时和复采身份。历史不携带数值收益，旧标签不会作为新对照下的 GP 训练样本。
- 已试配置在本次预览中暂时排除。换硬件、权重、流量或独立研究时须重新核对适用条件。排除清单不等同于永久判定某配置性能差。离线清单不能作为服务凭证。
- 更换对照后，冒用旧样本 ID 或任一旧 Rank 凭证都会导致验证失败。按原始脚本版本回放历史决策，不根据结果反推当时的推荐。

## 复核清单

~~~sh
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_*.py'
python -B -X utf8 scripts/switch_joint_holdout.py
python -B -X utf8 scripts/switch_memory.py --cross-model-holdout
python -B -X utf8 scripts/verify_main.py
~~~

以下为本地文件字节的 SHA-256。重新采集会改变计时和身份。原始材料不入 Git。

| 文件 | SHA-256 |
|---|---|
| 反馈 report.json | `e6eab49407b480bb2077b6bd400af9a2cdd25131975dec7e60626be066325bf3` |
| 原生 GDN 报告 | `6e4574c87693a304beb18383c88e4bbaa00672bdbe2a844a960582a9ed358c31` |
| 后续诊断汇总 | `3f5086052c3ccc470629df7bb018a0288748f0af7683ba719c4bd92fa5e8ada8` |
| Prefill 边界报告 | `7f84724a9c1dbf921e6ff2fc1608cf6f4cff2500faa29158fece2b123b07a5d2` |
| Decode 卷积报告 | `dc7bf2a41e1bb43897f7e3c3bf1a4c2e758f77dd5998e3da1f13afdbd30c4611` |
| 换模配置回放，3 个文件 | `861aba2656370c69004a88c3c2a1d040cf1ac2a21feadd81d195ac8a4f895e2f` |
| 通信示例回放，7 个文件 | `50be6c2de4e4c3402cfea6b6372f3212985c50cd527c25fc8db30bcb8b8064ee` |
| 计算示例回放，28 个文件 | `39838f4652070afef5ba36b13044aa0a3943ee49a73f4f57d9f5d564bc0096e8` |
