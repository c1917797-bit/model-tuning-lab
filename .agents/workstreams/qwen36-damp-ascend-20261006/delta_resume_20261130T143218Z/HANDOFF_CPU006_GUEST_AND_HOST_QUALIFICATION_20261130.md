# DeltaLog CPU006 验证交接 · 2026-11-30

**CPU006 已在 chicaihong01 完成一次真实容器计算，完整 CPU 资格仍未通过。** 本次使用 R6E 源清单。容器没有使用 NPU。NPU 16 步数值验证尚未运行，整模型性能和任务精度均未测。

| 项目 | 本轮实证 |
| --- | --- |
| 容器与释放 | 39 个挂载中 38 个只读，唯一可写挂载是本次输出。容器退出码为 0，清理回执确认自有资源释放。CPU006 的 1 GiB 逻辑预约已记入第 4 代账本。 |
| 输入核对 | 容器逐项校验和确认只读的清单各含 445 个唯一文件引用。两份清单完全相同，均含 13 项静态证据。旧校验器期望的 444 项全部存在，唯一差异是容器还读取了本次请求指定的 R6E 源清单。 |
| 完整资格 | 外层退出码为 3。冻结产物的复核通过了来宾身份与只读输入校验。主机控制观察未形成，原始完整资格仍为失败。 |
| 下一步 | 2 MiB 严格控制元数据额度实余 6,216 B。原观察器当时需保存两份完整容器列表，仅列表至少需要 8,846 B。先解决这笔容量缺口，再取得主机侧实际观察、完成原资格判定，通过后调度 NPU 16 步。 |

维护时应以生产者实际读取的输入为准。修复后的生产校验函数把请求的源清单计入期望集合，逐项比对路径、字节数和 SHA-256，并验证两份清单均无重复。该源码候选已用本次冻结输入验真，13 个反例均被拒绝。候选尚未发布，原失败记录保留。

### 主机回执

下列相对路径从本交接所在的工作窗口解析。实验源码和 RAW 数据保存在主机。

- [正式阶段记录，含容器、释放和账本回执索引](EXECUTION_DELTA_CPU006_REAL_GUEST_RELEASED_HOST_QUALIFICATION_FAILED_20261130.json)
- [CPU006 第三次尝试的外层终态](entry_prepare/cpu006_main_owner_attempt3/TERMINAL.json)
- [冻结来宾输入的独立复核](entry_prepare/cpu006_postrun_review/FROZEN_CPU006_GUEST_CONTRACT_REVIEW.json)
- [生产校验函数候选与 13 个反例结果](delta_source_prepare/guest_set_consumer_candidate/SOURCE_ONLY_CANDIDATE_VALIDATION.json)
- [R6E 源绑定与原 016 采证索引](entry_prepare/native_bind_card5_r6e/RESULT.json)
