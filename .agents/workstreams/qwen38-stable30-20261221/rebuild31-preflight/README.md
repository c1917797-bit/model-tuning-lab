# 用新桥重新生成 TP4 验证记录

[归档项目](../../../../projects/qwen38-stable30-20261221/README.md)的调度和计算源码固定在 `270c884e`。本目录提供独立的验证程序，适用于同一镜像、Qwen3.8-27B BF16 和固定的原生算子源码。旧验证记录与旧桥绑定。每次重建都从空的 `runtime/results` 开始，历史运行目录只读。

## 构建后

按[构建说明](../../../../projects/qwen38-stable30-20261221/BUILD.md)准备 `Q38_RUNTIME`、`Q38_BUILD_ROOT`、`MODEL` 和 `Q38_REFERENCE_ROOT`。最后一个变量指向已核对的历史工作负载和参考输出，不能用本轮结果替代。只复制以下验证目录到新生成的私有运行根，不覆盖已有文件。

```bash
set -e
P=.agents/workstreams/qwen38-stable30-20261221/rebuild31-preflight
test ! -e "$Q38_BUILD_ROOT/runtime/rebuild31-preflight"
cp -R "$P" "$Q38_BUILD_ROOT/runtime/"
cd "$Q38_BUILD_ROOT/runtime"
sha256sum --strict -c ../artifacts.sha256
```

每个设备阶段由共享调度器单独准入和回收。下表命令是准入后在运行根执行的子命令。每次显式传入 `Q38_ENABLE=1`，启用断言，并继承授权设备映射。禁止把验证钩子放入服务环境。在进入下一阶段前检查本阶段退出码、四卡工作进程和实际占用。

| 阶段 | 设备 | 子命令 | 通过条件 |
|---|---|---|---|
| 原始探针 | 单卡 | `bash rebuild31-preflight/probes.sh probe14` | 12 个用例，46,824,960 个 BF16 元素逐位一致 |
| 扩展探针 | 单卡 | `bash rebuild31-preflight/probes.sh fixprof` | 111 个用例，含随机值和 16 组带符号零，66,497,536 个元素相等 |
| 原生 | TP4 | `bash rebuild31-preflight/preflight.sh verifyA` | 四个不同 worker，确定性归约，固定原生输入和输出 |
| 候选 | TP4 | `bash rebuild31-preflight/preflight.sh verifyB` | 每个 worker 实际映射新桥。逐调用检查 Q、K、V、Gate，逐请求核对 token |
| 原生复跑 | TP4 | `bash rebuild31-preflight/preflight.sh perfA` | 每个批量预热后重复三次。独立复跑漂移同样拒绝 |
| 检查预检 | 无 | `bash rebuild31-preflight/preflight.sh check` | 验证产物、日志、四卡记录、原生复跑和新验证摘要 |
| 整模 | TP4 | `bash stable30.sh TAG` | 分阶段使用 b4s、b8s、b4b、b8b，每次开始前复核预检 |
| 最终验收 | 无 | `bash rebuild31-preflight/preflight.sh matrix` | 同一策略、同一验证记录、相同原生输出摘要，全部 20 对单轮增幅至少 30% |

`fixprof` 沿用历史目录名，本步骤仅生成精度记录。正式计时关闭采样。短预检固定 TP4、BS1/32、128 输入、32 输出、相同进程内调度器，保留四个设备 worker。长序列仍使用原协议，单请求输入 4096 或 8192，每请求输出 16。原生重复只用于确定性诊断。收益分母使用同轮组合候选时长，分子使用已有 QKV 和整批 GDN 图策略的同轮对照时长，二者相除再减一。

任一检查失败应保留该轮和对应的原始日志，先定位首次差异。改变运行策略、构建或输入后必须重新验证，不能挑选不同运行中较快的轮次合并。私有原始文件包含 token、进程和模型路径，仅在授权目录内保存。验收后停止调用子命令即可停用，无需修改正式镜像。
