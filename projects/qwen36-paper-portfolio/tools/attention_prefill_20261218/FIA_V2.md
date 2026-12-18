# 混合预填充的 FIA v2 同帧诊断

适用 yyp 的原生 Qwen3.8-27B BF16，vLLM 与 vLLM-Ascend 0.30.0、torch-npu 2.10.0.post7、TP4。此处复用已安装的算子，不改内核和权重。脚本尚未证明 v2 在目标帧可用或更快。只在主调度同意后独立运行。

## 接口与限制

现场只读回执 `exec-0000000000000946`、`exec-0000000000000948` 给出两个算子的 schema 和包内说明。A2 文档中 TND 的概览排除分页，详细约束又描述了 TND 分页的 KV 布局和逐请求 KV 长度，v1 与 v2 都存在这一矛盾。现有 v1 在此机器可运行。v2 首次真实调用仍可能被 CANN 拒绝，应按错误终止，不能更换布局或拆分请求来掩盖不兼容。

[独立插件](fia_v2_probe.py) 仅替换 `attention/attention_v1.py` 模块内的设备适配器引用。第 994 行的单次打分已经取得真实 KV 视图、掩码、页表和长度。第 921 行的 v2 调用属于带 sink 的另一条分支。这里沿用无 sink 的原生 A2 路径和 v1 的两个窗口默认值，不启用滑窗、量化、拆分、批次不变模式或额外的 KV 写入。图捕获、草稿模型、纯解码、纯预填充沿用原始调用。

- A 调用 `BaseDeviceAdaptor.npu_fused_infer_attention_score`，走 `device/device_op.py` 第 175 行起的 v1 实现。B 调用 `torch_npu.npu_fused_infer_attention_score_v2`。输入共享同一组实际 TND 张量，头数 6/1，维度 256，比例 0.0625，`sparse_mode=3`、`inner_precise=0`。Q 保持累积长度，分页 KV 保持逐请求长度，读取实际页宽，不拷贝 KV。
- 每步 16 次混合调用，轮换抽取一层，奇偶步分别执行 ABBA 和 BAAB。先记录同一流的五个边界事件，再同步、校验所有输出缓冲相互独立、按 int16 比对 BF16 所有位。始终将第一次 A 的原有返回值送回模型。其余层在 sample 模式下只执行 A，在 full 下执行 AB 并校验。每步一次刷新，失败立即记录和终止。首个混合步只校验与预热。
- 审计要求四秩严格同序、每步 16 项、同一组长度和页宽、原生服务日志中每个混合步均能对应、插件摘要及进程退出码正确。少于 4 个预热后混合步不汇总延迟。其余分别报告各秩 AB、BA 的事件耗时及每对 B/A 耗时比例的中位数，低于 1 表示该组 B 耗时较短。两种顺序不一致时不能作提速结论。事件可能受缓存、主机下发和流等待影响。禁止累计四秩耗时或把影子验证的 HTTP 时间作为吞吐收益。

## 复核

在本目录运行 `python -B test_fia_v2_probe.py`。CPU 测试覆盖调用顺序、保留原生返回、正负零位差、异常参数、四秩及服务独立核对和缺步拒绝。将插件、两个 JSON 和审计脚本与 [mp_run.py](../mixed_q38_20261218/mp_run.py) 置于同一私有工作目录。不得与 direct、mixed_time 或其他插件同时启用。按主调度的独立阶段使用已冻结的 Q32 入口，保留各自的唯一输出目录。

```sh
python3 -B mp_run.py plan "$HELPERS" fia_v2_sample.json
python3 -B mp_run.py plan "$HELPERS" fia_v2_full.json
# MAIN 使用当次有效的 owner、窗口和运行环境调用下列单个诊断
python3 -B mp_run.py run "$HELPERS" fia_v2_sample.json
# 外层收尾并记录 exit_code 后审计
python3 -B audit_fia_v2.py "$STAGE/candidate"
```

样本通过且四秩两种顺序都有可复核的局部优势，再用独立新阶段换成 `fia_v2_full.json`。若任一调用不支持、出现位差或没有稳定优势，停止本路径。全量逐位通过仍只证明已覆盖的同帧结果，不能代替真正接管后的长程正确性与关闭诊断的配对测试。该运行器冻结的是 Q32，不能外推至 Q64。
