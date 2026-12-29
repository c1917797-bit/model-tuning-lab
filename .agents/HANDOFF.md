# Weave 接续 · 2026-12-29

两档最终目标为 Qwen3.8-27B BF16、vLLM 与 vLLM-Ascend 0.30.0、TP4 原生 PC+MTP3，仅 B 加载独立插件。Q32、Q64 分别为 32K、64K 输入，固定输出 512，BS32 同时放行。两档各三轮正式配对整模输出吞吐增益中位数 ≥15%，精度不下降。每档 LongBench v2 全量 503 题与达到目标长度的子集分别比较答对数，均要求 B ≥ A。

保留原数值与状态门槛，分别报告同调度原生逐项重算、自由调度逐 token 差异、逐题回退、实际缓存和算法命中。MTP1 旧成绩按原协议留档，不纳入本轮。详见[两档验收表](INFERENCE_GOAL.md#两档分别验收)和[共同协议](INFERENCE_GOAL.md#共同协议)。

## 0. Status

当前只推进 [q38_weave 0.3.1rc1](../projects/qwen36-paper-portfolio/README.md)。两档均未签收。本文只记录交接时的事实，查询现场后再判定运行状态。

## 1. North Star

以[现行验收协议](INFERENCE_GOAL.md)为准。一个独立 wheel 覆盖两档。原生组无插件，实验组只增加该 wheel，分别核对真实缓存、草稿、命中和回退。

## 2. Current Focus

先核对候选四秩投影、残差输入与 GDN 直写。64K 重点排查 7,202 行、切分宽度 2,304 的混合批。尚不能把旧版的失败或通过直接算到候选上。

## 3. Recent Progress

以下两项均为 **0.2.0 在 PC+MTP3 上的复测**。

- 32K 投影检查通过，GDN 回退。首轮原生 118.0431、旧版 128.6572 输出 token/s（+8.99%）。两臂共命中相同数量的缓存 token，但请求 19 和 27 分配不同。仅作诊断，见 `pc3-stage373/q32-r1.diagnostic.json`。
- 64K 第 89 个投影帧四秩均从检查项 123 开始失败，首个输入差异在 126。保留失败，不按连接超时重发。

## 4. Current Action

yyp 本次执行根为 `weave-48h-20261228T132024Z.8wVouQnw`。原生 A 与旧版复测在 `pc3-stage373`。0.3.1rc1 在 `pc3-stage376`，主队列为 `priority378`。不混用两个目录的 B。开源题库和两档输入摘要已准备。

旧版 64K 失败后，`pc3-stage373/native379` 仅在候选本档数值通过后补原生 A。按档达到性能要求后，`pc3-stage376/quality378` 复用有效 A 并补候选 B。完整日志名为队列名加 `.queue.log`。这些是恢复入口，不能据此认定已完成测试。

## 5. Next Actions

核实已有数值回执与各轮缺项，同条件 A 可复用。每档独立补齐三对，达标后仅补对应 LongBench v2 缺项。若出现差异，保留首错、同序原生重算与独立自由调度证据，改动版本另记哈希。

## 6. Validation Commands

在仓库根执行 `python3 -B scripts/check-task-ledger.py`、`python3 -B scripts/test_inference_goal.py`、`bash scripts/validate-mst.sh`。这些检查不产生整模结论。

## 7. Do Not Do

不代用旧协议结果，不修改冻结包、不将实验标签作为正式发布，不读取私有题库。不得覆盖、重发已完成作业，不能将其他会话的算子优化计入本项目。

## 8. Recovery / Resume Commands

在上述执行根先看 `tail pc3-stage376/priority378.queue.log` 和 `tail pc3-stage373/paired375.queue.log`。核对启动标识、进程、MAIN 和各自的回执。设备授权只到本窗口的实际截止时间。后续只更新本页现状和[任务表](TASKS.md)对应行，长日志进实验记录。查旧结论见[历史索引](history/20261229/README.md)。
