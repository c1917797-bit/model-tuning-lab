# TokenWeave 与 ALT 三片的自由调度和预填充诊断

参照[两档本周目标](../../../../.agents/INFERENCE_GOAL.md)，沿用[三片部署与原生对照](MIXED21.md)。环境为 yyp 910B4 物理 2–5，TP4，Qwen3.8-27B BF16，vLLM 与 vLLM-Ascend 0.30.0、MTP1、APC、FULL_DECODE_ONLY。输入按档位冻结，输出每条 512 token，2 次预热和 32 个同时放行的计量请求。各阶段由 MAIN 独立检查并释放，跨任务轮转。以下为诊断，未增加正式配对数。

## 64K 三片共同入队

[wave22.py](wave22.py) 重开 64K 已有的原生有序观察组 `tw19-wda.LnOJYWUo`，独立复核三片核验组的 205,632 个边界检查，另启三片 Bobs `tw22-w64.XOqBA54W`。复用[原始入口](alt_wave.py)的 API 与引擎准入钩子，两臂保留相同客户端屏障、服务端共同排序和观察开销。三片使用与自由计时相同的四份插件源码。没有改变 HCCL 策略。

- 预热 2/2，计量 **32/32** 完整输出相同，实际入队顺序与采样布局相同。16,384 个 token 的步号、槽位、偏移、角色均对齐，8,659 次草稿和接受判定均相同。272 个符合投影条件的混合步，行数均在历史核验范围内。无抢占，实际采样并发峰值 11。
- 原始三片自由计时仍为 **4/32**，原生自由重跑也仅 4/32。有序结果表明在这一组到达和实际布局下能恢复完整序列，不能证明所有调度都无损，也不能据此将所有自由首差归因于排位。
- 旧模板生成的 ENTRY_PLAN 内 launcher_sha 指向 alt_wave.py。外层 wave22.py 的摘要另列在[索引](../../../../.agents/experiments/exp-20261219-tokenweave-invariance.yaml)和复核脚本中。入口只因计量不全或遗漏行数返回 2，复核脚本另强制检查两个预热响应。保留当时文件不覆盖。

## 自由调度的观测方案

[Detent](https://arxiv.org/abs/2611.10611)分析内核选择的批相关参数，[CoRun](https://arxiv.org/abs/2608.14376)分开考虑预填充与解码形状，[Vosti](https://arxiv.org/abs/2609.38981)要求对应位置的 logits 逐位可复现。这里借用它们区分执行布局与数值变化的思路。没有启用隔离预填充、固定形状解码、排序、历史 token 引导或参数放宽。

[first22.py](first22.py) 仅在两臂共用[观测器](first22_probe.py)。原生 Aobs 不挂候选，Bobs 增加原有三片插件。采集 rank 0 的最后预填充行隐藏向量和原始 logits 的位摘要、最高两项的间距、真实选择。保留原始 sampler 一次调用。通过四个 rank 的轨迹对齐全部首发、MTP 和 HTTP 事件。原始分数在采样处理前取得。实际选择与处理前排名分列。观测有额外设备读取，不归入性能。只导出计数和相等性。原始输入、权重及运行记录均留在原机。

## 复核

在原机本目录使用如下命令，复判不分配设备。每项需有唯一的完整目录和原始退出回执。运行阶段分别使用新的唯一标签并由共享 MAIN 准入，禁止覆盖旧证据。

```bash
export D=/home/chicaihong/ascend/qwen36-resume.61jWrLqC/execution-20261202T131927Z/continuation-7d-20261217T090302Z/hypic-c16-v030.ij5eJbRr
R=$(dirname "$D")
bash recheck22.sh w64
cd "$D/tw19wd"
opts=(--helpers "$D/pressure02" --frozen "$D/natural-q64.QArrOr70/private/frozen.json")
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
python3 -B wave22.py plan "${opts[@]}"
python3 -B first22.py plan Aobs "${opts[@]}"
```

对应 MAIN 载荷将 plan 改为 run，使用绝对脚本路径。自由 Bobs 需另传 `--control "$R"/tw22-fa.*` 指向本轮完整 Aobs 目录。重新执行时替换为新目录。audit 单独传 `--owner` 复查各阶段。
