# 短输入 Prefill 改动的四组对照

[上次独立复核](SWITCH_GDN_HOLDOUT.md)中，5 个输入 token 的输出吞吐上升，平均解码间隔也上升。维持原生。本次重用原提示诊断波动、分派和省略填充行的影响，不能作为新的独立留出集。所有对照仅用随机权重的微型 Qwen3Next（141,376 参数），本地单线程 CPU，FP32，批量 1，Torch 2.8.0+cpu，Transformers 4.57.6。

## 预先固定的比较方法

[调度和判定](../scripts/switch_gdn_controls.py)固定四组。同一进程内四个独立实例核对权重和存储，轮换实例位置。各实例在计时外装载一次，按开关选择是否激活。分派对照与原候选的运行逻辑只差[一行循环边界](SWITCH_GDN_PLACEBO.md)。

| 编号 | 组 | 路径 | 比较 |
|---|---|---|---|
| 0 | native | 原候选关闭，原生 | 主参考 |
| 1 | repeat | 对照关闭，原生 | 相对 0 检查原生波动 |
| 2 | placebo | 对照开启，执行完整递归 | 相对 1 检查分派与私有调用 |
| 3 | patched | 候选开启，命中时跳过填充行 | 相对 2 检查少算行，相对 0 看整体效果 |

- 5、63、64 个输入 token 各两条原提示，分别生成 4、16 个 token。64 时两包必须回退，保留分派检查。模型位置上限 128，输入加输出超过示例服务上限 64 的组合只检验直接调用。
- 4 个独立工作进程，每组输入输出长度在每个进程内有 2 条提示，每条 4 轮。按 0132、1203、2310、3021 的顺序轮换，平衡位置和相邻顺序。每个长度组合 32 个四组配对块，每一对先后各 16 次。合计 192 个块，768 次预热和 768 次无探针计时。仅含模型前向及贪心选词。
- [工作进程](../scripts/switch_gdn_control_worker.py)另做 96 次带探针的 16 步采样，核验逐层输出、缓存、logits 和生成 token，前 4 步须匹配上轮。核验启用、禁用、命中、回退、恢复、移除临时运行包和干净进程重启。阶段份额以跟踪的 GDN 窗口为分母。
- 配对变化取逐对候选值除以参考值减 1 的中位数。吞吐增大有利，首 token 和平均解码间隔缩短有利。保留改善次数、中位绝对偏差、两种顺序、各进程及各提示的中位数。不同对照的中位数不可相加减来分摊成本。
- 命中组要求整体吞吐至少 22/32 次改善，且按顺序、进程、提示各自分组后全部正向，各分组两项时延均无回退。整体吞吐变化还需高于原生重复的绝对中位变化与中位绝对偏差，且相对完整计算的各分组吞吐均须改善。即使满足也只允许提议新输入复核。禁止据此开启补丁、写入服务先验、推断真实模型质量或 NPU 收益。

## 本地执行

在仓库根目录用[诊断入口](../scripts/switch_gdn_diagnose.py)回放历史证据并核对源码。私有输入、原始计时、运行包与成本记录保存在仓库外。首次采集用新目录。已有目录只读复核，保留失败记录。

~~~sh
python -B -X utf8 scripts/switch_loop.py gdn-controls --probe ../tiny-hybrid --study ../tiny-study --feedback ../feedback --screen ../gdn-screen --holdout ../gdn-holdout --out ../gdn-controls
python -B -X utf8 scripts/switch_loop.py gdn-controls --probe ../tiny-hybrid --study ../tiny-study --feedback ../feedback --screen ../gdn-screen --holdout ../gdn-holdout --replay ../gdn-controls
~~~
