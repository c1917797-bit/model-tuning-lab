# 64K 的 27 条长程分歧可由原生服务重现

[当前目标](../../../../.agents/INFERENCE_GOAL.md) · [本次回执](../../../../.agents/experiments/exp-20261223-tokenweave-q64-order-result.yaml) · [插件及启用方式](PAPER150.md) · [对照设计](PAPER154.md)

在 yyp 物理 2–5 的四张 910B4 上，原生服务独立生成的 32 条输出与 [64K 计时插件](PAPER53.md) 全部相同，共 16,384 个 token。与原自由原生组相比，27 条分歧的首个不同位置全部重现，直到第 512 个 token 的输出也与插件相同。同一原生算法在不同入场和缓存条件下可以产生这些差异。单次控制同时对齐次序与容量，无法分开估计两者各自的作用。

## 长程证据

Qwen3.8-27B BF16，vLLM 与 vLLM-Ascend 0.30.0，TP4，原生 MTP1、APC、FULL_DECODE_ONLY。每请求 65,536 输入、512 输出，32 路并发，另有两次预热。[入场次序](timeline153.py)由计时插件的首包次序推定。原生模型按输入摘要入场，未提供任何答案、草稿或状态。原生自然容量 735,281 token，此次用 892 块对齐插件的 709,817 token。控制含观察器，无正式计时资格。

| 检查 | 结果 |
| --- | --- |
| 预热、主测输出与插件完全一致 | 2/2、32/32 |
| 分包宽度全程与插件相同 | 32/32 |
| 原生重算每步预填充和生成的请求数、行数与插件吻合 | 942/942，其中混合 288 步 |
| 对比原自由原生，重现首差和后续完整输出 | 27/27 |
| 原生控制采样与缓存记录 | 17,408 个已提交位置，769,024 份缓存摘要 |

2026-12-23 UTC，16:56:44 获 MAIN 准入，17:12:31 服务退出，调度与审计退出码均为 0。重新列举全量文件，核对清单、输入、原始响应、四秩顺序、模型参数、部署环境和 wheel。重新生成的计划和审核结果均与封存文件逐字节相同。

原始自由 A/B 仅 5/32 全等，保留该结果。原始计时未采集完整内部状态，以上缓存摘要仅来自受控原生，不能声称已逐项对齐原计时的内部状态。使用相同五个算法模块的 [S41/S50 对照](PAPER154.md) 已独立验证另一批次顺序下的采样状态和活动目标缓存写回，区分两次覆盖范围。32K [已完成同序独立生成](PAPER152.md)，内部状态对照尚待核验。两档均未证明任意自由调度下逐 token 一致。

## GSM8K 原题单并发

2026-12-23 16:52:18 UTC 从原始回执重新核验 64K 前八片。第八片原生 15:41:59–16:03:03，候选 16:30:21–16:51:33，均退出 0。题号从 0 开始。两边关闭思考，贪心，正常 EOS，最多 2,048 个输出。服务按原题长度处理。

| 部署及题号 | 原生 | 插件 | 原对变错 | 逐题输出 ID 全等 | 各自输出 token |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32K，0–127 | 122/128 | 122/128 | 0 | 128 | 49,517 |
| 64K，0–895 | 847/896 | 847/896 | 0 | 896 | 326,732 |
| 64K，896–1023 | 121/128 | 121/128 | 0 | 128 | 47,630 |
| 64K，0–1023 累计 | 968/1,024 | 968/1,024 | 0 | 1,024 | 374,362 |

两档样本互有重合，不合并计分。两档已配对部分损失均为 0 个百分点，相对损失 0%。64K 两组得分均为 94.53125%，另有 47 道已解析但答错、9 道截断未解析。第八片两组各 24,397 步，含退场请求。四个候选 worker 和 692 次权重格式往返通过核验，混合步为零，不能据此推断混合批无损。GSM8K 32K 还剩 1,191 道，64K 还剩 295 道。HumanEval 164 道、MMLU 14,042 道的全量精度仍待核验。

## 交付判定

下表保留无诊断单轮，BS32 同时放行，固定输出 512。延迟按原生均值的相对下降列示。余量为原生墙钟除以 1.10 再减插件墙钟。原生为已安装的 0.30.0，候选仅加相应插件。

| 档位 | 输出 token/s 原生 → 插件 | 吞吐增益 | TTFT 降低 | TPOT 降低 | E2E 降低 | 余量 | 正式配对 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [32K](PAPER26.md) | 132.2829 → 146.2354 | 10.55% | 13.02% | 8.39% | 10.33% | 0.558 s | 0/3 |
| [64K](PAPER53.md) | 37.8175 → 43.7179 | 15.60% | 14.10% | 15.91% | 14.72% | 19.087 s | 0/3 |

单轮通过任务精度启动线。终验仍须两档各三轮正式配对增益中位数 ≥10%，且通过原数值、状态、长程及任务精度要求。不得合并两个不同构建的精度。设备授权最晚到 2026-12-24 09:03:02 UTC，剩余时间无法跑完当前协议的所有分片。保留逐片进度。

## 原机离线复核

在相同环境执行。以下命令只读取原机回执，不启动模型。原始输入、输出和私有制品留在 yyp。

```bash
set -euo pipefail
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
D=/home/chicaihong/ascend/qwen36-resume.61jWrLqC/execution-20261202T131927Z/continuation-7d-20261217T090302Z/hypic-c16-v030.ij5eJbRr
G="$D/tw153-native.ppfLYx8Q"
O="$(dirname "$D")/tw153-q64.iT6iv7O4"
cd "$G"
echo "e6255b98baef02958b2037f3797ccbfafddb7cbaf34006fe6e5829fce39ea31e  launch.sha256" | sha256sum --quiet -c -
sha256sum --quiet -c launch.sha256
echo "4cca00e13c02c5e3aec5c3902a9cdde18bdd42dff5c9d6f2d130808678fea7f7  owner.evidence" | sha256sum --quiet -c -
echo "4a7bf205900504194a7782763780af6c1e421b5fb06ed909c360bd0e269abb29  audit.json" | sha256sum --quiet -c -
(
  cd "$O"
  sha256sum --quiet -c SHA256SUMS
  sha256sum --quiet -c "$G/owner.evidence"
  find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | cmp - "$G/owner.evidence"
)
export PYTHONPATH="$D/tw41-cache.7FXX4Eoi:$D/tw38-oracle.PYEzbwtI:$D/tw19wd:$D/tw22paper"
python3 -B native153.py plan | cmp - plan.json
python3 -B native153.py audit "$O" | cmp - audit.json
unset PYTHONPATH
R="$D/tw142-verified-007.VdkHMCTk/result.json"
echo "41198b62845ae25f6d2f4b00631cbc77a567cab4e590593e71b2c73cc1f4c272  $R" | sha256sum --quiet -c -
cd "/home/chicaihong/ascend/qwen36-resume.61jWrLqC/model-tuning-lab/projects/qwen36-paper-portfolio/tools/tokenweave_20261218"
/usr/bin/python3.11 -B cohort144.py "$D" 8 --diagnose | cmp - "$R"
```
