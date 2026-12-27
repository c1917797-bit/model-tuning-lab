# S215　失分分片的自由排批实验收尾

[原机回执](../../../../.agents/experiments/exp-20261227-tokenweave-free-64.yaml) · [汇总验证器](proof215.py) · [前四组与跨档复核](PAPER214.md) · [正式全量 MMLU](PAPER211.md) · [正式计时](PAPER206.md)

2026-12-27 02:48 UTC，yyp 的 910B4 物理 2–5 卡，TP4，Qwen3.8-27B BF16，vLLM 与 vLLM-Ascend 0.30.0。A 为原生 MTP1、APC、FULL_DECODE_ONLY，B 仅加载统一版 q38_weave 0.2.0，D 在 B 上额外加载自由入批实验钩子。精度任务使用原题长、贪心、关闭思考、正常 EOS 和最多 2,048 个输出 token。32K 和 64K 表示部署档位。

## 正式版精度队列

S209 之前十份分片回执均已离线重读，两个部署各完成 GSM8K 前 384/1,319 道的复核。每档 A、B 均答对 366 条（95.31%），两侧 140,316 个输出 token、文本、停止原因一致。单并发未触发混合预填充。每档还需 935 条。HumanEval 每档 160/164，与原生相同。复核期间 32K 第 003 组在运行。未将未封存数据计入。首次启动离线复核时误提交此前的输出文本，shell 在日期行退出。修正调用后两项离线复核均返回 0，未重启服务。

## S211 与 S212 的七个分片

仅包含各档所有冻结首行失分所在的分片。分档计算，两个部署存在重合题目。每组统计均以相同的本档 A 作为参照。S212 五份审计逐份重算，前四组与 S214 相同，最后一组已核对退出和完整响应。

| 档位 | 组号 | 题数 | 原 A/B 不同 | D 消除 | D 新增 | D 残留 | A/D 全等 | D 冻结失分 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 32K | 014、017、071、116、122 | 1,626 | 147 | 112 | 3 | 35 | 1,588 | 15468、15478 |
| 64K | 017、116 | 768 | 149 | 149 | 0 | 0 | 768 | 无 |

64K 第 116 组 D 的 384 条、148,870 个输出 token 与 A 一致，所有观测步骤匹配，含原先失分的第 14735 题。第 017 组同样全等，含第 2122 题。第 116 组记录了 23 个混合事件和 0 次直接写入，12 次后续轮询未触发主动补收。不能据此将改善归因于等待或直接写入。D 的数值探针未开启。

**D 未通过双档无损验收，未合入交付包。** 64K 这两个分片的 149 条只占正式全量 845 条分歧的一部分。D 对另外 13,274 道题没有全量结果。正式版 MMLU 仍为 32K 五次、64K 两次原对变未判。正式吞吐中位数 +11.57% 和 +15.50% 仅适用于 B。

## 后续控制实验

[第 122 组的独立原生对照](native215.py)已完成两套输入计划检查，已登记等待 S209 释放。两个阶段分别复现 D、B 的排批，不改变已测的服务。全组按原顺序执行 90 题，第二包首序号 15467，预填充人数分别为 1、29、2 和 1、28、3。只给受控服务提供输入分组和提示摘要，原生计算路径不加载 q38_weave。控制入口沿用 S191 的输入门控，匹配候选实际 KV 632,320 token，记录与原始 A（654,270）的差异。

必须先检查运行身份和 MAIN 终态，再逐项比较各步、每条完整输出 ID、文本和停止原因。若原生同序仍有分歧，定位第一处输入与计算依赖。若均复现，保留自由入批失败，避免继续通过加长等待拟合某一次原生时序。此实验不回填分数或计时。每阶段单独准入和释放，禁止重启已登记的控制器。

## yyp 离线复核

在工具目录执行，完整输入和输出只留在 yyp。

```sh
set -eu
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
B=/home/chicaihong/ascend/qwen36-resume.61jWrLqC/execution-20261202T131927Z
L="$B/continuation-48h-20261226T090302Z.78m6y5ZG"
v="$B/e2e-48h-20261226T102424Z.2xVT5rEr/tw202-review.tsc8inyD"
J="$L/tw215-check.GyBahmu2"
T="$L/tw215-summary.sVPufUev"
Q="$L/tw215-native.mrwEzs3X"
echo "6a3c5bd8f93de3b6a31c01095e6e6fad7eab44fac78c2a2928b33877cde02978  $J/serial.json" | sha256sum --quiet -c -
echo "ad9afedf38ad6359a2b379bef99e98ad013c12e651552d2891b8f3f080622c97  $J/cross.json" | sha256sum --quiet -c -
echo "d03930bdaf9c3bf11c3a5637e5324788bc3377c50c05fae70d2adb60dbaab144  $T/report.json" | sha256sum --quiet -c -
python3.11 -B review209.py "$L/tw209-serial.TRU5Lrmx" 10 | cmp - "$J/serial.json"
python3.11 -B cross213.py "$L" "$v" 5 | cmp - "$J/cross.json"
python3.11 -B proof215.py "$L" | cmp - "$T/report.json"
cmp native215.py "$Q/native215.py"
(cd "$Q" && sha256sum --quiet -c launch.sha256 && tail -4 queue.log)
```
