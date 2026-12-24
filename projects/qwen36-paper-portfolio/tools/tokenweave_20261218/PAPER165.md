# 两档 MMLU 首批结果及跨窗口复核

[目标](../../../../.agents/INFERENCE_GOAL.md) · [逐批回执](../../../../.agents/experiments/exp-20261224-tokenweave-mmlu-dual-window.yaml) · [插件和安装方法](../../plugin/q38_weave/) · [全量 GSM8K 和 HumanEval](PAPER164.md) · [评分差异](PAPER159.md)

截至 2026-12-24 08:45:27 UTC，yyp 的 Qwen3.8-27B BF16 在 910B4 物理 2–5 卡上各完成 256/14,042 题。两套部署分别运行原生 A 和仅增加对应 wheel 的 B。原生栈为 vLLM 0.30.0+empty、vLLM-Ascend 0.30.0、TP4、MTP1、APC、FULL_DECODE_ONLY。32K 和 64K 是部署档位，MMLU 使用原始题长、单并发、贪心、关闭思考、正常 EOS、最多输出 2,048 个 token。

| 部署 | 原生答对 | 插件答对 | 损失百分点 / 相对损失 | 原对变错 | 每侧输出 token | 全文、ID、结束原因均相同 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32K | 6/256 | 6/256 | 0 / 0% | 0 | 117,139 | 256/256 |
| 64K | 6/256 | 6/256 | 0 / 0% | 0 | 117,139 | 256/256 |

冻结首行规则仅解析出 8 题，其中 6 题正确。其余 248 题未解析。两侧各有 4 题触达长度上限，题号为 1536、1553、1569 和 1656。独立的 S159 末行诊断在两档各侧均为 214/256，21 题未解析。保留首行结果，不合并两种规则。两个部署使用同一批题，不能把它们相加为 512 道不同题。

本次原始记录的混合预填充步数均为零。结果仅说明这批单并发请求未见回退。BS32 自由调度的差异仍需单独解决，两档正式性能配对均为 0/3。历史单轮实测见 [S157](PAPER157.md)。

## 进度与容量

| 批次 | 32K A / B 用时（秒） | 64K A / B 用时（秒） | 各组输出 token |
| --- | ---: | ---: | ---: |
| 013 | 2,090 / 2,096 | 2,097 / 2,099 | 84,566 |
| 014 | 977 / 977 | 970 / 968 | 32,573 |

旧窗口最后一组于 08:44:50 UTC 完成配对并释放四卡。S164 控制器已在等待，两档下一批均为 015。新窗口为 12 月 24 日 09:03:02 至 26 日 09:03:02 UTC。每档剩余 108 个批次，共 432 次四卡运行。要在 48 小时内完成，平均每次最多 400 秒，尚未扣除等待和复核。前八次平均约 1,534 秒。后续学科输出长度不同，无法据此外推确定完成时间。

## 在 yyp 仓库根目录复核

[离线脚本](mmlu165.py)逐批核对计划、实例、工作进程、请求、响应、终止和原判。只接受从 013 起连续且每批只存在于一个窗口的已完成配对。以下命令重算截至 014 的两份结果，和当时保存的文件逐字节比对。此处 013、014 全在旧窗口。续跑后复核更多批次时，将最后一个参数改成对应档位最新的连续已完成批次，单独保存新结果。

```bash
set -euo pipefail
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 PYTHONDONTWRITEBYTECODE=1
F="$PWD/projects/qwen36-paper-portfolio/tools/tokenweave_20261218"
D="/home/chicaihong/ascend/qwen36-resume.61jWrLqC/execution-20261202T131927Z/continuation-7d-20261217T090302Z/hypic-c16-v030.ij5eJbRr"
W="$D/tw151-q32.5V4GBBzv"
Y="$D/tw142-queue.utN3uESI"
N="/home/chicaihong/ascend/qwen36-resume.61jWrLqC/execution-20261202T131927Z/continuation-48h-20261224T090302Z.xcQBvQAK"
A="$D/tw165-pair.6T2HJ2ov/result.json"
B="$D/tw165-audit.q07KOqln/q64.json"
echo "abfb5e34e47cd2dbfe414c41c097abcfb62401f90a60a1bf1b7bf5b89cd44f72  $A" | sha256sum --quiet -c -
echo "93e257f1d56ed7413295cd2664bd1e47d2a1b1c39d494a42eeace44d64e71d22  $B" | sha256sum --quiet -c -
(cd "$W"; PYTHONPATH="$W:$F" /usr/bin/python3.11 -B -m mmlu165 32 "$N" 14 | cmp - "$A")
(cd "$Y"; PYTHONPATH="$Y:$F" /usr/bin/python3.11 -B -m mmlu165 64 "$N" 14 | cmp - "$B")
(cd "$F"; /usr/bin/python3.11 -B -m unittest test165)
```
