# 两档 GSM8K 全量对照与三轮计时入口

[当前目标](../../../../.agents/INFERENCE_GOAL.md) · [本次回执](../../../../.agents/experiments/exp-20261224-tokenweave-q32-gsm8k-complete.yaml) · [插件安装](PAPER150.md) · [64K 原始对照](PAPER157.md) · [部署预检](PAPER160.md)

截至 2026-12-24 05:36 UTC，yyp 的四张 910B4，物理 2–5，TP4，Qwen3.8-27B BF16，vLLM 0.30.0+empty、vLLM-Ascend 0.30.0，原生 MTP1、APC、FULL_DECODE_ONLY。A 使用安装版。B 只增加对应部署的独立 wheel。两档分别执行并保留原始回执，题目重合，不能把两个部署加在一起扩大样本量。

## GSM8K 两档完整配对均通过

| 部署 | 原生 | 插件 | 损失百分点 / 相对损失 | 原对变错 / 原错变对 | 逐题 ID 相同 | 每组输出 token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32K | 1,249/1,319，94.6929% | 1,249/1,319，94.6929% | 0 / 0% | 0 / 0 | 1,319/1,319 | 486,489 |
| 64K | 1,249/1,319，94.6929% | 1,249/1,319，94.6929% | 0 / 0% | 0 / 0 | 1,319/1,319 | 486,489 |

两档均按原题长度、关闭思考、单并发贪心、正常 EOS、最多生成 2,048 个 token。每组有 58 题解析后答错，12 题截断未解析，全部计入分母。两种历史 1% 容差均通过。单并发没有触发混合预填充，不能据此签发整套无损证明。

| 32K 新增题号（从零编号） | 原生 UTC | 插件 UTC | 两组各答对 | 每组输出 token |
| --- | --- | --- | ---: | ---: |
| 1024–1151 | 03:24:50–03:46:50 | 03:52:08–04:14:16 | 121/128 | 50,079 |
| 1152–1279 | 04:19:34–04:40:43 | 04:46:01–05:07:08 | 123/128 | 47,545 |
| 1280–1318 | 05:12:27–05:21:06 | 05:26:23–05:35:07 | 37/39 | 14,503 |

六次退出码均为 0。第 009 片 B 的监控连接中断后，按服务 PID 2564162 和启动时钟 714494584 确认第 119 题仍在推进。未重发请求。逐片检查服务终态、启动参数、响应和评分证据，最后用 [cohort156](cohort156.py) 从原始记录独立汇总 11 片。

## 交付剩余事项

- 64K HumanEval 已配对 164 题，均答对 160 题。64K MMLU 已配对 256/14,042，两组输出全等，首行判分均为 6/256，有 248 题未解析。保留[计分诊断](PAPER160.md)，不更换冻结规则。64K 第 015 片因预留不足未启动。
- S158 于 05:35:18 UTC 正常结束，S161 于 05:35:30 进入 32K HumanEval 第 011 片等候。继续在 [S161 的剩余时间约束](PAPER161.md) 内执行。原窗口截止 09:03:02 UTC。
- 两档原历史单轮 132.2829 → 146.2354（+10.55%）、37.8175 → 43.7179（+15.60%）token/s，较 10% 目标分别有 0.558 与 19.087 秒余量。自由调度 22/32、5/32 请求逐 token 一致，[受控验证](PAPER156.md)单列。正式各 **0/3**。

## 如何执行与复核计时

[执行入口](run162.py)复用 S160 的同一套启动参数、独立插件和 HTTP 采集。原 MAIN 的顶层文件校验未递归覆盖客户端和插件明细。现在服务退出后计算整棵运行目录的内容摘要，并把摘要写到 MAIN 已校验的标准输出。计时区间不包含摘要计算。离线评分检查六个独立目录、运行身份、退出状态、插件实际命中、原始流、压力和缓存记录。逐轮计算吞吐、TTFT、TPOT、E2E、绝对差与相对变化。增益中位数按整数纳秒比值判断。自由调度输出差异另列，性能通过不会自动签发无损证明。

授权和独立验证满足后，MAIN 按阶段使用标签 tw-q32-r1-a 等，每次一个槽位。下面的 run 仅为 **MAIN 内部** 的子命令，不在普通 shell 直接上卡。D 为当前证据根，P 为部署预检目录，K 为 32 或 64，PROOF 是外部独立准入证据，SHA 为其已核实的摘要，KEY 来自对应 plan.json 的 slots。每档独立评分，提供按轮次 A、B 排列的六个完整 MAIN 输出目录。新窗口须重新核对相应的部署、授权与路径。

```bash
/usr/bin/python3.11 -B run162.py run "$D" "$K" "$P" "$PROOF" "$SHA" "$KEY"
/usr/bin/python3.11 -B run162.py report "$D" "$K" "$P" "$PROOF" "$SHA" "$A1" "$B1" "$A2" "$B2" "$A3" "$B3"
```

[原机离线复核](validate162.py)覆盖 12 份部署，核实单独的预检计划不能充当独立证明，重读四个历史服务的 136 条响应（含预热），确认旧客户端记录不能冒充正式轮次。本地 114 项测试通过，原机 5 项测试通过。服务启动、异常回收与汇总的单元测试使用模拟服务及计时。新入口尚未在 MAIN 下真实启动模型，未产生正式性能数据。

在 yyp 仓库根目录执行以下命令复核已封存数据。命令仅创建隔离的离线检查目录。

```bash

set -euo pipefail
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export PYTHONDONTWRITEBYTECODE=1
F="$PWD/projects/qwen36-paper-portfolio/tools/tokenweave_20261218"
D=/home/chicaihong/ascend/qwen36-resume.61jWrLqC/execution-20261202T131927Z/continuation-7d-20261217T090302Z/hypic-c16-v030.ij5eJbRr
W="$D/tw151-q32.5V4GBBzv"
Q="$D/tw156-verified.r7iAbLnJ/result.json"
R="$D/tw142-verified-014.R4uyC491/result.json"
echo "3ede794ad2b4dbdd75af5d4e7a08da62a8054815356d27b80633599ed7684064  $Q" | sha256sum --quiet -c -
echo "b2a3243e7fdc0c4b9127ffb28f45c3a22a3b716361af1bfe69aecbe8b85f1f60  $R" | sha256sum --quiet -c -
cd "$W"
PYTHONPATH="$W:$F" /usr/bin/python3.11 -B -m cohort156 "$D" 11 | cmp - "$Q"
cd "$F"
/usr/bin/python3.11 -B cohort144.py "$D" 15 --diagnose | cmp - "$R"
X="$D/tw162-check.PfKfuhc8"
(cd "$X" && echo "789ecaafd079184d182cb700459d8baa90744e926282e8dd2791a852387ee932  SHA256SUMS" | sha256sum --quiet -c - && sha256sum --quiet -c SHA256SUMS)
for f in run162.py validate162.py test162.py; do cmp "$X/$f" "$F/$f"; done
umask 077
Z=$(mktemp -d "$D/tw162-verify.XXXXXXXX")
cd "$F"
P="$D/tw160-preflight.SNAKLqFd"
for k in 32 64;do
/usr/bin/python3.11 -B - "$F" "$D" "$k" "$P" "$Z/q$k" > "$Z/$k.json" <<'PY'
import sys,runpy
sys.path.insert(1,sys.argv.pop(1))
runpy.run_module("validate162",run_name="__main__")
PY
done
/usr/bin/python3.11 -B - "$F" <<'PY'
import sys,unittest
sys.path.insert(1,sys.argv.pop(1))
unittest.main(module=None,argv=["", "test162"])
PY
for k in 32 64; do cmp "$X/$k.json" "$Z/$k.json"; done
```
