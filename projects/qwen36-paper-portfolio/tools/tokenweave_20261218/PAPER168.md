# 两档 MMLU 续期首批配对和判分恢复

[目标](../../../../.agents/INFERENCE_GOAL.md) · [本次回执](../../../../.agents/experiments/exp-20261224-tokenweave-recover-mmlu-scoring.yaml) · [评分差异](PAPER167.md) · [双窗口核对](PAPER165.md) · [续期入口与前两项全量](PAPER164.md) · [独立插件](../../plugin/q38_weave/)

截至 2026-12-24 10:08:19 UTC，yyp 的 Qwen3.8-27B BF16 在 910B4 物理 2–5 卡上各完成 384/14,042 题。TP4，vLLM 0.30.0+empty、vLLM-Ascend 0.30.0，原生 MTP1、APC、FULL_DECODE_ONLY。A 使用安装版，B 增加对应的独立 wheel。MMLU 使用原始题长、单并发、贪心、关闭思考、正常 EOS、最多生成 2,048 个 token。

| 部署 | 冻结原生和插件各答对 | 绝对 / 相对损失 | 原对变错 | 各自未解析 | 全等输出 token |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32K | 26/384 | 0 个百分点 / 0% | 0 | 355 | 147,434 |
| 64K | 26/384 | 0 个百分点 / 0% | 0 | 355 | 147,434 |

两档从 013 到 015 连续复核，每个部署的两组全文、token ID 和结束原因逐题相同。各侧累计 4 题触达长度上限，均在旧窗口。S159 末行诊断各侧为 309/384，53 题未解析。冻结首行评分未改。两档各剩 13,658 题，四组使用相同题目。只完成其中一侧时不计为配对。单并发没有触发混合预填充。

## 故障与处置

- 续期 015 批共 128 题。32K A 在 09:18:38 UTC 完成判分。64K A 于 09:33:54 释放，服务与调度均正常退出。S164 随后失败。评分器在同一解释器第二次构造 64K 传输配置，输入长度已经由 32K 适配到 64K，重复初始化触发 `transport drift`。原防护继续生效。
- 第一次离线恢复复用原始 A.json 和 owner，把配置绑定到同一份经核验的目录。A.score.json 已独占写入，随后记录日志访问了分数记录中不存在的 tokens 字段。保留首次异常，未覆盖该分数文件。
- [修复的评分入口](score168.py)只初始化一次，复用同一上下文重读相同响应。读取传输记录的 token 总数，与每题长度之和比较。64K A 在 09:36:17 重新计算的结果与已有分数文件相同。保留原始判分器、分词器重解码、四秩校验及原始证据摘要。
- [恢复控制器](resume168.py)确认旧控制器已退出、两档 015 原生均完整。原生组都没有重跑。按 MAIN 分阶段轮转，32K B 于 09:36:20 接入，09:51:55 配对完成。64K B 于 09:51:59 接入，10:07:42 配对完成。每个作业均生成 30,295 个 token，各答对 20 题。两个配对都通过后，10:07:45 自动接入 32K 第 016 批。恢复脚本只替换 64K 离线评分调用，模型运行与 MAIN 准入沿用原入口。

## 复核与接续

续期截止 2026-12-26 09:03:02 UTC。原 S164 目录中的 failure.json、queue.log 仅标记原来的失败，恢复后查看其子目录 tw168-restore.Hqlq5t7Z。核实 PID 2598326 和 /proc 启动时钟 716235866、当前阶段服务及终态，再判断任务是否继续。不要重新启动已经执行过的 015 恢复入口。以下命令在 yyp 仓库根目录执行，只读复核至 015 为止的结果。

```bash
set -euo pipefail
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 PYTHONDONTWRITEBYTECODE=1
F="$PWD/projects/qwen36-paper-portfolio/tools/tokenweave_20261218"
D="/home/chicaihong/ascend/qwen36-resume.61jWrLqC/execution-20261202T131927Z/continuation-7d-20261217T090302Z/hypic-c16-v030.ij5eJbRr"
W="$D/tw151-q32.5V4GBBzv"
Y="$D/tw142-queue.utN3uESI"
N="/home/chicaihong/ascend/qwen36-resume.61jWrLqC/execution-20261202T131927Z/continuation-48h-20261224T090302Z.xcQBvQAK"
X="$N/tw168-restore.Hqlq5t7Z"
A="$D/tw168-pair.DDzX5Ikp/result.json"
B="$D/tw168-pair.DsoibRkW/result.json"
(cd "$X" && echo "bfda2cd7b5f03e52ea3aede88f39478eb90641204c2e9f099e8324d7028ffbce  launch.sha256" | sha256sum --quiet -c - && sha256sum --quiet -c launch.sha256)
cmp "$F/score168.py" "$X/score168.py"
cmp "$F/resume168.py" "$X/resume168.py"
echo "d98e1aea71bc2bae2c61aa32c62d7fa6412b9cfac1a1ba2f66b9e4640aa95d87  $A" | sha256sum --quiet -c -
echo "25622849e74fe7365eea46a0d18022ec62411785b7ebef5fd56337f56f4ec050  $B" | sha256sum --quiet -c -
(cd "$W"; PYTHONPATH="$W:$F" /usr/bin/python3.11 -B -m mmlu165 32 "$N" 15 | cmp - "$A")
(cd "$Y"; PYTHONPATH="$Y:$F" /usr/bin/python3.11 -B -m mmlu165 64 "$N" 15 | cmp - "$B")
(cd "$F"; /usr/bin/python3.11 -B -m unittest test168 test165 test164)
cat "$X/identity.json"
tail -3 "$X/queue.log" | cut -c1-170
```

[历史计时](PAPER157.md)仍为 32K 单轮 +10.55% 和 64K 单轮 +15.60%，按 10% 计算余量分别为 0.558 秒和 19.087 秒。两档自由调度 22/32、5/32 全等，三轮正式计时各 0/3。本次未更改插件或验收条件。
