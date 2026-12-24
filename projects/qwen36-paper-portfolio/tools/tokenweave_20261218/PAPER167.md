# BS32 下的 MMLU 末行、首行和完整输出

[目标](../../../../.agents/INFERENCE_GOAL.md) · [逐批回执](../../../../.agents/experiments/exp-20261224-tokenweave-mixed-answer-format.yaml) · [原评分与末行规则](PAPER159.md) · [单并发进度](PAPER165.md) · [独立插件](../../plugin/q38_weave/)

2026-12-24，复核 yyp 的四次历史 BS32 质量实验。Qwen3.8-27B BF16，vLLM 及 vLLM-Ascend 0.30.0，910B4 物理 2–5，TP4，原生 MTP1、APC、FULL_DECODE_ONLY。A 使用安装版，B 增加对应的独立插件。使用真实题长，关闭思考，贪心，正常 EOS，最多输出 2,048 个 token。所有列出的 MMLU 请求均正常结束。32K 和 64K 指部署档位。

**四次记录中，双方末行都能按 S159 解析的请求没有出现选项字母不同。** 有一条原生末行能解析而插件不能解析。未解析的结果仍然未知，输出 token 的差异也仍然存在。这个结论限于下表，不替代单并发全量评测。

| 记录 | MMLU 范围 | 冻结首行答对 A / B | S159 末行答对 A / B | 末行未解析 A / B | 全部输出 ID 相同 | B 全批 VTC 直写 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| S57 · 64K | smoke | 0 / 0 | 2 / 2 | 0 / 0 | 0/2 | 0 |
| S136 · 64K | smoke | 0 / 0 | 2 / 2 | 0 / 0 | 1/2 | 0 |
| S137 · 64K | smoke | 0 / 0 | 2 / 2 | 0 / 0 | 1/2 | 1,728 |
| S150 · 32K | smoke | 0 / 0 | 2 / 2 | 0 / 0 | 0/2 | 576 |
| S57 · 64K | 背景 | 0 / 0 | 12 / 11 | 2 / 3 | 2/14 | 0 |
| S136 · 64K | 背景 | 3 / 3 | 21 / 21 | 3 / 3 | 6/26 | 0 |
| S150 · 32K | 背景 | 0 / 0 | 11 / 11 | 3 / 3 | 4/14 | 576 |

四次 smoke 是同样两题，S57 和 S150 背景题也相同。直写次数按整批四秩计，重复列出方便查阅。S137 背景使用长请求，计分题参加混合执行的证据见 [S137](PAPER137.md)。各批冻结口径均无原对变错，原生为零时相对损失无定义。

## 背景题 12015

S57 原生和插件输出分别为 515 和 368 个 token，第 178 个首次不同。两组首行均未解析。原生末行 9 个字符，按 S159 解析正确。插件末行 15 个字符，含加粗标记，按同一规则未解析。保留该批末行诊断损失 7.14 个百分点，相对损失 8.33%。此批没有 VTC 直写，不能把这个差异归因于直写。

S150 同题两侧末行均为 15 个字符且含加粗标记，都没有通过 S159 解析。两侧第 59 个 token 开始不同。跨部署两次原生从第 60 个 token 开始不同。四份末行各有一个独立的大写选项字母，按字面比较均相同。此检查不查答案，不补分，不能据此认定语义完全一样。

## 原机复核

[读取器](labels167.py)分别在独立进程中重新打开原始响应，核对输入、运行身份、插件、四秩、结束原因和分词器重解码。首行评分和 S159 末行规则独立运行。结果文件不包含题面、选项字母、模型原文或输出 ID。未运行生成代码，也没有启动新模型。

```bash
set -euo pipefail
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 PYTHONDONTWRITEBYTECODE=1
F="$PWD/projects/qwen36-paper-portfolio/tools/tokenweave_20261218"
D="/home/chicaihong/ascend/qwen36-resume.61jWrLqC/execution-20261202T131927Z/continuation-7d-20261217T090302Z/hypic-c16-v030.ij5eJbRr"
Z="$D/tw167-labels.tuSYpcYR"
cd "$F"
echo "133ccb27f83e5b6e4e942d6c1c39f599248cacad5afc4682104341483e5fdf6a  labels167.py" | sha256sum --quiet -c -
echo "fa700fa50667921f8bcef17435b48afb503e835889cc0e06c1bd29a208803eb9  $Z/result.json" | sha256sum --quiet -c -
/usr/bin/python3.11 -B -m unittest test167
/usr/bin/python3.11 -B labels167.py "$D" | cmp - "$Z/result.json"
```

两档固定 512 输出的历史单轮仍为 +10.55% 和 +15.60%，自由调度 22/32、5/32 全等，正式配对均为 0/3。2026-12-24 09:18:38 UTC，续期窗口的首个 32K 原生批次 015 已正常退出，128 题共 30,295 个输出 token，冻结判对 20 题。单侧不计入配对进度。
