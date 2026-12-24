# 首批 MMLU 的评分差异与混合预填充逐题核对

[目标](../../../../.agents/INFERENCE_GOAL.md) · [本次回执](../../../../.agents/experiments/exp-20261224-tokenweave-mmlu-first-pair.yaml) · [独立插件](PAPER150.md) · [计时标签](PAPER157.md) · [上次精度](PAPER158.md)

2026-12-24 02:10 UTC，yyp 的 910B4 物理 2–5，TP4，Qwen3.8-27B BF16，vLLM 与 vLLM-Ascend 0.30.0，原生 MTP1、APC、FULL_DECODE_ONLY。A 使用安装版，B 增加对应部署的独立插件。各部署的服务上限和插件构建保持独立。

## 已配对的任务精度

| 部署 | 任务 | 已配对 / 总数 | A 与 B 各答对 | 损失百分点 / 相对损失 | 原对变错 | 每组全等输出 token |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 32K | GSM8K | 896/1,319 | 847，94.53% | 0 / 0% | 0 | 326,732 |
| 64K | GSM8K | 1,319/1,319 | 1,249，94.69% | 0 / 0% | 0 | 486,489 |
| 64K | HumanEval | 164/164 | 160，97.56% | 0 / 0% | 0 | 42,138 |
| 64K | MMLU | 128/14,042 | 0，0% | 0 / 未定义 | 0 | 84,566 |

计分采用原始题长、单并发、贪心、关闭思考、正常 EOS、最多生成 2,048 个 token。32K 剩余 GSM8K 423 题，HumanEval 和 MMLU 全量尚未开始。单并发无混合预填充，不单独证明插件接管时无损。

- 32K GSM8K 第 6 片（从零编号）A 于 00:15:09–00:36:19，B 于 01:11:54–01:33:20 运行。各答对 120/128，各生成 47,831 个 token。累计各有 40 道解析后答错，9 道截断未解析。
- 64K MMLU 第 13 片 A 于 00:36:37–01:11:34，B 于 01:33:39–02:08:38 运行。四个作业均退出 0。按原机首片节奏，剩余 109 片若每片均为两组各约 35 分钟，仅这一档 MMLU 还需要约 127 小时。不同学科的输出长度会变化，这只是容量估算。授权截止 2026-12-24 09:03:02 UTC，未续期。

## MMLU 为什么打零分

[原判复核](cohort144.py)把 1483–1610 共 128 题的 HTTP 结果按冻结输入逐条核验。A 与 B 的完整输出 ID、截断和评分逐题相同。两组均有 125 题正常停止、3 题触达长度上限。冻结规则匹配首个非空行的选项，只有 1 题被解析并判错，另 127 题均未解析。基线为零，不能报告相对无损通过。

[末行格式诊断](mmlu159.py)独立检查最后一个非空行。只对正常结束且整行匹配单个大写选项的返回进行判断，允许脚本列明的 Answer 标签、加粗和句点。正文不参与选择。截断和未匹配都按零分计入分母，不与首行结果择优合并。A 与 B 同为 **114/128（89.06%）**，各解析后答错 9 题，未解析 5 题。此规则在观察 A 前 32 题的格式后制定，随后用同一脚本复核两组。它只能解释原评分的局限，不替换冻结协议，不计为全量或正式验收。

## 插件实际接管时的自由调度

[逐项读取器](mix159.py)复核 [S150](PAPER150.md) 和 [S57](PAPER57.md) 的同一组 32 个请求，校验请求顺序、完整请求体、原始响应、分词器重解码、环境与进程退出。HumanEval 只在题号、请求和完整输出 ID 绑定的情况下读取已有隔离判分，不在读取器中执行生成代码。保留原 6 题 smoke，另 26 题仅为事后诊断，不加入全量分母。两次运行的服务上限不同，不能相互代替正式 A 或 B。

| 样本 | 任务 | 32K A、B 各答对 | 32K A/B ID 全等 | 64K A/B ID 全等 | 跨部署原生 A/A ID 全等 |
| --- | --- | ---: | ---: | ---: | ---: |
| 计分 | GSM8K | 2/2 | 1/2 | 2/2 | 2/2 |
| 计分 | HumanEval | 2/2 | 2/2 | 2/2 | 2/2 |
| 计分 | MMLU | 0/2 | 0/2 | 0/2 | 1/2 |
| 背景 | GSM8K | 8/8 | 4/8 | 6/8 | 7/8 |
| 背景 | HumanEval | 4/4 | 4/4 | 4/4 | 4/4 |
| 背景 | MMLU | 0/14 | 4/14 | 2/14 | 3/14 |

两次运行都没有原对变错。各组 16 道 MMLU 均有 15 道未解析。32K 有 3 步混合事件，四秩 VTC 直接调用共 576 次。首个投影 7,514 行，后两次混合行数 2,706、792。64K 这份短题记录没有混合投影或 VTC 直写命中。后者仍然加载插件，不能称为纯原生对照。

两组 32K 运行的第 0 步仅有预填充，A 处理 89 个 token，B 处理 48 个 token，在首次混合事件前布局已经不同。两组 64K 对应为 89 与 50。四组上下文总量相等，按原题长度可提出首条请求分别为 0、84、0、1 的假设，日志未直接提供这些请求身份。

- 32K 的 17 条分歧中，仅 4 条可在 64K 原生中找到从起点到首次分歧位置（含该位置）都与 32K 插件一致的输出，其中仅 14020 号整条相同。
- 8003 号在两档都从第 1 个输出开始出现 A/B 差异。两次原生输出前 64 个相同，两次插件输出前 157 个相同。相同的首差在没有触发混合投影或 VTC 直写的场景中也可出现。单凭该记录无法把原因锁定为直写，也不能排除其他插件行为。
- 0、1483、1484 三条计分请求的 32K 首差位置分别为 49、47、215，按 1 起算。都未在本次 64K 原生中找到与 32K 插件相同且覆盖首差的完整前缀。不以跨部署样本替换基线。

[长程同序控制](PAPER156.md)与上述原题混合批分开判断。BS32 固定输出 512 的历史整模单轮为 132.2829 → 146.2354（+10.55%）和 37.8175 → 43.7179（+15.60%）token/s，按 10% 验收余量为 0.558 与 19.087 秒。两档自由调度完整序列分别为 22/32、5/32 全等，正式配对各 0/3。本轮未新增性能数字。

## 复核与接续

在 yyp 本次提交的仓库根执行。只读复算，使用原机封存记录，不跑新推理、不重判生成代码。继续查看 tw158-next.b0pdTqwx 的进程 2526151 / 启动标识 712715707 以及真实 owner。02:10 UTC 32K 第 7 片 A 已接入，64K 第 14 片须按剩余窗口判断。旧控制器失败记录保留。

```bash
set -euo pipefail
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export PYTHONDONTWRITEBYTECODE=1
F="$PWD/projects/qwen36-paper-portfolio/tools/tokenweave_20261218"
D=/home/chicaihong/ascend/qwen36-resume.61jWrLqC/execution-20261202T131927Z/continuation-7d-20261217T090302Z/hypic-c16-v030.ij5eJbRr
W="$D/tw151-q32.5V4GBBzv"
Q="$D/tw156-verified.xe0QJVbm/result.json"
R="$D/tw142-verified-013.5T1kOlAv/result.json"
echo "d1ceafc75be3abff7c661ad6600339851fe66886cdfa1f34ded18baed3785c3f  $Q" | sha256sum --quiet -c -
echo "c3c0ec3d7c839fe8381ab96cddff7f25af7c365d4325f0cdaf3077bd5eb12fe1  $R" | sha256sum --quiet -c -
cd "$W"
PYTHONPATH="$W:$F" /usr/bin/python3.11 -B -m cohort156 "$D" 7 | cmp - "$Q"
cd "$F"
/usr/bin/python3.11 -B cohort144.py "$D" 14 --diagnose | cmp - "$R"
for d in tw159-mix.zpilmMnX tw159-format.kul3j5BD tw159-format.DtVjqLRV; do
  (cd "$D/$d" && sha256sum --quiet -c SHA256SUMS)
done
echo "e5de8d6b94997a2f341f74974c352956ea1141e1481d7d4868967cefe4d84d2b  $D/tw159-mix.zpilmMnX/result.json" | sha256sum --quiet -c -
echo "a910d72babeabeb51d47d14fa8e2ecdfb6894821763194ed6d1dedad18238035  $D/tw159-format.kul3j5BD/result.json" | sha256sum --quiet -c -
echo "70e4b3fb1e1172d84409be198d09f439b5b41d72daa6c23d941583375dc1918f  $D/tw159-format.DtVjqLRV/result.json" | sha256sum --quiet -c -
/usr/bin/python3.11 -B mix159.py "$D" | cmp - "$D/tw159-mix.zpilmMnX/result.json"
/usr/bin/python3.11 -B mmlu159.py "$D" A 128 | cmp - "$D/tw159-format.kul3j5BD/result.json"
/usr/bin/python3.11 -B mmlu159.py "$D" B 128 | cmp - "$D/tw159-format.DtVjqLRV/result.json"
```
