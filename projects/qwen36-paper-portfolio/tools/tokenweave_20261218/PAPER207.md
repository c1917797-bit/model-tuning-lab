# 32K 三轮独立原生复核与 MMLU 第 119 组

[本次回执](../../../../.agents/experiments/exp-20261226-tokenweave-order-32.yaml) · [正式双档计时](PAPER206.md) · [三方比较器](response179.py) · [原机 64K 入口](control207.py)

## MMLU 仍在评测

yyp 物理卡 2–5，TP4，Qwen3.8-27B BF16，vLLM 和 vLLM-Ascend 0.30.0，原生 MTP1、APC、FULL_DECODE_ONLY。以第 119 组两侧均完成并独立回读为界。两档各覆盖 13,952/14,042，其中 896 题只有旧版插件成绩。表内限统一 wheel 0.2.0，未包含旧版。两档题目重合，按部署分别报告。

| 部署 | 已配对 | 首行可判 A / B | 冻结首行正确 A / B | 原对变未判 | 完整 token 序列相同 | 辅助末行正确 A / B |
|---|---:|---:|---:|---|---:|---:|
| 32K | 13,056 | 1,208 / 1,208 | 1,064 / 1,064 | 9134、14719 | 12,667 | 10,388 / 10,387 |
| 64K | 13,056 | 1,209 / 1,209 | 1,065 / 1,066 | 14735 | 12,394 | 10,385 / 10,392 |

两档本组各新增 384 题，原生和插件均答对 65 题，无新增首行损失。首行可判比例低，辅助末行只用于定位。原生与插件完整输出有 389、662 处请求级差异，对应预填充编排或缺口均有变化。原生跨档也有 257 条变化。每类还有 384 条无法还原编排，保留未知标记。相关性不能定位到某一数值算子。

原机 S195 剩尾包各 90 题。S200 等它退出后才复用已核对的原生 A，给旧版 896 题补统一版 B。S202 独立检查等 S200 终态。先读各自终态和失败文件，复核进程启动标识，禁止重复补跑。两档都还有 986 题未计入上表。保留三条失败和原有评分。GSM8K、HumanEval 仍须区分旧版与当前插件的证据。

## 32K 动态排批复核

保留原始自由 A 与自由 B 的三轮结果。独立启动未加载插件的原生 C，按 B 的可观察顺序安排相同请求，使用原生自然 KV 容量。逐条核对输入、缓存命中、输出长度、回复分包、首个不同 token 和全部后续 ID。每轮两条预热不计入 32 条测量样本。

| 轮次 | 自由 A 与 B 全等请求 | A 与 C 全等请求 | B 与 C 全等 token | 复现原分歧请求 | 记录步数 A / B / C |
|---|---:|---:|---:|---:|---:|
| 1 | 21/32 | 21/32 | 16,384/16,384 | 11/11 | 337 / 329 / 329 |
| 2 | 27/32 | 27/32 | 16,384/16,384 | 5/5 | 331 / 331 / 331 |
| 3 | 23/32 | 23/32 | 16,384/16,384 | 9/9 | 329 / 329 / 329 |

三次独立启动的 C 与 B 合计 49,152 个 token 全等，96 条回复的分包宽度全部相同。原生在这些可观察排批条件下能复现全部 25 个分歧请求轮次。仍无法证明每个 worker 的中间张量相同。自由 A/B 只有 71/96 条完全相同，受控结果不替代自由无损，也不增加正式计时轮数。

64K 已通过三轮输入、正式回执和顺序预检。原生 C 对齐 B 的 892 个 KV 块，诊断同时控制容量和顺序。按第 2、3、1 轮执行，任何一轮未全等就停查。S207 只经 MAIN 分阶段接入，不改已计时的插件。

## 有限等待实验

[独立调度诊断](trial206.py)复测第 116 组。32K 一次额外收取 26 条请求，第 14719 题恢复。原第 14699 题开头的包中 28 条分歧全部消失，第 14859 题开头的包新增 28 条分歧。相对原生仍为 356/384 条全等。该批相对 A 未新增首行或辅助末行损失。仅修复命中样本无法说明整组无损。保留实验钩子与交付 wheel 隔离。

64K 相对 A 为 384/384 条全等，12 个包预填充编排及缺口均与 A 相同。第 14735 题和同包其余 25 条分歧都消失。这次额外收取次数为零，不能把恢复归功于主动等待。两档均保留原始 B，未将诊断输出回填评分。S206 已结束并释放，19:46 UTC 原机正在执行 64K 第 122 组的 A，S207 等待交接。

## 原机离线复核

以下从工具目录执行，仅读原机回执。C、I、K 是独立封存目录。控制器运行期间只读其已闭合的结果。

```sh
set -eu
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
B=/home/chicaihong/ascend/qwen36-resume.61jWrLqC/execution-20261202T131927Z
E="$B/e2e-48h-20261226T102424Z.2xVT5rEr"
L="$B/continuation-48h-20261226T090302Z.78m6y5ZG"
H="$B/continuation-48h-20261224T090302Z.xcQBvQAK/tw180-release.PXYluumt"
D="$B/continuation-7d-20261217T090302Z/hypic-c16-v030.ij5eJbRr"
C="$E/tw202-pairs.control205.VESUBaY1"
K="$E/tw202-pairs.control207.vjNGAcT1"
I="$L/tw206-burst.tFuKXmUD"
python3.11 -B census199.py "$H" "$L/tw195-resume.4gXHL2fW" 119 | cmp - "$L/tw199-audit.SfvGn4fw/through119.json"
# 封存脚本由 here-document 下发，末尾比归档多一个 LF
(cat control207.py && printf '\n') | cmp - "$K/control207.py"
cd "$C"
for r in 1 2 3
do
  python3.11 -B control205.py audit 32f5daf9e96bfe8915300f32f837be5885caf6788fa961589c35dc58e4fc1a83 32 "ctrl205-r$r" | cmp - "ctrl205-r$r.audit.json"
done
cd "$D/tw151-q32.5V4GBBzv"
python3.11 -B "$I/trial206.py" audit 3720efa5415d0cc4a3e105c9cf7e647496cb9f950b07c57280cca302d30de98a 32 | cmp - "$I/audit32.json"
cd "$D/tw142-queue.utN3uESI"
python3.11 -B "$I/trial206.py" audit 3720efa5415d0cc4a3e105c9cf7e647496cb9f950b07c57280cca302d30de98a 64 | cmp - "$I/audit64.json"
cd "$K"
echo '7b675ab721e85fe4c51634bbfff58e9dfcf4b5beed3f696aae8b2cf91a31bdee  launch.sha256' | sha256sum --quiet -c -
sha256sum --quiet -c launch.sha256
tail -3 queue.log
```
