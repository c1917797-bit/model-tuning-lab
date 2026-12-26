# 统一版 MMLU 补测、四条首行回退和 64K 三轮原生复核

[本次证据](../../../../.agents/experiments/exp-20261226-tokenweave-order-64.yaml) · [正式双档计时](PAPER206.md) · [32K 同序复核](PAPER207.md) · [逐条回读](loss208.py) · [受控验证入口](control208.py)

## MMLU 原队列结束，统一版仍缺旧题

截至 2026-12-26 20:39 UTC，yyp 的 S195 已结束。原目录两档各覆盖 14,042 题，其中 896 题由旧包执行，终态为 `catalog-complete-rejected`。S200 确认 S195 已退出后沿用相同的原生 A，只补统一插件 B。已独立复核 32K 第 013 组新增 128 题。以下仅计 q38_weave 0.2.0 的 measure 结果。

| 部署 | 已完整配对 | 尚缺 | 冻结首行可判 A / B | 冻结正确 A / B | 原对变未判 | 完整输出 ID 相同 | 辅助末行正确 A / B |
|---|---:|---:|---:|---:|---:|---:|---:|
| 32K | 13,274 | 768 | 1,253 / 1,252 | 1,106 / 1,105 | 3 | 12,845 | 10,579 / 10,578 |
| 64K | 13,146 | 896 | 1,251 / 1,251 | 1,105 / 1,106 | 1 | 12,474 | 10,460 / 10,467 |

原题长度，贪心，关闭思考，最多输出 2,048 个 token，正常 EOS，每包最多 32 条。32K 和 64K 是部署上下文配置。冻结首行判分对大部分回答没有提取到选项，不能把辅助末行当作正式成绩，也不能用净分相抵消除回退。原始响应只在 yyp 回读。

### 四条回退从哪里开始

从原始 HTTP 响应逐条验证 prompt、ID 序列摘要、实际长度、停止原因和冻结结果。四条均在第一个输出 token 就不同，两侧均正常停止。原生答案均为 2 个 token，插件首行未判，辅助末行均正确。

| 部署 | 题号 | 原生各步预填充行数 | 插件各步预填充行数 | 插件输出 token |
|---|---:|---|---|---:|
| 32K | 9134 | 1、26、5 | 1、14、17 | 46 |
| 32K | 14719 | 1、29、2 | 1、24、7 | 432 |
| 32K | 15468 | 1、11、20 | 1、28、3 | 100 |
| 64K | 14735 | 1、25、6 | 1、7、24 | 224 |

第 122 组新增第 15468 题。64K 原生和插件均逐 token 复现了 32K 插件的 100 个输出 token。跨部署排批不同，结果提示原生本身也能生成该答案。这里没有证明某个算子是唯一成因。第 122 组两档各 90 条，32K 冻结正确 42 → 41，64K 为 40 → 40，辅助末行四侧均为 75。

### 接续

- 保留 S195 的拒绝和 S200 的补测，在 `tw200-fill.Sf0MITCl` 结束后复核 `tw202-review.tsc8inyD`。不以旧版填补空缺。
- 第 071 组已有[独立同序验证](PAPER198.md)。S208 在 S200 的阶段间用 MAIN 依次排入 32K 第 122、32K 第 116、64K 第 116 组。三组已通过输入计划预检，使用统一版 verify 和隔离准入钩子。按原生 A 的 FIFO 输入分组验证，不向模型提供输出。第 116 组首条提示长 1,135，第一步处理 896，第二步续算 239 并加入 25 条新请求。不能把第二步观察到的 26 行都算作新增。第 122 组末包 26 条，保留原始长度。回读时同时检查实际步形、四秩数值与每条回复。受控结果不回填。
- 后续按旧请求和已存原生 A 核对 0.2.0 单并发 GSM8K、HumanEval 缺项。保留 [0.1 全量证据](PAPER164.md)。两档正式计时已经完成。

## 64K 独立原生 C

同一台 yyp 的 910B4 物理 2–5，TP4，Qwen3.8-27B BF16，vLLM 与 vLLM-Ascend 0.30.0，原生 MTP1、APC、FULL_DECODE_ONLY。保留自由原生 A 和自由插件 B。独立原生 C 按 B 的可观察顺序安排相同请求，同时对齐 892 个 KV 块。C 仅用于归因。每轮 32 个测量请求各 512 个输出 token，预热另计。

| 轮次 | 自由 A 与 B 全等请求 | A 与 C 全等请求 | B 与 C 全等 token | 复现原分歧请求 | 记录步数 A / B / C |
|---|---:|---:|---:|---:|---:|
| 1 | 6/32 | 6/32 | 16,384/16,384 | 26/26 | 935 / 928 / 928 |
| 2 | 4/32 | 4/32 | 16,384/16,384 | 28/28 | 945 / 945 / 945 |
| 3 | 4/32 | 4/32 | 16,384/16,384 | 28/28 | 961 / 948 / 948 |

64K 的 B/C 全部 49,152 个 token、回复分包、首差记录和可观察步形一致。加上 32K，两档原生受控重算共复现 107 个分歧请求轮次，98,304 个 B/C token 全等。自由 A/B 仍只有 32K 的 71/96、64K 的 14/96 条全等。该结果未证明内部状态完全等价，也未区分 64K 顺序和 KV 容量的独立贡献。

## 原机离线复核

从工具目录执行，勿重复启动控制器。读取正在执行的补测时只纳入已有完整封存清单的组。

```sh
set -eu
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
B=/home/chicaihong/ascend/qwen36-resume.61jWrLqC/execution-20261202T131927Z
E="$B/e2e-48h-20261226T102424Z.2xVT5rEr"
L="$B/continuation-48h-20261226T090302Z.78m6y5ZG"
H="$B/continuation-48h-20261224T090302Z.xcQBvQAK/tw180-release.PXYluumt"
U="$L/tw195-resume.4gXHL2fW"
Z="$L/tw200-fill.Sf0MITCl"
M="$L/tw208-control.iDtjKxOW"
K="$E/tw202-pairs.control207.vjNGAcT1"
R="$L/tw199-audit.JOzrPV51/through122.json"
python3.11 -B census199.py "$H" "$U" 122 | cmp - "$R"
python3.11 -B loss208.py "$H" "$U" "$R" | cmp - "$L/tw208-audit.iwFZZpCE/report.json"
python3.11 -B - "$U" "$Z" <<'PY'
from review200 import *
main,job=map(Path,sys.argv[1:])
row=supplement(job,main.parent.parent/OLD/catalog187.JOB,read(main/"map.json"),32,13)
print(row["receipt"],row["count"],len(row["different_ids"]),row["frozen_lost"])
PY
cmp control208.py "$M/control208.py"
(cd "$M" && sha256sum --quiet -c launch.sha256 && tail -3 queue.log)
cd "$K"
for r in 1 2 3
do
  python3.11 -B control207.py audit 7b675ab721e85fe4c51634bbfff58e9dfcf4b5beed3f696aae8b2cf91a31bdee 64 "ctrl207-r$r" | cmp - "ctrl207-r$r.audit.json"
done
```
