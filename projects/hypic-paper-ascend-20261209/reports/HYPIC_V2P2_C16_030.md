# HYPIC v2p2 在 Qwen3.8 和 Ascend 0.30 上的历史协议复验

2026-12-18 · yyp 物理 2–5 · [独立插件](../monkeypatch/hypic-ascend/) · [审计](../validation/audit_hypic_c16.py) · [历史数据](HYPIC_V2P2_VALIDATION.md)

这是一轮原生 A 与独立服务 B 的热文档配对。**输出吞吐提高 35.79%，低于旧栈三轮均值 38.04% 约 2.25 个百分点。完整输出逐 token 一致性失败。** 一对无法估计轮间方差，也不能把不同模型和软件栈的差距归因于插件工程化。两条串行 512 输出的诊断用于查分歧，不能替代本轮。BS32、MTP1 以及同位置公共前缀均须另报。

## 逐臂测量

| 指标 | 原生 A | 只加载 dev6 的 B | B/A − 1 |
|---|---:|---:|---:|
| 输出 token/s | 124.961 | 169.686 | +35.79% |
| 平均 TTFT 秒 | 28.310 | 14.156 | −50.00% |
| 平均 TPOT 毫秒 | 92.113 | 72.333 | −21.47% |
| 平均 E2E 秒 | 122.542 | 88.153 | −28.06% |
| P95 E2E 秒 | 170.740 | 117.109 | −31.41% |
| 40 条墙钟秒 | 327.783 | 241.387 | −26.36% |

每臂先用 3,073 输入预热 3,072 前缀，另用 16,384 输入构建独立文档，各返回 1 token。两条预热 E2E 分别为 A 3.208 和 2.453 秒，B 0.769 和 3.358 秒。以上表格排除启动和预热。归档清单的第 1 至 40 号请求使用 32,768 输入与 1,024 固定输出，temperature 0、seed 0、ignore_eos，客户端滑动并发 16，热文档偏移从 3264 到 5760，每次增加 64。吞吐用 40,960 除以最晚完成与最早发起之差。TTFT 到第一个 token ID，TPOT 用首末 ID 时间差除以 1023，E2E 到流结束。P95 用排序后第 38 条。

## 运行归因

- A 和 B 都是已安装的 Qwen3.8-27B BF16、TP4、vLLM 0.30.0+empty、vLLM-Ascend 0.30.0，FP32 Mamba 状态。原生 APC align，块长 1536，最大上下文 34816，调度预算 30000，显存比例 0.90，关闭 MTP，异步，FULL_DECODE_ONLY 五档 1/2/4/8/16。0.30 走 mode 3 及关闭 SP 的原生图入口，旧 0.23 用 mode 0。两个活进程去除独立插件路径和配置后的环境指纹均为 `715c1c468e5cc39a6381ade61af714185d89cc85d354e4da834d030d22cd77c7`。
- A 没有插件路径或 HYPIC 变量。B 显式选择 `HYPIC_MODE=v2p2`，插件通过 general_plugins 加载，没有修改框架文件。比 dev5 增加解码图适配和混合行映射，GDN、FA 数学文件不变。归档 0.23 到 0.30 的 API 适配可用 [源码检查](../validation/compare_hypic_sources.py) 复核。
- 两组均有启动参数及日志 `'async_scheduling': True`、五档图捕获和 16 路纯解码。0.30 没有打印旧版完整的异步启用句子，独立审计仍列出 `async_logged=false`。A 保持无探针，只确认图捕获。B 四秩各记录 14 个实际回放形状，检查了原生图、页地址与请求身份。两组每条原生 APC 均为 3072，B 的 40 条全部在四秩确认额外复用 16376 行，合计 655040 行，其中 39 条混合原生解码。审计未将 TP4 重复计为四份收益。
- 两组从 Iteration(0) 起无缺号，扣除前 4 步 19457 个预热输入后各有 1187840 个逻辑上下文 token。含预填充的 46 步合计 183.830 → 97.323 秒，纯解码 3042 → 3041 步合计 138.712 → 138.472 秒。恰好 16 行的纯解码均为 2014 步，均值 49.106 → 49.044 毫秒。迭代耗时包含混合调度，不能等同于算子计时。主要收益来自预填充。
- 首 token 一致 40/40，完整输出一致 0/40。首差位置中位数 22，最早为 2，从 1 起算。异位文档复用可能带来深层上下文近似误差。没有相同调度原生逐项对照，不能归咎于单个算子。性能轮未开启逐层读回，也没有通过原数值门槛，未测任务精度。

## 从留存证据复核

在 yyp 的原授权账户运行。请求、事件、权重与原始张量均留在原机。历史操作号为 0457 和 0462，两个 MAIN 退出码及两服务退出码均为 0。SSH 断开时先看退出码及校验清单。

```bash
set -euo pipefail
p=/home/chicaihong/ascend/qwen36-resume.61jWrLqC
r=$p/execution-20261202T131927Z/continuation-7d-20261217T090302Z
d=$r/hypic-c16-v030.ij5eJbRr
a=$r/hypic-c16A-01.9KIfnUpX
b=$r/hypic-c16B-01.fZCBHsc5
m=/home/chicaihong/ascend/hypic-paper-fp32-20261209.igpkv2sv/hypic_32k_tp4_manifest.json
v=$p/model-tuning-lab/projects/hypic-paper-ascend-20261209/validation
for arm in "$a" "$b"; do
  (cd "$arm" && sha256sum --quiet -c "$d/$(basename "$arm").evidence")
done
PYTHONPATH="$v" python3 -B "$d/audit_hypic_c16.py" "$a" "$b" "$m" "$d"/dev6a/wheels/*.whl | sha256sum
```

预期报告 SHA-256 为 `aa7272e3c1f75c5b3746b03ca2ecd823c9b5059114f72e8fce9735c0e6459c8a`。A、B 清单摘要依次为 `6a26d7f562de91780358acd4bfc1f0482b440e15e0a396e9739f822f844d8fae` 与 `b4594abebcc4088d0cce350d3ecd406e7a3ea575f5581d5c8fd009675693ee19`。wheel 与源码摘要为 `328db2ac2c75a9325fdae6b0940063603257f44d926fc9339c86c461eec4fb3c`、`1b3e25aeaca9b09fbbb62c390b63bbaab5b96769f390743d2979223a404867b6`。

## 新轮复现

有新的合法占用窗口时，基于 [run_c16.sh](../validation/run_c16.sh) 重新绑定 MAIN 目录、时间、模型计划和只读清单。保留证据的旧窗口、锁及 PID 不作授权。用新目录与唯一标签，不覆盖已完成的 A。新建环境需要自行供应相同模型、服务栈和原有输入。下面示例复用 yyp 已核验的服务与安装包，前提是已更新窗口且常量和程序校验一致。

```bash
fresh=$(mktemp -d "$r/c16-recheck.XXXXXXXX")
cp "$v"/{c16_reload.py,hypic_c16_client.py,run_c16.sh} "$fresh/"
label=$(basename "$fresh" | cut -d. -f2)
bash "$fresh/run_c16.sh" A "hypic-c16A-$label" "$d/dev6a/site"
bash "$fresh/run_c16.sh" B "hypic-c16B-$label" "$d/dev6a/site"
python3 -B "$v/audit_hypic_c16.py" "$r"/hypic-c16A-"$label".* "$r"/hypic-c16B-"$label".* "$m" "$d"/dev6a/wheels/*.whl
```
