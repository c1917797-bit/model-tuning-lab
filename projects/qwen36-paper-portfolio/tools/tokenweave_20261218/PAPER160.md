# 两档三轮配对的部署核验与精度进度

[验收目标](../../../../.agents/INFERENCE_GOAL.md) · [本次回执](../../../../.agents/experiments/exp-20261224-tokenweave-paired-preflight.yaml) · [独立 wheel](PAPER150.md) · [历史计时](PAPER157.md) · [首行与末行检查](PAPER159.md)

截至 2026-12-24 03:26 UTC，yyp 的 910B4 物理 2–5，TP4，Qwen3.8-27B BF16，vLLM 0.30.0+empty、vLLM-Ascend 0.30.0、原生 MTP1、APC、FULL_DECODE_ONLY。已生成两档各三轮的 A/B 配置，并在 yyp 新目录中核对输入和插件文件。没有为此启动模型服务或签发准入证明。**正式配对各 0/3。**

## 精度

| 部署 | 任务 | 配对进度 | A 和 B 各答对 | 损失百分点 / 相对损失 | 原对变错 | 每组全等输出 token |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 32K | GSM8K | 1,024/1,319 | 968，94.53% | 0 / 0% | 0 | 374,362 |
| 64K | GSM8K | 1,319/1,319 | 1,249，94.69% | 0 / 0% | 0 | 486,489 |
| 64K | HumanEval | 164/164 | 160，97.56% | 0 / 0% | 0 | 42,138 |
| 64K | MMLU | 256/14,042 | 6，2.34% | 0 / 0% | 0 | 117,139 |

冻结题长、单并发、关闭思考、贪心、正常 EOS、最多生成 2,048 个 token。以上配对的每题输出均全等。32K 剩余 GSM8K 295 题，HumanEval 和 MMLU 全量尚未启动。此类评测未覆盖 BS32 的混合预填充。

- 32K GSM8K 第 7 片（从零编号）A 于 02:08:59–02:30:05，B 于 02:46:53–03:08:04 运行，各 121/128，47,630 个输出 token。累计各有 47 道解析后答错，9 道截断未解析。
- 64K MMLU 第 14 片 A 于 02:30:23–02:46:33，B 于 03:08:22–03:24:30 运行，各 6/128，32,573 个输出 token。上述四次退出码均为 0。此次每组约 16 分钟，上一片约 35 分钟，不按单片时长推断整个任务耗时。
- [双规则读取器](extra160.py)重读两片的封存 HTTP 回执和原始计分依据。冻结首行规则下两组均有 248/256 道未解析，含四道截断。其余 8 道中答对 6 道。沿用 S159 严格末行诊断，两组均为 **214/256（83.59%）**，21 道未解析，21 道解析后答错。按任一规则都没有原对变错。末行只用于诊断，不能替换冻结计分或标为正式无损。

## 旧启动记录的问题

旧版原生客户端的运行标志固定为 admission 或 capacity，且诊断标记为真。早期运行身份记录还写有 enforce_eager=true。S26 和 S53 的实际 A/B 命令均没有该参数，且使用 FULL_DECODE_ONLY。早期身份不能直接充当当前解码图的正式证明。旧记录保留不改。

1. [权重核验](weights160.py)核对清单和实际目录的 18 个分片，逐个计算 SHA-256。共 55,563,006,776 字节全部匹配。记下设备、inode、大小、修改和状态变化时钟以检测后续替换。核验在原机低优先级限速执行。后续轻量回读只核对已封存回执与文件状态，不能替代新环境的内容校验。
2. [部署计划](plan160.py)核对实际镜像、启动程序、模型版本 6e218df9、基础环境、原生和插件命令，端口单独处理。两档服务上限分别为 33,280 和 66,048，批 token 上限 8,064，最大 32 条序列，内存利用率 0.94。A 仅使用原生环境。B 的增量限于 PYTHONPATH、VLLM_PLUGINS、Q38_WEAVE_DIR 和 Q38_WEAVE_MODE。两个服务配置分别关联对应的插件 wheel。
3. [隔离文件和请求](stage160.py)在 12 个新目录中逐轮检查 A 无插件副本、B 与历史部署相同的 5 个 Python 模块和 2 个入口元数据文件，核对 vllm.general_plugins 的 q38_weave 入口。原始 wheel 还含 WHEEL 和 RECORD 两个打包文件，构建哈希与 S150 一致。两档分别重建 2 个预热、32 个主测请求，与本档历史 A、B 请求文件逐字节相同。32K 冻结公共前缀 16,384 个 token，64K 为 19 个。未使用任何历史响应内容构造请求。
4. [采集函数](client160.py)复用原始请求函数、指标采样和 33 方屏障，由 32 个工作线程和控制线程统一放行。从放行时钟到最后完整响应结束计时。正式入口 capture 需由外部 MAIN 调度方在服务就绪后调用，校验当轮安装目录、实际时限、独立候选证明及输入、环境、轮次、运行身份。该模块不启动服务，也不负责生成候选证明。外层服务启动、关闭和正式评分仍需在准入后实际联调。仅验证了本地模拟请求的屏障与失败回执，不能视为完成 NPU 性能测试。

预检曾遗漏 wheel 的 WHEEL 文件，按真实包清单纠正了检查。另修复了 Windows 测试端渲染 Linux 目录分隔符的问题，原机重建结果仍与两份计划一致。首次原机单测命令缺少路径参数，已修复并复验。本地 104 项测试通过。

## 未通过项及恢复位置

双档历史单轮输出吞吐分别为 132.2829 → 146.2354（+10.55%）和 37.8175 → 43.7179（+15.60%）token/s。相对 10% 门槛的时间余量 0.558 秒与 19.087 秒。自由调度 22/32、5/32 请求逐 token 一致，[同序核验](PAPER156.md)与原始分歧分开报告。不能用部署计划或模拟客户端替代真实长程、状态、任务精度和三轮正式计时。

tw158-next.b0pdTqwx 的进程 2526151 / 启动标识 712715707 已交接到 32K 第 8 片 A。64K 下一片 15 需要剩余超过 21,752 秒，03:26 UTC 只剩 20,033 秒可调度，保留断点。截止 2026-12-24 09:03:02 UTC。未变更设备授权或外部进程。

## 原机复核

在本次提交的 yyp 仓库根运行。重核两份累计精度、末行诊断、历史权重回执和双档配置。重新创建隔离安装目录，不使用设备。若需从权重内容重新核验，在工具目录另行执行 `python3 -B weights160.py "$D"` 并与原机 verified.json 比较。

```bash
set -euo pipefail
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export PYTHONDONTWRITEBYTECODE=1
F="$PWD/projects/qwen36-paper-portfolio/tools/tokenweave_20261218"
D=/home/chicaihong/ascend/qwen36-resume.61jWrLqC/execution-20261202T131927Z/continuation-7d-20261217T090302Z/hypic-c16-v030.ij5eJbRr
W="$D/tw151-q32.5V4GBBzv"
Q="$D/tw156-verified.F4BXdGo1/result.json"
R="$D/tw142-verified-014.R4uyC491/result.json"
echo "62455ebe360a59d58ab44e1e925499618ba2d6deb923f6854a56e53f4a2be2e2  $Q" | sha256sum --quiet -c -
echo "b2a3243e7fdc0c4b9127ffb28f45c3a22a3b716361af1bfe69aecbe8b85f1f60  $R" | sha256sum --quiet -c -
cd "$W"
PYTHONPATH="$W:$F" /usr/bin/python3.11 -B -m cohort156 "$D" 8 | cmp - "$Q"
cd "$F"
/usr/bin/python3.11 -B cohort144.py "$D" 15 --diagnose | cmp - "$R"
E="$D/tw160-paired-format.D0QGAmim/result.json"
echo "b17cccd7ecd5bce0cb99aa3f028ffa8295c4e4fc55bea4c9e16727b1021efc9d  $E" | sha256sum --quiet -c -
python3 -B extra160.py "$D" 14 | cmp - "$E"
P="$D/tw160-preflight.SNAKLqFd"
S="$D/tw160-stage.QPUfxOb6"
G="$D/tw160-weights.OyGH0As9/verified.json"
echo "be24d80444d7bb4a2f538ff0dcd6082003cc4db1cd88a0dee420be7823a6d9d0  $G" | sha256sum --quiet -c -
(cd "$P"; echo "6f6264ffe97d47805e33f67823da13ee2d9a2d88c74dc178b4c2afd46b8f889f  SHA256SUMS" | sha256sum --quiet -c -; sha256sum --quiet -c SHA256SUMS)
(cd "$S"; echo "94b1e7b3b5ed36121fc025617932216e0ae3a620c810eb7d277a4ea3750f0235  SHA256SUMS" | sha256sum --quiet -c -; sha256sum --quiet -c SHA256SUMS)
umask 077
Z=$(mktemp -d "$D/tw160-check.XXXXXXXX")
for k in 32 64; do
  python3 -B plan160.py "$D" "$k" "$G" "be24d80444d7bb4a2f538ff0dcd6082003cc4db1cd88a0dee420be7823a6d9d0" "$Z/$k"
  cmp "$Z/$k/plan.json" "$P/$k/plan.json"
  cmp "$Z/$k/runtime.json" "$P/$k/runtime.json"
  python3 -B stage160.py "$D" "$k" "$P" "$Z/q$k" | cmp - "$S/$k.json"
done
/usr/bin/python3.11 -B -m unittest test160
```
