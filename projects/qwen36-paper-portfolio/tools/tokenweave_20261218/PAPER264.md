# S264–269　64K 新包失分复核与 BS32 同时传输

[整体验收](../../reports/Q38_WEAVE_VALIDATION.md) · [0.2.1 插件](../../plugin/q38_weave/README.md) · [上轮数值定位](PAPER262.md) · [本次执行摘要](../../../../.agents/experiments/exp-20261227-tokenweave-release-cohort.yaml)

## 证据范围

2026 年 12 月 27 日 UTC，yyp 的 910B4 物理 2–5 卡，Qwen3.8-27B BF16，vLLM 与 vLLM-Ascend 0.30.0，TP4、MTP1、APC、FULL_DECODE_ONLY。已完成的 32K、64K 三轮正式配对达到各自 10% 吞吐门槛，额外需要节省 0 秒。32K 0.2.0 为 133.136 → 147.525 tok/s，+11.57%，[新版对应路径未变](PAPER248.md)。64K 0.2.1 为 37.793 → 43.486，+15.06%，[上一版](PAPER206.md) +15.50%。原始自由逐 token 全等仍为 71/96 与 14/96。GSM8K、HumanEval 两档已有旧版全量通过证据。MMLU 原版各 14,042 题的原对变未判为 5 / 2。以下均不计入三轮计时或覆盖全量结论。

## S264　只测受改动影响的 64K B

0.2.1 改动了 64K 测量模式的工作区。[入口](trial264.py)使用与 [S252 三轮](PAPER254.md)相同的独立 wheel 和原生环境。核对分发包、实际安装的七个 Python 文件、入口和元数据。没有附加调度钩子或参考输出。保留相同安装版原生 A，预先选定包含全部两道 64K 冻结失分题的第 017 和 116 分片。两个分片独立启动，按 MAIN 分阶段释放。64K 指部署档位，保留原始题目长度、每包 32 题、关闭思考、正常 EOS、贪心和最多生成 2,048 个 token。

[复判](review264.py)在服务退出后验证封存摘要，逐题比较完整 ID、文本、终止原因和判分。分开统计同包的预填充人数、预填充 token 数、同期解码人数与 token 数、前缀复用缺口。原始首行判分覆盖率很低，分片得分不能作为一般 MMLU 能力报告。末行复核单列，不能改写冻结判分。

| 分片 | 原生 / 旧插件 / 新插件首行正确 | 旧插件对原生全等 | 新插件对原生全等 | 旧分歧消失 / 新分歧出现 | 新版相对原生的首行失分 |
| --- | --- | ---: | ---: | ---: | --- |
| 017 | 4 / 4 / 4 | 261/384 | 366/384 | 106 / 1 | 0 |
| 116 | 24 / 23 / 23 | 358/384 | 356/384 | 26 / 28 | 1 |
| 合计 | 28 / 27 / 27 | 619/768 | 722/768 | 132 / 29 | 1 |

第 017 组相对原生的 ID 全等从 67.97% 提高到 95.31%。旧版在 2122 题由原生 6 个 token 变为 115 个 token，原对变未判。此次 2122 恢复原生完整输出。旧版在 2041 题的新增正确也消失，所以原生、旧版和新版都是 4 题判对。第 116 组的 14735 从旧版 224 个 token 恢复到原生的 2 个，另有 14719 从原生 2 个变成 430 个，正常停止却无法按原规则提取答案。**两处旧失分均恢复，出现一处新失分，判定仍失败。** 这是同一组输入下不同服务的结果，不能单独归因于新包的显存分配改动。32K 历史失分也包含 14719，两档仍需分开算。

- 两个分片各有 11 个包与原生可观测预填充步形和复用缺口相同。其中 704/704 题完整输出、文本、终止和判分全等。没有据此推断所有内部状态均相同。其余两包包含全部 46 条完整输出差异。
- 第 017 组第三包的预填充人数从 1、19、12 变为 1、15、16，有 18 条变化。第 116 组第二包的预填充人数从 1、29、2 变为 1、16、15，有 28 条变化。后者前缀复用缺口同为 28,672 token。首行失分已减少，末行辅助规则仍有 2063、2079、2081、14714 四题原判正确而不再判对。
- 两组的真实 KV 容量均为 735,281 token，输出各 119,319 和 149,359 token。四秩均核对新包的显存保护、692 份权重转换记录和首个投影记录。首个命中行数分别为 7,948 与 7,886，混合事件分别有 24 和 23 个。两个任务 VTC 直接调用都是 **0**，不能用这两组宣称 VTC 的收益或下结论某一题触发了优化。

## S265–267　验证 32 条正文同时在途

将解决长输入乱序与解决短题排批分开。MMLU 一次 HTTP 内已经有 32 条提示，长输入是 32 次独立 HTTP 请求。本节只验证后者。第一阶段使用[原生客户端](burst230.py)的真实冻结请求体，在同镜像 Uvicorn、uvloop 与 httptools 中[回环](loop267.py)，不导入模型或初始化 NPU。每个变体 32K、64K 各跑 12 批，交替顺序。每条请求由独立线程和连接发出，有同一放行屏障。接收端比较原始字节摘要、提示长度、正文首次可读和完整到齐时刻。按到齐先后排序，不用响应完成名次替代正文顺序。预先要求每批 32 条正文全部按输入次序收齐，且最后一条正文开始可读的时间早于第一条完整收齐时间。

| 方式 | 32K 按序 / 重叠 | 64K 按序 / 重叠 | 判定 |
| --- | ---: | ---: | --- |
| S265 并行发送首段，保留 128 KiB 尾部 | 6 / 1 | 3 / 12 | 拒绝 |
| S266 另加 100-continue 和 1,448 字节 TCP 最大分段限制 | 12 / 12 | 0 / 12 | 拒绝 |
| S267 在 S266 上把并行首段固定为 16 KiB | 12 / 12 | 12 / 12 | 允许整模诊断 |

每列两个数字分别为按序批数与重叠批数，分母各为 12。S265 首次执行时模拟服务的立即回复触发传输时间检查失败，保留失败目录。后续所有版本都在 32 条完成写入后才进入响应读取，所有建连和正文发送时间计入。S266 提交时网关超时，核对实际进程和新目录后取回已完成的回执，没有重复执行。

[S267 客户端](overlap267.py)使用标准 HTTP 100-continue 握手确认接收端准备读取正文，32 个线程分别写入首段，所有线程完成首段后再按输入清单顺序连续交接余下正文。使用小发送缓冲区，期间不等待任何模型输出，不轮询服务负载，不按历史入批次序排序。完整客户端写入耗时 32K 为 183.91–194.50 ms，64K 为 378.96–389.79 ms。24 批中接收端 32 条正文共同在途的窗口最少分别为 0.353 和 0.676 ms。[离线复核](verify267.py)比对三版 72 批的全部 2,304 条回执。该结论不涵盖引擎实际入批和逐 token 结果。

## S268　真实整模准入

[控制器](control268.py)先检查 S264 结束，再按现有 MAIN 排队。服务端两组都保持自由排批，没有控制引擎或传入历史顺序。每个服务仍有两条独立预热，随后 32 线程同时放行，32 个原始请求体的前 16 KiB 并行写入，余下正文按输入序推进。每个请求固定输出 512。A1、A2 均为未改安装版，B1 仅增加 0.2.1。由于传输方式改变，必须用本轮对应的新 A，**不能替代原协议的正式计时或自由逐 token 结果**。

每档固定 A1 作对照，A2 仅检查重复性。任何一臂若有额外 APC 命中，或 64K 自然容量未达 924 块，则停止该档。两次原生必须 32/32 完整 ID 相同，首 token 的 HTTP 返回名次、流式分包宽度和全部可见执行步也必须一致。否则跳过该档 B1。每次服务退出后通过 MAIN 释放设备，再复核原始 SSE、环境、插件、身份和控制器回执。只用客户端日志验证实际服务端请求时不能断言服务器在某个微秒同时读到了 32 份正文。

2026-12-27 18:43:11 UTC，S264 第二份回执完成。18:43:14 UTC，S268 提交 32K A1。作业目录 `tw202-pairs.wire268.PwZ9pxVN`、身份和启动摘要见回执。这里仅记录已提交的队列，后续以原机同目录的逐臂审计、失败和终态为准。不能用离线回环推断整模结果。

## 在 yyp 复核

在维护者工作区进入本目录，令 `F` 为本目录绝对路径，`B` 为原机 `execution-20261202T131927Z` 留存根。以下为离线核对命令。先核对[执行摘要](../../../../.agents/experiments/exp-20261227-tokenweave-release-cohort.yaml)内的各阶段启动清单和进程回执，不使用历史 PID 操作设备。S264 的 `receipt264.py` 是 S252 封存目录内的 `ranks173.py`，对应 0.2.1。S265、S266 的中间脚本保留在原机，下文从原始收发记录复核。S267 的两个文件与原机逐字节相同。

```bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
D="$B/continuation-7d-20261217T090302Z/hypic-c16-v030.ij5eJbRr"
Y="$D/tw142-queue.utN3uESI"
L="$B/continuation-48h-20261226T090302Z.78m6y5ZG"
E="$B/e2e-48h-20261226T102424Z.2xVT5rEr"
J264="$L/tw264-release.I8CVvndZ";key264=b01ea31ddaa10d72477fe8bbe876417a7531cbeba5d3e35349b4e9b914884af9
(cd "$J264";echo "$key264  launch.sha256"|sha256sum --quiet -c -;sha256sum --quiet -c launch.sha256)
J265="$L/tw265-wire.e4hTKSf1"
(cd "$J265";echo '5184f9a60fbf725b919e5eb30f30cac9df47eca84ad40e24a514e3be2eda2b3a  evidence.sha256'|sha256sum --quiet -c -;sha256sum --quiet -c evidence.sha256;sha256sum --quiet -c launch.sha256)
J266="$L/tw266-wire.CRgCFSkf";J267="$L/tw267-wire.B5sTNscQ"
(cd "$J266";echo 'b76d8453e6ff85a7fbcdd6e235b7cfaeb57db94dcb598ee9d5d94ac22109dcdb  evidence.sha256'|sha256sum --quiet -c -;sha256sum --quiet -c evidence.sha256;sha256sum --quiet -c launch.sha256)
(cd "$J267";echo 'b3f38bd88462ce400d97a1d9cdb0d33e97a3021e26f5afd381740482b2ebf07a  evidence.sha256'|sha256sum --quiet -c -;sha256sum --quiet -c evidence.sha256;sha256sum --quiet -c launch.sha256)
J242b="$E/tw202-pairs.clean242.dMtgvpdb";key242b=cdb070deeebf2c5fa00acd7d6c000d577d47be257230a5a2210d7fa6a3f3ed15
(cd "$J242b";echo "$key242b  launch.sha256"|sha256sum --quiet -c -;sha256sum --quiet -c launch.sha256)
J268="$E/tw202-pairs.wire268.PwZ9pxVN";key268=fefd04e9abbdf527bf5c305feb07f1437aa5b26a60d786a10059541628ea48d4
(cd "$J268";echo "$key268  launch.sha256"|sha256sum --quiet -c -;sha256sum --quiet -c launch.sha256)
J269="$L/tw269-review.kBcjuira"
echo "20e10a3d25d4d507ef7ff4e1f2511145ab81b4de7e82bf2f956485bc166f34ae  $J269/review264.py"|sha256sum --quiet -c -
cd "$J269";echo "254479b3615b17f19fa410388d73faf483f91b1d9d06b6351153d3e3648db308  wire.json
f4a213c7f85f854183b227c0e039cac9004eb639447ca13b3ed1dd36f3d8224f  grade17.json
6840709b37d9471e29dcd3c32a6608c47c6529ddf2af331e5a6a2cd6f52d8a85  verify267.py"|sha256sum --quiet -c -
cmp "$L/tw264-claim.json" "$J264/identity.json";cmp "$E/tw268-claim.json" "$J268/identity.json";date -u
cd "$J269"
for f in overlap267.py loop267.py;do cmp "$J267/$f" "$F/$f";done
for f in review264.py verify267.py;do cmp "$J269/$f" "$F/$f";done
cmp "$J264/trial264.py" "$F/trial264.py";cmp "$J268/control268.py" "$F/control268.py"
python3.11 -B "$F/verify267.py" "$L" "$E" |cmp - wire.json
cd "$Y"
for i in 17 116;do python3.11 -B "$F/review264.py" "$J264" "$i" |cmp - "$J269/grade$i.json";echo "$i rechecked";done
```
