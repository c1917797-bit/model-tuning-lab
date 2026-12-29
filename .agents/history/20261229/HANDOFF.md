# 维护者接续 · 2026-12-23

2026-12-28 用户修订精度标准。两档最终目标为三轮正式配对整模输出吞吐增益中位数各 ≥10%，且各档各任务精度相对损失 <1%。按同一组完整样本，令 A、B 为原生与插件的答对数。要求 A 为正且 `100 × (A − B) < A`，不得先舍入。同步公布百分点差、原对转错或未判、首行判分覆盖率与自由调度逐 token 一致性。保留原数值、状态与同调度长程独立重算门槛，原零回退规则和自由调度逐 token 结果分列诊断。10% 同时是各档启动精度评测的条件。

[S371 设备映射版 0.3.0](../../../projects/qwen36-paper-portfolio/releases/q38_weave/0.3.0/README.md)　保留 0.2.0 冻结送测。新 wheel 由 vLLM 选择工作设备，物理编号仅记日志。两档服务分别通过四卡混合负载安装检查，另测物理 3、5 的索引放置。尚无其他四卡组整模结果，未沿用历史性能或精度。[运行回执](../../experiments/exp-20261228-tokenweave-portable-030.yaml)。

[S370 正式交付 0.2.0](../../../projects/qwen36-paper-portfolio/releases/q38_weave/0.2.0/README.md)　冻结单一 wheel 及对应的七个 Python 模块，标签 `q38-weave-v0.2.0`。[交付报告](../../../projects/qwen36-paper-portfolio/reports/Q38_WEAVE_020_RELEASE.md)分别列出同序证据、自由调度和业务分数。两档三轮实测吞吐增益中位数分别为 11.57% 和 15.50%，各档各项相对精度损失 <1%。同序观测未发现额外数值误差，原始 32K 深度失败、逐题回退和独立自由分歧保留。使用原制品及原回执，无新增模型测试。0.2.1、0.2.3rc1 保持实验身份。后续变更另开版本并按影响补证。

[S368–369 两档同序原生检查](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER364.md)已收尾。保留 0.2.0 交付和已有验收。0.2.3rc1 的两个独立启动每档分别全等 16,384 个输出 ID。没有加载 Weave、仅按本次请求内容入队的原生对照也分别逐位复现，含 32K 的 request-16、27 和 64K 的 request-17。对独立自由 A1、A2 仍仅 44/64 和 10/64，不能将候选重复性计作自由全等。没有重做正式轮次或题库。两队列已退出，目标 UTC 15:30:14 复查 MAIN 释放，2–5 卡空闲。禁止重发。后续只跟进新反例或可以保持独立原生基线的机制。

[S367 候选入口修复](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER364.md)已将真实加载检查移到模型启动及首条预热前。S366 首次调度误用 0.2.0 校验模式，已作废并释放，禁止重发。后续只查 `weave-48h-20261228T132024Z.8wVouQnw/stable367/queue.log`、`pid.json` 和原 owner。四个 worker 已报 0.2.3rc1。候选仍是隔离验证，正式双档计时、精度与 0.2.0 交付不变。

[S364–366 原生自然容量与长提示入队](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER364.md)已补 64K 第 2、1 轮并释放，禁止重发。计入既有第 3 轮后，同序原生 924 块与交付 0.2.0 的 49,152 个主测 ID 均相同，重现全部 82 条原自由差异。交付不变。新授权为 2026-12-28 13:20:24 到 12-30 13:20:24 UTC，另按目标启动时钟保守提前截止，MAIN 逐阶段轮转。独立实验 0.2.3rc1 的首个 64K 尝试已作废，仅归档 `weave-48h-20261228T132024Z.8wVouQnw/stable365/queue.log` 和原 owner。区分候选自稳定、对自由 A、同序原生，均不新增正式轮次。

[S363 自然容量跨窗口接续](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER363.md)已将旧回执和新执行根分离，修正 64K 准入和外层超时短于服务预算的问题。原机离线复核第 3 轮 16,384 个输出 ID 及第 2、1 轮入口，未新增上卡结果。窗口已到期，续期请求待答，未创建新授权或提交服务。仅在新授权后依次补 64K 第 2、1 轮原生自然容量对照，每阶段单独准入和释放，禁止重跑正式轮次。0.2.0 交付与自由调度差异不变。

[S361–362 自然缓存对照](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER361.md)重新核对 0.2.0 的 64K 三轮。第二轮 request-17 第 23 位偏离三轮 A，另两份原生 924 块服务均与 B 连续匹配 89 位。第三轮同序原生 924 块已全等，第一、二轮仅重建参数，未运行。没有改变 0.2.0 交付或自由结果。原设备授权到期，获新授权后仅补第二、第一轮自然容量原生对照，按 MAIN 逐次释放，不新跑正式计时。

[S358–360 第二步排批](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER358.md)复核 MMLU 两档各 439 包。两边均首步一条、次步排满的 25,882 条输出全等。54 个带时钟的诊断包未见取队过程中补入新到请求。原生首步多条或次步未排满时，rc2 排满仍产生 38 条差异，含 15468 和新增的 15478 未判。拒绝强制排满，保留符合用户 <1% 要求的 0.2.0，逐项零回退仍未通过。没有新模型运行或设备授权。后续仅在出现有独立证据的新机制或同调度原生反例时补测。

[S356–357 冷启动取队](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER356.md)在隔离候选 rc7 修复 rc4 判空后新到共享邻居绕过判定的问题。yyp 原版取队方法与存档输入共 384 次模拟，首步人数由 1、2、1 稳定为 1、1、1。该条件只覆盖 rc2 自由输出变化中的 25/63 条，不覆盖 0.2.0 全量回退或第 122 片第二步。没有新模型运行或设备授权。继续交付 0.2.0，保留严格逐项差异。只有可解释第二步变化的新机制或同调度新增反例才启动下一轮评估。

[S354–355 布局覆盖和三版对照](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER354.md)核对了 0.2.0 的 12 次正式服务。64K 仅第三轮第 598 步有未在同版数值校验中出现的直写布局，75/82 条首差早于该步或所在轮未执行该布局。七个选定分片按扩展判分，rc2 恢复 13/15 次相对原生的失分，但两档各丢失 5 次交付版独有的正确回答。保留 0.2.0 和全量结论。自由调度完全一致和逐题零回退未通过。本次只读原机存档，2026-12-28 10:24:24 UTC 设备授权已到期，无待重发作业。

[S352–353 MMLU 独立核分与执行时序](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER352.md)从 57 份测试表重判 56,168 份回答，原始成绩逐项吻合。单一 0.2.0 交付结果不变。按严格末行，7 次首行失分中插件有 6 次答对，另 1 次未判。扩展格式及选项原文检查覆盖约 94.9%，两档各有 9 次原对变明确错，含共同的 2111。第 017 组原生按 B 的入批和容量重现两档输出。64K 这道题所在包未执行直接写出或候选投影。保留自由调度和逐项回退问题，待出现同排批新反例或独立稳定调度实现再按实时授权补测。本次仅离线读证。

[S350–351 交付版逐步状态](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER350.md)已用同一 0.2.0 wheel 在两档同序请求下补测候选。两组每档 17,408 个提交位置全等，分别有 434,688 和 769,024 份目标活跃缓存摘要全等。32K 原深度检查仍为假，两臂各 136 条逐位置相同，按既有换块规则未解释项为 0。64K 原检查通过。10:00:07 UTC 两次作业均已退出并释放。自由调度与逐题零回退尚未通过，用户修订的交付结果不变。新证据或可独立稳定排批的实现出现时再评估，按实时授权调度。

[S343–349 普通安装复核](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER343.md)补齐 0.2.0 默认安装两档的独立原生重算。原生按本次观察顺序入队，自动分配 KV，32K 与 64K 各 16,384 个输出 token 全等，覆盖相对 A1 的 12 和 28 条差异。自由调度结果仍保留。首末选项冲突按未知处理后，给定配对判分假设下的净损失上界为 0.52782% 和 0.83801%。未改 wheel、原判分或正式轮次。解压包后用 `python tools/verify348.py` 离线复核。09:26:42 UTC 复查 MAIN 与 2–5 卡已释放。

[S337–342 统一版交付](../../../projects/qwen36-paper-portfolio/reports/Q38_WEAVE_020_RELEASE.md)沿用同一 q38_weave 0.2.0 wheel 的 S206 双档三轮和 S227 全量精度。32K 吞吐 +11.57%，64K +15.50%。GSM8K、HumanEval 两档均持平，MMLU 相对损失 0.26339% 和 −0.08787%。保留 5 和 2 次原对变未判，首行覆盖约 9.2%，自由全等 71/96、14/96。S338 在原生服务环境以 pip 普通安装，通过追加插件名运行两档，每档完整返回 32 × 512。S342 校正 64K 读取器版本断言后，两档四个 worker 全部核实命中，08:54 UTC 复查已释放。无待重发作业。下方各期结论沿用当时门槛，0.2.1 和 0.2.2rc 的性能与精度不得拼接到本次交付。

## 历史阶段

[历史双档 10% 无损验收](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER149.md)和[回执](../../experiments/exp-20261223-tokenweave-ten-percent.yaml)。以最新阶段为准，历史轮次、失败和命令仅供复核。

[S333–336 引擎收件与实际排批](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER333.md)和[回执](../../experiments/exp-20261228-tokenweave-add-timeline.yaml)。32K 第 122 片 rc4 加观测，91 个实例已绑定。第二包首条后的 31 条发送均完成，第二轮取队列前仅 29 条入队。与同序原生完整匹配 90/90，对冻结 A 仍 70/90，两题原对转未判。最长轮询只在目标包与历史第二步人数一致，独立 12 包为 0/12。拒绝以此切分。08:22 UTC 结束，四卡释放。原门槛保持。只推进能保留既有对齐样本且在独立数据上有依据的方案，勿重复同一实验。

[S327–332 自由排批与原生重复题](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER327.md)和[回执](../../experiments/exp-20261228-tokenweave-layout-invariance.yaml)。yyp 原机离线复核。固定列分区在真实投影回放中会改变 29,568,301 个原本稳定的 BF16 元素。两档原生各有 27 对相同输入，15 对输出不同，首行判分冲突为 0。旧版全部 7 次失分落在预测归约分区变化组。前缀唯一分界未覆盖失分。保留逐项和逐 token 门槛，不发布。后续只验证不依赖历史分组、能保留既有对齐样本的入批机制，按请求实例而非提示摘要去重复核。

[S322–326 两道首行未判的排查](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER323.md)和[回执](../../experiments/exp-20261228-tokenweave-executor-fifo.yaml)。32K 第 122 片 rc5 在第二包提交时队列 0，轮询时 31，分批策略未采用。rc6 关闭整步全短输入的 GDN 优化写出和混合投影，四秩零命中。两版各与同调度原生 D 完整匹配 90/90，与历史 A 匹配 70/90。首行 40 对 42，15468、15478 仍从原对变未判。保留异步关停故障记录。两版均未准入，勿重复同一实验。

[S311–321 空闲控制消息和双档分片复核](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER314.md)和[回执](../../experiments/exp-20261228-tokenweave-coarrival-and-holdout.yaml)。0.2.2rc4 在第 017 片受控复验从 359/384 恢复至 384/384，25 条均恢复，无新增。自然运行 32K #017 的 119,473 个 token、64K #071 的 20,336 个 token 各 384 条全等，均未触发冷路径。64K 结束后有一次输出处理器异常，检查退出码 0。原有 32K #122 的 15468、15478 两题，rc2 首行未判、末行均对，首个 token 已不同。原判保持。优先解决第二步排批漂移。两档旧计时不重跑，不继承给候选。

[S303–310 串行全量与七个历史失分分片](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER310.md)和[回执](../../experiments/exp-20261228-tokenweave-regression-cohort-and-full-serial.yaml)。0.2.1 的 64K GSM8K 和 HumanEval 共 1,483 条、528,627 个输出 token 全等。0.2.2rc2 的 32K 对原生 1,563/1,626 条全等，仍有第 15468、15478 题从原对变未判。64K 768/768。无 Weave 受控原生对照按固定服务 474/474 条与 rc2 一致，63/63 条自由差异均复现。S290 至 S310 已收尾，2–5 卡已释放。保留自由失败和已有三轮，不重复提交。未通过整体无损。

[S301–302 同一独立插件通过双档第 116 片](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER302.md)和[回执](../../experiments/exp-20261228-tokenweave-shared-subblock-candidate.yaml)。[0.2.2rc2 的源码、wheel 和安装说明](../../../projects/qwen36-paper-portfolio/plugin/q38_weave/candidates/0.2.2rc2/README.md)已单独归档。两档第 116 片各 384/384 全等，148,870 个 token，原生和候选均判对 24，32K 新增的 22 条在本次消失。S303 原队列按档检查第 017 片。S290 64K 0.2.1 GSM8K 前 640 条全等。旧三轮与新候选分别记录，未完成整体无损。

[S297–300 独立安装和实际形状核对](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER300.md)和[回执](../../experiments/exp-20261228-tokenweave-clean-intake-and-coverage.yaml)。0.2.2rc1 移除诊断扩展后单独运行，第 116 片 64K 384/384，32K 362/384，两档冻结均零退步。32K 尾批新变 22 条，仍未过无损。S298 验明原生自比 67/96、16/96。S299–300 的 GDN 写入覆盖缺口无法解释至少 50/82 条变化。原三轮 32K +11.57%、64K +15.06% 仍按原版本记录。S290 64K GSM8K 前 384 条全等，继续单并发原队列。S302 新候选已分开排队，先读原机结果再决定扩测。

[S296 同序目标状态与跨配置复核](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER296.md)和[回执](../../experiments/exp-20261228-tokenweave-state-and-cross-profile.yaml)。S291 已过 64K 第二轮同序目标模型活跃缓存和采样核对，每臂 1,490 步、762,880 份状态摘要。S295 在 32K 第 116 片复核热前缀策略，384/384 全等，两档为同一组题。独立诊断不能与正式计时合并，仍未达成自由调度无损。S290 64K HumanEval 全量通过、GSM8K 首片 128/128 全等，其余查 S290 队列与 S296 自动复核终态，不重复执行。

[S290–295 新包 HumanEval 与 MMLU 前缀复核](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER294.md)和[回执](../../experiments/exp-20261228-tokenweave-release-quality-and-state.yaml)。32K 沿用相同路径 +11.57%，64K 0.2.1 +15.06%，各 3/3。新包 64K HumanEval 164/164 条全等，双方 160 分。单独的短前缀试验使 64K 第 116 片从 356/384 到 384/384，14719 恢复。首批缺策略记录，原审计失败保留，S294 独立核对全部输出。自由调度无损未通过。查 S290、S291、S295 身份与最新回执，禁止重复申请。

[S284–289 64K 三轮同序重算和短题接收试验](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER285.md)和[回执](../../experiments/exp-20261227-tokenweave-natural-order-and-receiver.yaml)。两档最终验收各 ≥10% 且无损。32K 沿用 0.2.0 3/3 +11.57%，64K 0.2.1 3/3 +15.06%。自由全等 71/96、14/96，MMLU 原对变未判 5 / 2。S252 的三份 B 在自然 924 块下由独立原生完整复现 96/96，包括 82 条变化，原生三轮间两两全等仅 16/96。32K 071 分片只观测、直接接收、首步内尝试接收对历史 A 各 366、331、361/384。后两种都消除了迟到，仍未过无损，不进入产品。六个任务已结束，保留独立 wheel。停止重复这类收包干预和同序重算。下一步优先排查相同输入、容量和可见轨迹仍有差异的实证，保留原生重复性和原判。

[S281–283 关闭开发接口的投影复核](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER281.md)和[回执](../../experiments/exp-20261227-tokenweave-asgi-projection.yaml)。两档最终验收各 ≥10% 且无损。32K 沿用 0.2.0 3/3 +11.57%，64K 0.2.1 3/3 +15.06%。原自由全等 71/96、14/96，MMLU 原对变未判 5 / 2。单一 0.2.1 在 32K 014、64K 017 各 384 题，实测首次投影 8058 / 8002 行，各两原生和一插件逐 token 全等。共同评测中间件相对历史原生改变 511/768 条输出，32K 仍有 4 题失分。未改用户包，不将中间件纳入产品。六个任务均已结束并复判。禁止重复发起或直接扩大同类试验，下一步应保留原始入批行为。

[S277–280 同包提交复核](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER277.md)和[回执](../../experiments/exp-20261227-tokenweave-stock-submission.yaml)。两档最终验收各 ≥10% 且无损。32K 沿用 0.2.0 3/3 +11.57%，64K 0.2.1 3/3 +15.06%。原自由全等 71/96、14/96。原 MMLU 5 / 2 原对变未判保留。安装版私有套接字共同提交诊断已全部结束，两次独立原生和一次 0.2.1 在 32K 的 90/90、64K 的 384/384 题逐 token 全等，相对历史原生仍有 1 / 2 题失分。未命中投影，不替换原判。只在已证明有真实命中且可以改变交付判定时追加上卡。先找不依赖开发接口的原生可重复提交方式，禁止重跑相同队列。

[S270–276 长请求全等与失分重算](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER270.md)和[回执](../../experiments/exp-20261227-tokenweave-overlap267-native272.yaml)。两档最终验收各 ≥10% 且无损。32K 沿用 0.2.0 3/3 +11.57%，64K 0.2.1 3/3 +15.06%。原自由全等 71/96、14/96。新客户端单轮 0.2.1 两档各 32/32 全等，+9.94% 和 +15.86%，不计正式。64K 两分片的 46 条变化已全部由同序原生重现，160/160 全等。原 MMLU 全量 5 / 2 原对变未判与新版局部新增 14719 仍保留。S268、S270、S272、S275 均已结束，S270 审计失败由 S275 回读修复。勿重复发起。优先解决单个 HTTP 内多条提示的自然入批可重复性，禁止向用户插件写入历史次序。

[S264–269 新包 64K 失分复判与长请求传输](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER264.md)和[回执](../../experiments/exp-20261227-tokenweave-release-cohort.yaml)。两档最终验收各 ≥10% 且无损。32K 沿用 0.2.0 3/3 +11.57%，64K 0.2.1 3/3 +15.06%。S264 两个分片已结束。新版对原生 722/768 全等，两处旧失分恢复，新增 14719。旧全量 5 / 2 原对变未判不变。S267 双档 24 批回环均按序且传输重叠。S268 已提交，查 tw202-pairs.wire268.PwZ9pxVN 的实际终态和逐臂回执，禁止重复发起。传输方式改变，仅限独立诊断。

[S262–263 原生跨卡求和首差与自由调度反例](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER262.md)和[回执](../../experiments/exp-20261227-tokenweave-worker-binding.yaml)。两档最终验收各 ≥10% 且无损。32K 沿用 0.2.0 3/3 +11.57%，64K 0.2.1 3/3 +15.06%。两档全量 MMLU 仍有 5 / 2 原对变未判。32K 分片 122 的两种原生入批分别 90/90 复现，15468、15478 全部提示行在四卡首层 O 投影本地输出相同，首个观测差异在求和后。49 条相同局部值的归约变化均符合旧分区模型。S263 两次原生仍有 22/90 输出不同，拒绝 CPU 调度方案，未启动 B1。均已结束。按 PAPER262.md 的准入条件继续，只补实质新机制，不重复启动已完成的控制或全量队列。

[S254–261 新版 64K 三轮与精度定位](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER254.md)和[回执](../../experiments/exp-20261227-tokenweave-q64-retest-and-fifo.yaml)。0.2.1 的 64K 已按原生 A 配对三轮，吞吐中位 +15.06%，自由 14/96。32K 路径未变，旧包 3/3 +11.57%。单一独立 wheel 普通加载已验证。两档各 ≥10% 且无损，MMLU 原对变未判 5 / 2 未过。S251、S252 均已结束。勿重复计时或重复原全量。S254、S256 排批策略已淘汰。冻结退化五次从首 token、两次从第二个 token 出现。S259 三种输出层行数均未改变这 90 题的首选，S261 未证明第一层投影导致失分。下一步用实际 worker 请求摘要绑定上游层间差异。

[S248–253 双档普通安装和独立原生重算](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER248.md)和[回执](../../experiments/exp-20261227-tokenweave-long021.yaml)。0.2.0 正式 32K / 64K +11.57% / +15.50%，MMLU 原对变未判仍有 5 / 2。单一 0.2.1 wheel 普通安装两档均四秩实际命中，64K 此次 APC 多命中 60,928 个 token，拒绝计时。S245 逐层原生重算已通过所测项，S248 受控原生复现 S244 全部 30 条变化，不能判自由无损。先核对 S251 的实际 claim 和 S253 等待记录，再核对 S252，每轮只补同条件缺项，禁止重复申请。两档各 ≥10% 且无损，未通过交付。

[S242–247 独立安装和 64K 对照](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER242.md)和[回执](../../experiments/exp-20261227-tokenweave-integrated-021.yaml)。0.2.0 正式 32K / 64K +11.57% / +15.50%，MMLU 原判 5 / 2 回退仍在。0.2.1 安装、注册、回退通过。64K 有界 32/32，原始同时放行 2/32、诊断 +15.13%。对三轮原生均稳定的请求 17 首差 99。先读 S245 终态，禁止重复申请，补普通安装四秩实际命中，追查自由分歧。两档各 ≥10% 且无损，未通过交付。

[S239–241 分阶段显存检查](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER239.md)和[回执](../../experiments/exp-20261227-tokenweave-phase-memory.yaml)。原版 32K / 64K 各三轮 +11.57% / +15.50%，最终各 ≥10% 且无损。64K 候选自然容量 924 块，受限客户端自由 A1/B 全等 32/32，零重试、零 OOM，诊断 +14.50%。MMLU 原判 5 / 2 回退仍在。四卡已释放。下一项将 S241 的 64K 准入和切换清理并入单一插件，移除观测扩展，补验变更路径与原始客户端，分开解决 MMLU 入批。不能继承旧版验收或再做同序回放。

[S234–238 64K 缓存容量验证](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER235.md)和[回执](../../experiments/exp-20261227-tokenweave-bounded-client.yaml)。32K / 64K 各三轮 +11.57% / +15.50%，最终各 ≥10% 且无损。MMLU 原判 5 / 2 回退仍在。64K 受限发送缓冲区的独立原生两次 32/32，相对插件 24/32。仅将诊断原生的 KV 容量从 924 改为 892 即与插件 32/32 全等。S238 复核完毕，四卡释放。优先核实 B 混合分支临时张量寿命和启动预算，不强改容量或挪用诊断原生，不再重复已完成计时和同序检查。

[S231–233 复核 MMLU 回退](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER232.md)和[回执](../../experiments/exp-20261227-tokenweave-reverse-native.yaml)。两档正式三轮 +11.57% / +15.50%，最终各 ≥10% 且无损。六组反向原生检查共 2,304 条、980,852 个 token 全等，重现 286 条差异。合并 S217、S227，七次回退均有双向验证。原判 5 / 2 仍未通过。第 104 组超时后独立续跑通过，四卡释放。不重复同序诊断，优先保留原生 A 的自由调度改进。

[S229–230 自由调度诊断](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER230.md)和[回执](../../experiments/exp-20261227-tokenweave-free-ingress.yaml)。两档正式三轮吞吐中位增益 +11.57% / +15.50%，最终门槛各 +10% 且无损。MMLU 原对变未判仍为 5 / 2。单核原生两次 37/384 条不同。32K 双原生与一次插件在相同新客户端下 32/32 全等，单对 +10.52%。64K 两次原生仅 5/32 全等，按预案跳过 B，已释放。保留原判，不复跑旧队列。下一步核对批内首差，不能用诊断代替自由无损。

[S227–228 统一版全量精度及自由入批](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER227.md)和[回执](../../experiments/exp-20261227-tokenweave-full-qa.yaml)。双档性能三轮 +11.57% / +15.50%，达到 10% 尚缺 0 秒。统一版 GSM8K、HumanEval 两档全量全等。MMLU 两档各 14,042 已复判，自由原对变未判 5 / 2，同序七组全等。S209、S225、S226、S228 和两次独立终审均结束，2–5 卡已释放。首步线程试验收全仍差 18 条，未发版。先验证未改原生在相同外部到达条件下的自由入批稳定性，勿重跑已完成队列或按答案指定边界。无损仍未通过。

[S226 自然容量与独立复验](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER226.md)和[回执](../../experiments/exp-20261227-tokenweave-path-and-client.yaml)。64K 第三轮 D 自然 924 块、仅按 B 观测顺序入场即重现 16,384 个 ID，不据此宣称自由通过。GSM8K 两档已核 1,280、1,152 题全等。独立客户端复核 408 份历史响应。先查 S209、S225、S226 已有进程和终态，S226 在前两者结束后运行。

[S225 原生排批和数值核对](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER225.md)和[回执](../../experiments/exp-20261227-tokenweave-pool-and-numerics.yaml)。双档性能已通过，各 3/3，GSM8K 各 1,152 题全等。S221 已退出，第 071 组 356/384，出现 13 条晚到。MMLU 原对变未判仍为 5、2 次。先核对 S209、S224 和 S225 的 MAIN、终态与自动复核，不重复提交。

[S223 真实排批与容量复核](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER223.md)和[回执](../../experiments/exp-20261227-tokenweave-second-step-capacity.yaml)。32K GSM8K 已核 1,152 题，64K 已核 1,024 题，逐 token 一致。S221 第 122 组第二次轮询时所有请求均已取走，原生 A 仅 70/90 一致。先核对第 071 组和 S209 新分片。保留自由失败。

[S222 统一版交付说明复核](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER222.md)和[回执](../../experiments/exp-20261227-tokenweave-release-recipe.yaml)。已回查 12 个正式服务及 408 条请求，指标一致。性能通过，MMLU 和自由调度仍未通过。继续 S209 与 S221 原队列。

[S221 原生输入队列时序诊断](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER221.md)和[执行记录](../../experiments/exp-20261227-tokenweave-free-intake-probe.yaml)。已启动独立控制器，在 S209 分片间经 MAIN 轮转检查 32K 第 122 和 071 组。先查队列和终态，使用 read221.py 复核。S209 继续优先，正式计时复用 S206，无损仍未通过。

[S220 双档首差与精度进度](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER220.md)和[回执](../../experiments/exp-20261227-tokenweave-intake-census.yaml)。两档 GSM8K 分别已核 1,024/1,319，均逐 token 全等。MMLU 所有 69 个出现输出变化的包在前两步已有可见差异，第二步 B 较少及较多均有回退。保持无损拒绝，先查 S209 原队列及已有 26 份终审进程。

[S219 双档终验与精度复核](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER219.md)和[回执](../../experiments/exp-20261227-tokenweave-goal-alignment.yaml)。两档最终目标均为三轮配对整模吞吐提升中位数 ≥10% 且精度无损。0.2.0 两档性能已过，复用 S206。HumanEval 全等，GSM8K 前 19 份合并回执中 32K 已核 1,024 题、64K 已核 896 题。MMLU 全量仍有原对变错，自由调度未过，继续补齐精度与交付。

[S217 同序原生逐条重现 38 条差异](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER217.md)和[回执](../../experiments/exp-20261227-tokenweave-native-coverage.yaml)。第 071、122 组的控制已闭合，选择分片上的 38 条自由差异均由同序原生重现，保留无损拒绝。优先核实 tw209-serial.TRU5Lrmx，GSM8K 32K 已复核 768 题，64K 已复核 640 题。仅补缺项，不重复控制或 S206 计时。

[S216 原生计算复现第 122 组的全部差异](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER216.md)和[回执](../../experiments/exp-20261227-tokenweave-native-boundary.yaml)。同序原生完整重现 B 的 19 条、D 的 20 条变化。两个原生对照只改变一个请求的入批步次，另八个请求的输出发生变化，保留自由拒绝。GSM8K 前 512 题两档均逐 token 一致。优先核实 tw209-serial.TRU5Lrmx 和 tw216-native.yQs0VOVt 的第 071 组对照。

[S215 两档失分分片实验收尾](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER215.md)和[回执](../../experiments/exp-20261227-tokenweave-free-64.yaml)。GSM8K 前 384 条两档原生与插件均正确 366 条，全序列一致。S212 已终止并复核，额外钩子在 64K 两个选定分片全等，32K 仍有失分。保留正式拒绝。优先核实 tw209-serial.TRU5Lrmx 和 tw215-native.mrwEzs3X 的原机终态及控制回执。

[S214 五个 32K 分片自由实验及整段核对](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER214.md)和[回执](../../experiments/exp-20261227-tokenweave-free-32.yaml)。GSM8K 两档各完成前 256 条独立复核。实验 D 在选出的 1,626 条中将与原生不同的序列从 147 条降至 38 条，保留新增失分，无损仍拒绝。优先核实 S209 及 S212 末组 64K 第 116 组。修正 cross213.py 的第 071 组来源。

[S213 排批跨组反例及 GSM8K 首片](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER213.md)和[回执](../../experiments/exp-20261227-tokenweave-free-cross.yaml)。两档 GSM8K 各 128 题全等。独立实验 D 在 32K 第 014 组全等，第 122 组仅 70/90，新增第 15478 题失分，拒绝合入。继续核实 S209 及 S212 后三组，见 cross213.py。保留正式计时和无损拒绝。

[S212 双档 HumanEval 与排批诊断](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER212.md)和[回执](../../experiments/exp-20261226-tokenweave-human-and-idle.yaml)。0.2.0 两档 HumanEval 均与原生同为 160/164，逐 token 全等。GSM8K 继续核实 tw209-serial.TRU5Lrmx。另加实验钩子的第 017 组两档各 384 条全等，核实 tw212-burst.DpDhqtQl 其余五组。保留 S211 全量拒绝和 S206 计时，不将实验收益归入正式包。

[S211 统一版 MMLU 双档全量复判](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER211.md)和[回执](../../experiments/exp-20261226-tokenweave-mmlu-final.yaml)。两档各 14,042 题完成，S200 和 S202 均已结束。32K 冻结正确 1,139 → 1,136，64K 为 1,138 → 1,139，首行仅约 9.2% 可判。七次原对变未判，自由无损未通过。S209 正在补单并发 HumanEval、GSM8K 的 B，S211 按 MAIN 轮转诊断第 2122 题及全组自由分歧。先核对两队列进程身份、终态和原始证据，勿重跑正式计时。

[S209 与 S210 两档统一版任务精度接续](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER209.md)和[回执](../../experiments/exp-20261226-tokenweave-serial-fill.yaml)。优先核实 S200 的第 017 组及 S202 的独立全量复判。已复核每档 13,658/14,042，32K 新增第 1731 题原对变未判。S208 三组 858 条同序全部逐 token 一致，自由分歧仍保留。S210 接续复核第 014 组。S209 等待原统一版 MMLU 补测结束，之后只补单并发 HumanEval、GSM8K 的 B，检查原机身份与终态，勿重复启动。

[S208 统一版补测与 64K 三轮原生复核](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER208.md)和[回执](../../experiments/exp-20261226-tokenweave-order-64.yaml)。S195 原目录已闭合并保留拒绝，优先检查 S200 补测、S202 独立检查和 S208 三组受控验证，勿重启 S195。统一版 32K、64K 分别已复核 13,274、13,146 题，32K 新增第 15468 题原对变未判。两档正式计时已经通过，受控原生复现全部 107 个分歧请求轮次，自由无损未通过。

[S207 自由排批与独立原生复核](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER207.md)和[回执](../../experiments/exp-20261226-tokenweave-order-32.yaml)。统一版 MMLU 各 13,056/14,042，三条原对变未判仍保留。先检查 S195 尾包、S200 旧题补测及 S202 独立检查，再读 S206、S207 诊断终态。32K 三轮同序原生完整复现 25 个分歧请求轮次，自由 A/B 仍只有 71/96 条全等。双档正式计时已结束，不追加计时。

[S206 双档三轮正式性能通过](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER206.md)和[回执](../../experiments/exp-20261226-tokenweave-both-formal.yaml)。32K、64K 吞吐增益中位数 +11.57%、+15.50%。保留所有正式轮，不重跑。第 116 组后统一版各 12,672/14,042，32K 第 9134、14719 及 64K 第 14735 题原对变未判。先核对 S195、S200、S205 和 S206 的原机回执，S202 计时已结束，独立复核仍等待全量。

[S205 32K 三轮正式吞吐通过](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER205.md)和[回执](../../experiments/exp-20261226-tokenweave-q32-r3.yaml)。32K 吞吐增益中位数 +11.57%，64K 两轮 +15.50%、+15.61%。第 113 组后 MMLU 统一版每档 12,288/14,042。第 9134 题仍拒绝。S205 控制器仅在 S202 两档计时结束后按 MAIN 逐段穿插，不重复启动。

[S204 32K 正式第二轮](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER204.md)和[回执](../../experiments/exp-20261226-tokenweave-q32-r2.yaml)。32K 前两轮 +11.69%、+9.84%，第三轮需达到 10%。64K 第二轮 A 已封存，现有控制器继续。保留第 9134 题拒绝及自由差异。

[S203 首轮正式 A/B](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER203.md)和[回执](../../experiments/exp-20261226-tokenweave-formal-r1.yaml)。32K +11.69%，64K +15.50%，各 1/3。自由逐条相同 21/32 和 6/32，保留第 9134 题拒绝。第 110 组后统一版各 11,904/14,042。S195、S200、S202 按原队列继续。

[S202 两档三轮正式计时与全量自动复核](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER202.md)和[回执](../../experiments/exp-20261226-tokenweave-paired-admission.yaml)。先核对 S195、S200、S202 的原机身份与回执。统一版截至第 107 组每档 11,520/14,042，32K 第 9134 题拒绝仍在。按同调度原生逐项重算通过计时准入，两档正式轮转已启动。原生重复、自由 A/B 和受控长程分别判定。禁止重复启动已在运行的队列。

[S201 统一插件两档整模诊断](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER201.md)和[回执](../../experiments/exp-20261226-tokenweave-measure-pair.yaml)。32K +11.41%、64K +15.08%，各一次对封存 A。自由全等 20/32 和 3/32，受控原生重算均 32/32。三轮正式仍各 0/3。第 101 组后各 11,648/14,042，继续 S195 后接 S200。保留第 9134 题拒绝，避免重复跑原始诊断。

[S199–200 双档端到端交付与全量补齐](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER199.md)和[回执](../../experiments/exp-20261226-tokenweave-unified-coverage-098.yaml)。yyp 物理 2–5 经 MAIN 轮转，最晚目标机 UTC 2026-12-28 10:24:24 收口。第 098 组后各 11,264/14,042，统一版 10,368。优先核对 S195、S200 和两项统一版自由长程诊断的终态。保留第 9134 题拒绝，旧版前 896 题仅补统一版 B。正式仍各 0/3。

[S198 受控插件 384 题逐 token 全等](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER198.md)和[回执](../../experiments/exp-20261225-tokenweave-071-controlled-verify.yaml)。原始自由 A/B 21 条、补收诊断 D 的 18 条仍保留。首条立即执行再尽量装满，三包均匹配原 B，不能据此签署无损。按 S194、S195 接续全量 MMLU，保留 9134 拒绝，不重复跑这组。

[S197 原生复测与第 077 组](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER197.md)和[回执](../../experiments/exp-20261225-tokenweave-native-stability-077.yaml)。两档已配对各 8,576/14,042，含旧版 896。原生同配置复测自身有 16 条变化，完整重现诊断 D 的 14/18 条差异。其余 4 条在 8939 包内。保留所有原始拒绝，优先完成全量 MMLU，S194、S195 按原窗口交接。

[S196 第 071 组独立诊断](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER196.md)和[回执](../../experiments/exp-20261225-tokenweave-free071-activity.yaml)。32K 分歧从 21 条变为 18 条，实际补收发生在另一包，无损仍拒绝。保留 S194 原队列和 S195 独立续期，不把重复诊断计入覆盖。优先核对后续同形状分歧。

[S195 接续 48 小时](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER195.md)和[回执](../../experiments/exp-20261225-tokenweave-next-window.yaml)。yyp 物理 2–5 卡依 MAIN 共享轮转。用户将截止时间从北京时间 2026-12-26 17:03:02 续至 2026-12-28 17:03:02。先核对 S194 和 S195 两份身份、终态与缺项。保留第 9134 题拒绝，优先完成 MMLU。

[S194 第 071 组冻结回退](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER194.md)和[回执](../../experiments/exp-20261225-tokenweave-mmlu-071-first-rejection.yaml)。32K 第 9134 题从答对变为首行未判，第 9242 题反向变化。原始无损判定拒绝。复核 071 后只接续尚缺的 MMLU 题目，核对 tw194-tail.zBLXxjqe 的身份、终态和现有 2–5 卡授权。不得重复启动。

[S193 双档 MMLU 068 与 64K 自由排批](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER193.md)和[回执](../../experiments/exp-20261225-tokenweave-mmlu-068-burst.yaml)。保留 S180 控制器 2666495 / 718181062 与观察进程 2733547 / 719318845。071 起按现有组别复核。原生两档也有 18 条变化，尤其关注 9242。独立诊断未证实收包触发，不能合入全量。

[S192 排批对照与 MMLU 062](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER192.md)和[回执](../../experiments/exp-20261225-tokenweave-mmlu-062-admission.yaml)。C32、C64 共重现 44 条变化，D64 保留原生容量仍重现 28 条。独立复核 056、059，038 未唯一分组。保留原 065+ 队列。

[S191 64K 原生重现 28 条变化](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER191.md)和[回执](../../experiments/exp-20261224-tokenweave-q64-controlled-mmlu.yaml)。64K C 在 19:40:25 UTC 退出，029 的 64K A 已接手并完成。32K C 仅完成检查，目录 tw191-check.H1tkPrNz，先核 32.start、32.queue、32.exit 和 MAIN。

[S190 第二步排批与末行退化](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER190.md)和[回执](../../experiments/exp-20261224-tokenweave-mmlu-026-second-step.yaml)。统一版累计每档 1,152 题，旧版 896 题分列。第 029 组 32K A 已由原控制器准入。自动复核仍用 2733547 / 719318845。

[S189 逐批检查相同形状下的分歧](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER189.md)和[回执](../../experiments/exp-20261224-tokenweave-sealed-cohorts.yaml)。复核进程 2733547 / 719318845 已运行，结果 tw189-watch.FIQn5SY9。另核原控制器 2666495 / 718181062。

[S188 第 023 组先核排批再复查回答](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER188.md)和[回执](../../experiments/exp-20261224-tokenweave-mmlu-023-shape-first.yaml)。两档 B 已正常释放，原控制器等待 026。先查身份与封存清单，勿重发。

[S187 全目录核对与第 023 组原生对照](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER187.md)和[回执](../../experiments/exp-20261224-tokenweave-catalog-paired-prefix.yaml)。两份原生已完成，第 023 组 32K B 按 MAIN 等待，核实身份后读取回执。原机地图目录 tw187-quality.hx3qzz23。

[S186 MMLU 变化题评分覆盖](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER186.md)和[回执](../../experiments/exp-20261224-tokenweave-paired-parser-coverage.yaml)。第 023 组 64K A 已由原控制器调起。连接超时后核对同一原机目录，未重启服务。继续同档配对。

[S185 预填充分块与第 2504 题](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER185.md)和[回执](../../experiments/exp-20261224-tokenweave-prefill-admission-020-023.yaml)。第 023 组 32K A 已释放并复核，原控制器等待 MAIN。保留格式目录 tw185-format023.Tz4l0BVE，后续同档对照只补缺项。

[S184 交付版 MMLU 020 四组复查](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER184.md)和[回执](../../experiments/exp-20261224-tokenweave-unified-mmlu-020.yaml)。第 020 组完整释放，tw180-q32-023a.4XXAwwsR 已在四卡运行。继续原控制器，先核实 PID 与启动时钟。

[S183 统一包计时入口与原生格式复查](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER183.md)和[回执](../../experiments/exp-20261224-tokenweave-unified-paired-entry-native-mmlu.yaml)。tw180-q32-020b 已确认四秩加载 0.2.0。查原作业和 64K 后继，再按格式与批次复读。计时须指定统一版入口，沿用独立准入检查。

[S182 64K 受控原生重算](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER182.md)和[回执](../../experiments/exp-20261224-tokenweave-q64-recompute-release.yaml)。原生 C 已退出 0，three.json 与独立复核相符。tw180-q64-020a.vsaEGAYo 在 15:51:16 UTC 接手，下一步核对两档统一版 B。

[S181 统一版 64K 自由长程](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER181.md)和[回执](../../experiments/exp-20261224-tokenweave-q64-release-free.yaml)。64K 已释放。tw176-control.fiX64tZe 等待 MAIN 做原生对照，先查三组结果和退出记录。MMLU 已进入 tw180-q32-020a。

[S180 统一版精度接续](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER180.md)和[回执](../../experiments/exp-20261224-tokenweave-unified-mmlu-continuation.yaml)。原候卡控制器已暂停，无子进程。tw180-release.PXYluumt 等待 tw174-long64-gvfrpp0e.9m64qnwH 自然释放。先查两个回执，不要再次发车。

[S179 32K 原生重算](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER179.md)和[回执](../../experiments/exp-20261224-tokenweave-q32-release-recompute.yaml)。第 017 组 32K MMLU 384/384 输出一致，冻结 373 题未解析。接续 64K。

[S178 交付件代码复核](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER178.md)和[回执](../../experiments/exp-20261224-tokenweave-release-code-audit.yaml)。目录与包名变化不触发全量复跑。按 S177 句柄查当前精度与逐 token 结果。

[S177 64K 验证时限](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER177.md)和[回执](../../experiments/exp-20261224-tokenweave-q64-verification-clock.yaml)。旧版 MMLU 已恢复。新 32K 原生对照和 64K 数值验证独立等待第 017 组交接。

[S176 统一版 32K 长程](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER176.md)和[回执](../../experiments/exp-20261224-tokenweave-release-q32-long.yaml)。8 条首差均在首次包宽变化的首个 token。核对 64K 长程终态和 32K 独立原生入场对照。

[S175 长程交接](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER175.md)和[回执](../../experiments/exp-20261224-tokenweave-long-admission.yaml)。32K 已获卡，64K 首次候卡超时，核实未进 MAIN 后重新等待。按启动时钟复核在场作业。

[S174 统一版 64K 与分组差异](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER174.md)和[回执](../../experiments/exp-20261224-tokenweave-release-split.yaml)。先查 tw174-check.Ozx7gRpJ 的 retry32.log、64.log、result-*.json 及真实 MAIN。32K 首次被拒且未创建 owner，恢复等待 2637003 / 717557910。64K 等待 2635295 / 717490491。旧队列仍独立。

[S173 交付版实机核对](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER173.md)和[回执](../../experiments/exp-20261224-tokenweave-release-quality.yaml)。旧队列 2610982 / 716797627 继续，统一 64K 等待进程 2628332 / 717368331。查 tw173-pilot.QG4MlHzL 后按实际终态离线重读，勿重复提交。

[S172 初次批量分歧](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER172.md)和[回执](../../experiments/exp-20261224-tokenweave-wave-admission.yaml)。S170 已接手。控制器 2610982 / 716797627，先查 tw170-batch.8gufva77。第 014 组按 384 题推进，单并发两档 512 题结果独立保留。

[S171 单插件双档](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER171.md)和[回执](../../experiments/exp-20261224-tokenweave-unified-plugin.yaml)。统一 wheel 的真实设备初始化尚未验证。S170 仍运行冻结的 0.1 双档，不在途中换包。

[S170 MMLU 批量评测](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER170.md)和[回执](../../experiments/exp-20261224-tokenweave-mmlu-batch.yaml)。新控制器 tw170-batch.8gufva77 等待两档 016 自然闭合。按启动标识查终态，不要重新提交。

[S169 配对入口的窗口校验](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER169.md)和[回执](../../experiments/exp-20261224-tokenweave-paired-owner-clock.yaml)。执行、采集、复核三处按实际 MAIN 目录校验时间，模型和冻结输入仍读原目录。精度接续仍看 S168 的恢复子目录，原 S164 根目录中的失败记录仅供回查。

[S168 恢复判分与续跑](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER168.md)和[回执](../../experiments/exp-20261224-tokenweave-recover-mmlu-scoring.yaml)。S164 根目录中的 failure.json 保留。恢复目录 tw168-restore.Hqlq5t7Z，PID 2598326，启动标识 716235866。已从原响应修复 64K 判分，两档第 015 批均已封存，10:07:45 UTC 接入 32K 第 016 批。先核对恢复目录和最新 owner，勿重发。

[S167 混合批末行核对](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER167.md)和[回执](../../experiments/exp-20261224-tokenweave-mixed-answer-format.yaml)。沿用 S159 独立检查四批历史结果。12 月 24 日 09:18:38 UTC，续期第 015 批 32K 原生已判分，交给 64K 原生。按 S165 复核新窗口的首次 A/B 配对。

[S165 双档 MMLU 前 256 题](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER165.md)和[回执](../../experiments/exp-20261224-tokenweave-mmlu-dual-window.yaml)。旧窗口末批于 08:44:50 UTC 配对结束。续期控制器读回两档下一片均为 015，先核实原机 PID 和启动时钟，再检查新目录的逐片结果。复核脚本读取两窗口的连续已完成批次。

[S166 独立插件交付](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER166.md)和[回执](../../experiments/exp-20261224-tokenweave-plugin-distribution.yaml)。[插件源码和 wheel](../../../projects/qwen36-paper-portfolio/plugin/q38_weave/)已归档。S150 的仅原机存放说明适用于当时的构建。现在可直接取用 Git 重建版。实际运行队列和原始数据仍在 yyp。

[S163–164 两档 HumanEval 与续期](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER164.md)和[回执](../../experiments/exp-20261224-tokenweave-humaneval-and-renewal.yaml)。原队列正在 32K MMLU 013，014 按剩余预算执行。用户已明确从原截止续期 48 小时，新目录 continuation-48h-20261224T090302Z.xcQBvQAK，进程 2584199 / 715362786 在 07:10 UTC 已等待。核实原队列与交接后再报告运行进度。

[S162 双档 GSM8K 全量](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER162.md)和[回执](../../experiments/exp-20261224-tokenweave-q32-gsm8k-complete.yaml)。2026-12-24 05:35 UTC，S158 在 64-15A 与 32-11A 达到预算边界后正常退出。S161 已接续，tw161-tail.Bgk3t8QA 进程 2554417 / 714073832 等待 tw151-c011a。下一步先查实际进程、回执和判分。09:03:02 UTC 截止。

[S161 精度队列交接](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER161.md)和[回执](../../experiments/exp-20261224-tokenweave-q32-quality-handoff.yaml)。2026-12-24 03:36 UTC，32K 第 008 片 A 在跑。S158 进程 2526151 / 712715707 仍为唯一可上卡队列。tw161-tail.Bgk3t8QA 的 2554417 / 714073832 只等待前序正常结束。核对两个目录的 identity、queue.log 及终态，不重复启动。截止 09:03:02 UTC。

[S160 双档部署预检和精度](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER160.md)和[回执](../../experiments/exp-20261224-tokenweave-paired-preflight.yaml)。2026-12-24 03:26 UTC，tw158-next.b0pdTqwx 的 2526151 / 712715707 已交接 tw151-c008a.oKInwkQs。64K 下一片 15 的双组预算已不足。保留原始失败和窗口。双档配置及隔离文件已重核，未启动正式服务。

[S159 MMLU 首片与混合批](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER159.md)和[回执](../../experiments/exp-20261224-tokenweave-mmlu-first-pair.yaml)。2026-12-24 02:10 UTC。tw158-next.b0pdTqwx 的 2526151 / 712715707 已交接到 tw151-c007a.adA0kzf4。64K 下一片 14，注意预算限制。原首行评分与末行诊断分开，未增加授权。

[S158 64K HumanEval 全量配对](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER158.md)和[回执](../../experiments/exp-20261224-tokenweave-q64-humaneval-complete.yaml)。12 月 24 日 00:16 UTC，原队列已退出并保留失败。隔离判题器预加载 heapq 后通过 164 道参考复验。只看 tw158-next.b0pdTqwx 的 2526151 / 712715707 和新 owner。32K 第 6 片 A 已启动，64K 下一片 13。保留原截止，勿重发。

[S157 64K 部署 GSM8K 全量完成](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER157.md)和[回执](../../experiments/exp-20261223-tokenweave-q64-gsm8k-complete.yaml)。2026-12-23 21:47 UTC，64K 已排 HumanEval 第 11 片（队列 2414990 / 707452573），32K 已排 GSM8K 第 4 片（2451432 / 709500496）。均从零编号。按原身份查证，不重复启动。

[S156 两档精度与 32K 状态复核](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER156.md)和[回执](../../experiments/exp-20261223-tokenweave-q32-state-quality.yaml)。2026-12-23 19:05 UTC，tw154-state.TZ3lGMOJ 已到终态 observed-difference，勿重投。32K 第三片原生 tw151-c002a.UDMO0czS（2490239 / 711008658）已接手。已配对 GSM8K 32K 双方 244/256，64K 双方 1089/1152，均无原对变错。

[S155 原生重现 64K 全部 27 条分歧](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER155.md)和[回执](../../experiments/exp-20261223-tokenweave-q64-order-result.yaml)。2026-12-23 17:13 UTC，tw153-q64.iT6iv7O4 已退出 0 并复核，四卡交给 tw151-c001a.6Fpy2pNv（2476737 / 710333362）。GSM8K 两组 32K 均 122/128，64K 均 968/1024，无原对变错。

[S153–154 双档精度与状态控制](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER154.md)和[回执](../../experiments/exp-20261223-tokenweave-full-and-state-controls.yaml)。2026-12-23 16:31 UTC，32K 首片已配对，64K 第八片插件组运行中。Q64 排位控制器 2457659 / 709720259 和 Q32 状态控制器 2458742 / 709756641 在等待。先查原身份和终态，不重复投递。

[S151–152 双档精度与 Q32 原生独立重算](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER152.md)和[回执](../../experiments/exp-20261223-tokenweave-q32-full-and-native-control.yaml)。yyp 在 15:20:22 UTC 已确认 Q32 队列 tw151-q32.5V4GBBzv 2451432 / 709500496 与 Q64 队列 tw142-queue.utN3uESI 2414990 / 707452573 均在运行，前者首片 A 上卡，后者等待第八片。原生重放退出 0。

[S150 双档候选包与 Q32 精度](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER150.md)和[回执](../../experiments/exp-20261223-tokenweave-wheel-smoke.yaml)。yyp 隔离安装 tw150-plugins.Aw2IJh4X，tw150-q32.EerJ5POh 已完成。2026-12-23 14:47:25 UTC 原队列 tw142-queue.utN3uESI 进程 2414990 / 707452573 已调起 tw142-s006b，不重复提交。

[S148 跨批次首差与第五批](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER148.md)和[回执](../../experiments/exp-20261223-tokenweave-cross-batch-prefix.yaml)。原机 tw142-queue.utN3uESI 进程 2414990 / 707452573 已完成前五批，13:17:46 UTC 等待 tw142-s005a。核对 MAIN 和原进程，不重新投递。

[S146–147 精度与混合覆盖](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER147.md)及[回执](../../experiments/exp-20261223-tokenweave-serial-and-background-coverage.yaml)。原机 tw142-queue.utN3uESI 进程 2414990 / 707452573 已完成前四批，12:25:42 UTC 进入第 4 片等待。按 MAIN 和 owner 核实后续分片，不重复投递。

[S145 评分解析覆盖](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER145.md)和[回执](../../experiments/exp-20261223-tokenweave-parser-coverage.yaml)。保留 S142 队列 tw142-queue.utN3uESI，核验 2414990 / 707452573 和各片 owner。10:53:21 UTC 第 2 片 A 正在运行，42 份传输回执未配对。已完成的连续分片用 cohort144.py 加 --diagnose 分析。

[S144 GSM8K 累计 256 题](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER144.md)及[回执](../../experiments/exp-20261223-tokenweave-ordered-score-rollup.yaml)。第 1 片配对复核完成。原机 tw142-queue.utN3uESI 已于 10:44:39 UTC 由 MAIN 调起第 2 片 tw142-s002a.v5diVqP4。按 2424805 / 708006037、队列 2414990 / 707452573 和终态复核，勿重复投递。

[S143 GSM8K 首片配对](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER143.md)及[回执](../../experiments/exp-20261223-tokenweave-serial-pair-000.yaml)。首片两臂和评分均完成。原机 tw142-queue.utN3uESI 已在 09:54:35 UTC 由 MAIN 调起第 1 片原生 tw142-s001a.ihORwkI4。核对进程标识 2420387 / 707705706、队列 2414990 / 707452573 和原始终态。不要重复投递。

[S142 精度队列与原生前半片](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER142.md)及[回执](../../experiments/exp-20261223-tokenweave-ordered-quality-queue.yaml)。原机 tw142-queue.utN3uESI 的 2414990 / 707452573 已确认在跟随 S141 双组及评分。原生首片 09:13:08 UTC 已完成 68 题。检查 identity.json、queue.log、终态及各 owner，勿重复启动。最晚 12 月 24 日 09:03:02 UTC 停止，保留清理时间。

[S141 全量精度首片](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER141.md)及[回执](../../experiments/exp-20261223-tokenweave-serial-gsm8k-000.yaml)。09:03:27 UTC 原生 A 已返回第一题。原机 tw141-gsm.YlcM0f9R/relay141 和 tw141-score.rfc2A5aT/grades 配套运行，A 为 tw141-q1a.lRV4hHk0，B 由同一调度器等待。核对启动标识、两组原始响应与退出码后接续，勿重复启动。

[S137–140 混合精度小样本与投影筛选](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER137.md)及[回执](../../experiments/exp-20261223-tokenweave-long-background-and-down.yaml)。S137 两臂完成并复核，计分题第 610 个输出有一处首次分叉，两臂首步排位已不同。S138 逐位通过但仅 1/4 帧达幅度，S139–140 均在 GateUp 出现位差。四卡已释放。原机 `bash "$F/recheck137.sh" "$D"` 可重现计分和三次拒绝，勿重启阶段作业。

[S136 双档单轮阶段达标及精度小样本](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER136.md)及[回执](../../experiments/exp-20261223-tokenweave-mixed-quality.yaml)。用户确认两档单轮吞吐超过 10% 即完成这一阶段。32K +10.55%、64K +15.60%，距各自 +30% 仍需省 16.765 / 41.506 秒，正式均 0/3。64K 部署首次在精度小样本命中混合投影，6 题原对变错 0，逐 token 全等 4/6，MMLU 两组均 0/2，VTC 直写 0。按 S137 的 tw137-qual.bNjfRjKj/relay137 和 tw137-graded.GZF9QuS7/grades 两份身份、实际启动时钟与退出回执接续，旧评分器退出 1，勿重复上卡。

[S135 原生重现九条分歧](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER135.md)及[回执](../../experiments/exp-20261223-tokenweave-native-order-reconstruction.yaml)。32K 一次受控原生重放与 S130 自由 B 的主测 16,384 个输出、329 步汇总批形及 32 条包宽均一致。原始自由 A/B 仍为 23/32，缺 B 的逐请求工作进程状态。两次原生观察中 13、29、00 号首差处前缀与草稿相同，接受决定不同。四卡于 07:33:31 UTC 释放。原机运行 `bash "$F/recheck135.sh" "$D"` 只读复判。

[S130–134 整模停滞核账与三条请求定位](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER130.md)及[回执](../../experiments/exp-20261223-tokenweave-day-and-critical-path.yaml)。历史单轮 +10.55% / +15.60%，还需省 16.765 / 41.506 秒，自由计时全等 22/32、5/32。正式各 0/3，无损未过。窗口内 102 个四卡作业，带观察器诊断用时占 86.56%，无观察器整模计时仅 1 次。新 32K 验证为 23/32，九条首差都早于 v2 回执形状能影响的第 453 位。13 号首差第 126 位，两臂预填充完成步分别为 48 和 24。四卡 S131 于 07:10:55 UTC 释放。原机运行 `bash "$F/recheck130.sh" "$D"` 只读复判。

[S127–129 非齐长解码与投影复测](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER127.md)及[回执](../../experiments/exp-20261223-tokenweave-ragged-projection.yaml)。32K 非齐长纯解码实际使用 512 次 v2 返回。对 A69、R72 的 16,384 个输出、434,688 项写回和 20 号请求全部 512 个采样位置均一致。原 A60 与候选及两份原生各异 4,131 项状态，仍保留拒绝。四卡投影复测两组共 8/8 帧通过，96 对节省 0.335–0.457 ms（各帧配对中位数）。四卡于 06:34:22 UTC 释放。原机运行 `bash "$F/recheck127.sh" "$D"` 只读复判。

[S124–126 混合四层周期与非齐长解码](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER124.md)及[回执](../../experiments/exp-20261223-tokenweave-cycle-fia.yaml)。32K 诊断的主测 16,384 个输出 ID 和混合步 34,816 项活动状态均一致。全程状态异 4,131 项，首差第 805 步。第 822 步第 3、11 层 v2 旁路 64/64 全等，B123 与 B126 在第 16 层分开。无损未过。四卡于 05:50:27 UTC 释放，保留物理 3 至少五分钟交接。原机运行 `bash "$F/recheck124.sh" "$D"` 只读复判。

[S121–123 混合 GDN 与长程状态](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER121.md)及[回执](../../experiments/exp-20261223-tokenweave-head-layout.yaml)。32K 诊断的 16,384 个主测 ID 和 68 个接管步的 34,816 项活动状态摘要全等。全程与原生仍有 4,131 项不同，首差在第 805 步。新旧插件首次在第 822 步第 4 层卷积分开。无损未过。四卡于 05:28:56 UTC 释放，保留物理 3 至少五分钟交接。复用封存对照，原机运行 `bash "$F/recheck121.sh" "$D"` 只读复判。

[S117–120 四卡投影和注意力](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER117.md)及[回执](../../experiments/exp-20261223-tokenweave-bands-and-collectives.yaml)。非等宽三片加 GateUp 分列逐位通过，墙钟 48/48 胜出，四帧只有一帧达到双时钟幅度。独立通信组为 0/4。第 11 槽拆分后四秩共 272/272 次偏离，拒绝接入。四卡阶段均已结束，物理 3 交接 311 秒。原机运行 `bash "$F/recheck117.sh" "$D"` 只读复判。保留 S38，禁止用局部胜对代替整模达标。

[S114、S116 两次 64K 原生重复](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER116.md)及[回执](../../experiments/exp-20261223-tokenweave-ready-native-pair.yaml)。32 条实际写出顺序逐项相同，工作进程入场名次仅 25/32 相同。第 605 步同为 7,176 行但新成员不同，提示首位置 18/32 归约变化，整条输出仅 5/32 全等。两次均无候选，不能计入插件收益。两阶段均已正常结束，卡 3 交接 315 秒。原机运行 `bash "$F/recheck116.sh" "$D"` 只读复判。停止重复这些原生阶段。

[S109–115 原生注意力与排批](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER109.md)及[回执](../../experiments/exp-20261223-tokenweave-fia-path-and-ready.yaml)。32K 同批 16,384 个输出全等，20 号请求最后 18 位状态仍异。第 822 步第 3 层原生 FIA 在物理卡 4 的第 22、23 行产生差异，重算能复现差异传入四秩 GDN 输入。保留原始 FIA 返回后下游链复算全等。S114 新客户端只做 64K 自由排批诊断。启动记录 `tw114-admit.oOsmSNvz/relay114`，先按回执核对 `tw114-n1`、`tw114-n2`，勿重复启动。物理 3 交接 336 秒。`bash "$F/recheck109.sh" "$D"` 复判已封存项目。

[S102–108 混合批与自由入场](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER102.md)及[回执](../../experiments/exp-20261223-tokenweave-mixed-ssm-and-arrival.yaml)。32K 同批主测 16,384 个输出全等，状态仍有差异。混合批 213,312 个可观察的跨步选中行全等，192 个缺证。三份候选第 822 步第 4 层已经分开。64K 两次原生也只有 4/32 整条全等。卡 3 交接 312 秒。一个四卡阶段与八个单卡阶段均已结束。原机运行 `bash "$F/recheck102.sh" "$D"` 只读复判。

[S97–101 逐头接管与混合批归约](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER97.md)及[回执](../../experiments/exp-20261223-tokenweave-heads-and-zones.yaml)。32K 四秩共 512 次逐头接管，主测 16,384 个输出与同批原生一致。第 579 步 SSM 已有差异，20 号请求末 18 位隐藏态和 logits 与两份原生均不同。分区归约整段逐位通过，墙钟 0/48。三个 TP4 阶段均已释放，服务或重放退出 0，独立诊断均为 2。运行 `bash "$F/recheck97.sh" "$D"` 离线复核。

[S90–96 五方状态、ALT 和 FLUX](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER90.md)及[回执](../../experiments/exp-20261223-tokenweave-axis-flux-and-five-runs.yaml)。第 805、807、812 步只有 A60 的对应状态不同。第 822 步开始有持续差异，20 号请求末 18 位的隐藏态和 logits 在五份记录中各不相同。三次四卡运行退出 0，独立审计退出 2。四次单卡融合试验与两次错误定位退出 1。已释放。运行 `bash "$F/recheck90.sh" "$D"` 离线复核。

[S86–89 双通信组、混合预填充顺序和 FIA v2](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER88.md)及[回执](../../experiments/exp-20261223-tokenweave-lanes-and-fia-v2.yaml)。FIA v2 在四秩均偏离原始输出。额外通信组加提前 GateUp 通过 2,272 项逐位检查，但墙钟只赢 1/48 对，组初始化后每卡空闲显存少 74 MiB。四个单卡诊断退出 2，四卡作业 `tw88-p1.oymulAfZ` 退出 0，独立判读退出 2，已释放。运行 `bash "$F/recheck88.sh" "$D"` 只读复判。

[S82–85 注意力稳定性与 CODA](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER84.md)及[回执](../../experiments/exp-20261223-tokenweave-heads-and-coda.yaml)。同帧原生 55/34,816 次输出有差异，单头 0/34,816 但耗时约六倍。折叠六种都偏离。CODA 三种融合输出不符且慢。32K 四帧 29,324 行无可复用的 MLP 输入。十个 MAIN 单卡作业均已结束。原拒绝保留。用 `bash "$F/recheck84.sh" "$D"` 在 yyp 只读复核。原生镜像 OPP 9.2.1 与宿主 9.0.0 分列。

[S81 三片与四片](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER81.md)及[回执](../../experiments/exp-20261223-tokenweave-four-piece.yaml)。S38 同权重布局下，四片通过 2,272 项逐位检查，但四帧 48 对双时钟全慢。保留三片。`tw81-p1.35lReqli` 退出 0，原判读及复判退出 2，已释放。运行 `bash "$F/recheck80.sh" "$D"` 和 `bash "$F/recheck81.sh" "$D"` 只读复核。勿重跑。

[S78–80 解码尾段与混合预填充](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER80.md)及[回执](../../experiments/exp-20261223-tokenweave-tail-replay.yaml)。32K 观察器下输出 32/32 相同，第 805 步第 46 层 SSM 先异。单卡回放 3,840 项对齐，单行省约 296 微秒，混合 96 次均慢。TP4 和四个单卡作业退出 0，原判读两次退出 1。保留拒绝。只读复核用 `bash "$F/recheck80.sh" "$D"`，勿重复运行。

[S75–77 注意力与通信](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER77.md)及[回执](../../experiments/exp-20261222-tokenweave-fia-and-sum.yaml)。四卡同帧回放，原生 33/34,816 次与采集值不同，限核后 39/34,816 次。四种补齐共 1,088/1,088 次不同。HTTP 发送绑核未固定到达顺序。Q32 四帧拆分 SUM 与 AddNorm 的独立估算增量均为零。8 个单卡作业按数值判据退出 2，已释放。`tw77-audit.NsDPqBtq` 只读复核退出 0。用 `bash "$F/recheck77.sh" "$D"` 复查，勿重排。

[S71 常驻实测](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER71.md)、[S72 等容量对照](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER72.md)、[S73 整段预算](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER73.md)。64K 第 569 步请求集合先变，5/32 完全一致。保留观察器源码不一致的拒绝与离线复核。32K 等容量对照 849 步，输出 32/32 全等，有效页表相同，物理卡 4 第 11 层两行 FIA 仍异。`tw72-p32.IxvGtXJx` 已释放，诊断退出 2，`tw72-checkmaps.ij4u6aDE` 复核退出 0。不要重复 A、B、R。

[S70 混合预填充预算](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER70.md)与[复算回执](../../experiments/exp-20261222-tokenweave-joint-budget.yaml)。保留双流与原通信耗时时，32K 每四层只优化投影和激活至多可省 12.222 ms，仍需 16.436 ms。64K 需 10.136 ms，S71 已用当前常驻版本复核，S73 已联合评估投影、跨卡通信及 Attention/GDN 整段。无新增性能或精度计分。

- [第 506 位与混合预填充](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER29.md) · [分阶段回执](../../experiments/exp-20261222-tokenweave-split.yaml)。固定 tw28-open 排位，沿用 R、R2，不重复计时。[SmoothGEMM 方案](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER30.md)。 [第 824 步完整批次](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER31.md)。原批次复用 Q 和掩码的 pinc31 一次严格同序通过，64 处输入版本和执行依赖核对成功。自由调度仍未通过。 四卡真帧 2,048 次重放出现一次同序漂移。等长槽位交换也影响结果，保留 BA 行序和原生整批。两种 O 实现未获净收益。两档正式 0/3，[整段计时与原生归约](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER32.md)中，原生同序计时组也在第 506 位出现内部状态差异。64K 两次原生的 87 个可比位置中，归约分区预测变的 31 处全变，余下 56 处全等。 两臂 16 个混合步设备区间减时 16.06%，直接逐项仍在 506–512 位失配。[完整周期、投影与数值复核](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER33.md)显示每周期等待 3.286 ms。两组投影热循环 96 对更快，但小批 520 项不等。禁止将全量 gdqo 装入服务。批次不变 FIA 首轮不等，VTC 直拼更慢。[固定局部结果的四卡干预](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER34.md)复现 64K 首行原生间 27 条变化和 5 条不变，仅一种向量。交换后按分区累加已实现分片逐位一致，含归一化的四帧均未到 0.261 ms。继续保留 C。[64K 周期与自由调度结果](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER35.md)已复判。首次审计重复适配传输配置，保留退出 1。离线恢复退出 2，计量请求 6/32 全等。22 号首层 12 点相同但首步隐藏态已不同，第 80 位输出才分叉。优先定位预填充内部差异，并按整段评估 GateUp 布局。四卡已释放。自由调度和长程状态仍未通过。[64K 四卡和 32K 单卡复核](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER36.md)已归档。22 号首层重建仅归约后 32 行不同，同布局三片与整批全等。按需 NZ 八步全慢，停止推进。第 506 位复制 Q 和 Q 加掩码分别出现 1 和 2 次偏差，两种改法均停用。检查[整模差距](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/goal36.py)后，保留 C，联合优化混合预填充的投影、Attention、GDN 和通信，另验自由放行。[选择性权重和注意力复核](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER37.md)。64K 选择性常驻同序 32/32，9,900 项通过。8 步各缩短，平均省 27.30 ms，仅过整段初筛。32K 第 506 位整批保护后与 R、R2 的 20 号状态一致，原始 6 次偏差仍判失败。四卡已释放。先查 paper37.next 中的新部署并做独立 ND 重算，验证长程和自由调度，不能复用旧验证作为计时准入。[64K 独立重算与采样检查](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER38.md)已启动。按 paper38 的实际启动标识查 tw38-lv 和 relay38，不重发。自由调度和完整状态仍待核实。单独提前 Q 交接不足以覆盖两档缺口，下一步评估混合预填充整段。[整段计时筛选和 64K 现场复核](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER39.md)。64K 269 步独立重算通过，实测输出仅 5/32 全等。01 与旧验证相同，23 首 token 新分歧。查 paper39、relay38 和 MAIN，先核实放行和首个采样状态，保留失败。[64K 三臂复核与门控交叉](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER40.md)和[回执](../../experiments/exp-20261222-tokenweave-layer0.yaml)已归档。relay38 已结束，四卡释放。自由 A/B 4/32，同序原生 R/B 32/32、全 1,490 步和 17,408 处采样对齐，原生 A/R 也为 4/32。保留自由失败和 BA 原序，禁止将 R 替换 A。下一步核对 KV 和 GDN 实际状态写入、自由放行稳定性与混合整段开销。[混合投影与真实缓存](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER41.md)和[回执](../../experiments/exp-20261222-tokenweave-cache-and-joint.yaml)记录两项合并均 0/4 帧达标。[计算通信重叠与缓存复核](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER43.md)和[回执](../../experiments/exp-20261222-tokenweave-contention-and-replay.yaml)记录串行和预取各 0/48 胜出。64K 首 1,140 步状态一致，随后原生多命中 64,512 行，原判定拒绝，计时未启动。[自由调度和四卡融合](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER47.md)及[回执](../../experiments/exp-20261222-tokenweave-free-and-fusion.yaml)记录 32K 对称客户端下 32/32 输出相同，request-20 第 495 位起隐藏态及 logits 各 18 处差异。64K 受控重算 22 项通过，容量仍差一块。四卡融合 0/128 逐位通过。旧帧扩样原生偏差 45/34,816，额外返回 LSE 为 0/34,816。[64K 关闭观测单轮](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER53.md)和[回执](../../experiments/exp-20261222-tokenweave-pool-and-drift.yaml)已复判。S38 自然容量 37.8175 → 43.7179 token/s，+15.60%，TTFT、TPOT、E2E 降低 14.10%、15.91%、14.72%。相对旧 B +2.10%。自由 5/32，正式 0/3，还差 41.506 秒。32K 的 LSE 方案仍有 18 处差异，停用。不要重跑 tw53-m1 或 tw57-q1。[小样本和 32K 长程](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER57.md)与[回执](../../experiments/exp-20261222-tokenweave-smoke-and-q32.yaml)。64K 首个输出在 request-01 分叉，原生之间也有归约后差异。三项小样本原生与候选分别为 GSM8K 2/2、HumanEval 2/2、MMLU 0/2，32 条中 16 条 ID 全等。只覆盖常驻与回退。32K [S58](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER57.md) 完成，68 步投影、70 步 VTC 校验通过，自由仅 19/32。原始服务 0，HTTP 2，覆盖 0，控制器 1。独立复判已完成，四卡释放。[S59–S62](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER59.md)及[回执](../../experiments/exp-20261222-tokenweave-state-and-issue.yaml)记录 20 号第 280 位替代分支也见于原生。S59 对称入场三组 32/32 输出相同，末 18 位隐藏态和 logits 三方各异。S60 原生对原生也在第 495 位起分叉，原始 136 项深度失败已逐项核到块迁移。S61 四卡投影链 47/48 对变快，0/4 帧达到 0.261 ms，停用。[S62–S66](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER63.md)与[回执](../../experiments/exp-20261222-tokenweave-bridge-and-cache.yaml)。S62 复用原生 A，对称主测输出 32/32 相同，但第 495 位状态分歧仍在。S63 发现第 822 步起连续写入差异，跨流提前 BA 四帧均未过筛。[S64 完整复判及 S67–68](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER67.md)与[回执](../../experiments/exp-20261222-tokenweave-row-and-stream.yaml)。两次原生也在第 495 位起漂移。第 822 步四秩第 4 层仅新原生不同，第 12 层各组互异。保留未过判定，优先查第 3、11 层边界，不重复原 A/B。副流限核双钟 48/48 更快，四帧均低于门槛，停止单独推广。两档混合批仍需分别缩短 22.31%、13.70% 才能独力补足缺口。仅提前 O 预算不足，优先核实 MLP、通信及 Attention/GDN 完整周期。保留原门槛，暂无新计时。先核对[长期目标](INFERENCE_GOAL.md)。

- [GateUp 与通信竞争](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER28.md) · [本轮阶段与队列](../../experiments/exp-20261221-tokenweave-gateup.yaml)。原生两种顺序各自全部复现，互比 19/32。第 823 步原生注意力复调 4 处变化。GateUp NZ 初筛及独立留出 96/96 胜出，裁切检查 3,888 项通过。三次原生仅 16/32 全等。仅换权重 32K 同序 32/32。26 号两次原生第 823 步的首个可见投影变化在第 55 层卡 3。32K 完整组合按原生顺序 32/32。64K 带保护同序也为 32/32，首层抽检 408/408。32K NZ 组合自由 25/32。原生按其顺序独立生成，复现全部七条差异，输出与 11 类事件均全等。20 号在 13 请求、槽 11、第 824 步第 506 位隐藏态和 logits 首异，严格失败。第二次独立原生与第一次全等，两次对同一个 F 均首差 506。固定 F 入场顺序单开布局和单开旧组合，先查完整 KV、注意力与归约边界，同时用整段混合步衡量降时。19 阶段均已收口，无待回收设备。两档正式仍 0/3。

- [自由调度双向核查](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER27.md) · [12 个设备阶段和复判](../../experiments/exp-20261221-tokenweave-free.yaml)均已收口，2–5 卡已释放。32K、64K 各自同序 32/32。自由仅 19/32、2/32，43 条不同结果均可由原生换序复现。20 号查尾块物理高度，13 号保留 BA 行序。26 号原生第 487 位仍不同，查第 823 步第 23、35 层。6 种混合段改动均淘汰。沿用 C，正式仍 0/3，未测任务精度，禁止将诊断计入收益。

- [连续写出与采样分差](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER26.md) · 2–5 卡已按阶段释放，21 个设备回执已收口。保留 BA 行序，两次四卡投影段墙钟降幅 2.29%–3.06%。Q32、Q64 同序各 32/32，自由计时 +10.55%、+13.22%，逐 token 仅 22/32、5/32。20 号第 280 位和 13 号第 27 位优先检查。26 号第 479 位隐态首差与自由样本分开。原生 823 步同批注意力在 3 个层秩位置出现首次与复调差异。未达到 30% 及无损，正式 0/3。先读[原机回执与接续点](../../experiments/exp-20261221-tokenweave-logical.yaml)，勿重复启动。

- [连续状态与同序复验](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER25.md) · 核对[跨周接续](INFERENCE_GOAL.md)。28 号的 BA 单值经同一头传至四段，首个 FLA 输出差异在提示位置 51,952。四行对齐下该请求首层全等，30 号存在副作用。32K 普通注意力省重排受控对照 31/32，两份原生和父版本均 32/32。停用该分支。XY-Serve 选择性写出初筛未过，BMM 步幅写回数值未过。两档只保留原单轮 +9.76% 和 +11.06%，正式各 0/3，未测任务精度。接手先看[证据与执行句柄](../../experiments/exp-20261221-tokenweave-placement.yaml)，按原操作与 owner 查终态，不重复申请设备。

- 单卡补测。物理 5 再现 28 号的两个 BA 摘要，12 组行移位的 138 个变化元素都出现在类别改变处。两次确认后的历史锁定仍改变了 24 号当前一致的放置，停止上线。连续交织 Q 和 norm2 在四帧的局部墙钟净省 0.181–0.322 ms。四卡申请曾因前一作业遗留进程返回 75。先查 `tw25-join`（操作 `exec-00000000000003ea`），不重复占卡。不清理其他会话的进程。

# 维护者接续 · 2026-12-20

- [首层 BA 位差与混合预填充](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER24.md) · 12 月 20 日。Q64 两个原生顺序重新生成各 32/32，与各自旧结果逐项对齐。15、28、30 号在提示阶段的首层 BA 已不同，首个不同生成 ID 分别在输出 187、355、401，均为 MTP 接受草稿后的追加位置。原生投影重建把三条 BA 首差精确到提示行 2418、51949、248（从 0 开始），单换门控可解释 8 个分段。15 号尾段另受 QKV 和历史状态影响。64 行 BMM 跨排位稳定 176/176，但仅 26 段匹配两侧原生，未放行。 32K 普通注意力省重排自由核验 19/32。共享时段未完成同序对照，不计时。 两档保留单轮 +9.76% 和 +11.06%，自由调度未过。 共享准入逐阶段释放，保留外部作业。正式配对两档各 0/3，未测任务精度。[证据](../../experiments/exp-20261220-tokenweave-state.yaml)。

- [64K 保护与原生三组对照、32K 混合拆分](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER23.md) · 12 月 20 日。64K 保护版按候选入队顺序与原生独立重算 32/32，408 个首层位置一致，旧版未覆盖的两种形状都回退。自由计时仅 3/32，吞吐 42.00（+11.06%）。原生两种顺序间也有 288 处 O 之前位差和 29 处归约位差。同分块的 16 个反例集中在 request-30、28、15。先查 request-28 位置 57,343 以前的状态，以及 request-03 输出 371 之前的解码。18+896 在单卡合成负例中回退并恢复。32K TASO 拆分 144.83（+9.49%），较上轮低 0.25%，保留上轮 145.20。XY-Serve 形状筛选仅 1/4 可做独立复验。两档正式配对 0/3，未测任务精度。[证据](../../experiments/exp-20261220-tokenweave-guard.yaml)。

- [三片直传、GDN 直写与归约排位](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/INVARIANCE22.md) · 12 月 20 日。32K 和 64K 组合单轮 145.20、41.98 token/s（+9.76%、+11.01%）。按原生真实入队次序独立生成各 32/32 全等，自由计时仅 22/32、5/32。64K 计时有一种新形状，限制直写的模块仅离线生成。归约排位实测确认，原公式在 7,312 行未过，K=64 新公式在四种留出宽度 8/8 全等。先查真实分歧请求在首层归约前后是否已变。正式配对均 0/3，未测任务精度。

- [TokenWeave + ALT 三片与自由首差](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/MIXED21.md) · 使用原生 GDN，32K 和 64K 单轮分别为 139.36 和 40.75 token/s，相对无插件原生 +5.35% 和 +7.74%，相对两片 +0.17% 和 +1.77%。核验 51,408 和 205,632 项投影边界逐位相同，自由计时仅 23/32 和 4/32。正式配对均 0/3。32K 观测 8,746 个 MTP 目标行达到原生处理后最大值，5 处原始排名失败保留。首差前分差从前 3 个输出已变。64K 先查 request-04 预填充末尾至首个采样，request-01 作原生漂移对照。保持原始输入与门槛，原机回执可离线复核。

- [TokenWeave + ALT 组合实测](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/ALT.md) · 12 月 19 日更新。复用原生对照，32K 单轮 139.12 token/s（+5.17%），64K 40.04（+5.87%）。每步 62 次内部残差交接，原生独立重算逐位通过 51,408 和 205,632 项。自由调度计时完整回答相同 19/32 和 3/32，原生重跑也仅 20/32 和 4/32。共同入队对照 32/32 和 32/32，仅解释调度影响。两档正式配对均 0/3，未测任务精度。下次以组合为起点，按 22.49 和 75.96 秒剩余墙钟筛选新路径，保留原始数值门槛和独立自由结果。

- [TokenWeave 轻量版](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/MEMORY.md) · 两档计时单轮 +3.46% 和 +3.70%，同输入投影核对 51,408 和 207,144 项通过，原生自由调度跨进程仍仅 20/32 和 2/32。原生重复也只有 20/32 和 4/32。保留 BS32 同时客户端放行，在两臂服务端共同排序后，两档都是 32/32 全同，16,880 次提议与接受决定一致。不得由此替代自由调度和正式配对。真帧只移动两行时，原生第一处 all-reduce 有 24–32 行位差，同布局轻量双流 192 项通过。ALT 残差边回放 48/48 更快，1,920 项通过。ALT 后续实测见上。两档正式 0/3，下游任务未测。

### 同日早期记录

- [轻量双流与自由调度实测](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/MEMORY.md) · select 两层队列连续六次检查 2,880 项通过。Q32 整模原生边界 51,408 项逐位通过，单轮 +3.46%，对两次纯原生 20/32、21/32 相同。Q64 两次纯原生也仅 4/32 全同。32K 观察对照首差 12 条均在纯解码且槽位不同，草稿变化晚于首差。复核 tw19-la/lb 的单次排位，随后查 tw19-dv64 的同输入与行数覆盖。两档正式 0/3。Reformer 2,048 行通过数值但未降整段峰值，PRESERVE 预取未提速。

- [双流显存与自由调度](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/MEMORY.md) · 64K 只改启动预留，KV 增至 710,612 token，实跑峰值恢复至 11 条，零抢占，单轮吞吐 39.05 token/s，相对原生 +3.26%。自由调度 2/32，7,188 和 7,314 行缺同形状检查。32K 纯原生复跑也只有 20/32 全同。Reformer 分块与双流合用在 GateUp 失败。接续 tw19 系列时先看各 owner 的 exit_code、审计和当前组锁。两档正式均为 0/3。以下 12 月 18 日数据及更早的月度窗口只作历史记录。

## 2026-12-18

- [本周目标](INFERENCE_GOAL.md) · 用户修正为本周，按北京时间 12 月 20 日结束。两档各自 ≥30% 且无损，15% 只用于启动下游精度。优先看[两流实测](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PIPELINE.md)，以及[可叠加路线](../../../projects/qwen36-paper-portfolio/TOKENWEAVE_COMPLEMENTS.md)。4 个混合步完整投影段的预选切点共 32 对，局部中位数之和耗时下降 6.98%。旧整模检验在首个混合步停滞，旧判定器可漏检。tw38 的 q38tw-live03 在 71 个接管步完成 53,676 项边界核验。tw39 复核含三个按生成统计的重算步。自由调度 22/32 全同，不能宣称无损。tw42 的 q38tw-clean06 单轮吞吐 +3.71%，计时自由调度 18/32 全同，未达标。tw43 有序复核 32/32 相同，非性能。Q64 首次超时保留。tw44 的 q38tw-long04 通过 206,388 项同输入边界检查，q38tw-longb04 单轮吞吐 +1.92%，实际峰值在跑 11 → 10 条，计时自由调度仅 3/32 全同。两档正式配对均为 0/3。下一项单独验证双流工作区与 KV 驻留数的关系，再叠加预填充计算优化。64K 参看[入口](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/Q64_ENTRY.md)。禁止用回放数字代替整模增益。

- [TokenWeave 的真实 TP4 分片实验](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/README.md) · 论文两段流水的前提。整块原生对齐，2 种行数 × 6 种连续切法全部失败。独立保留 12 个可观察归约区间，6 个整行组合 × 2 处 × 4 秩全部逐位恢复。分区保证逐位一致后，设备端串行仍多耗时 0.380–0.391 ms/次。下一步验证原文交错执行后的完整投影区间。仅可作为组合项。不得将归约通过计为整模无损。
- [混合批实测](../../../projects/qwen36-paper-portfolio/tools/mixed_q38_20261218/README.md) · HYPIC 有序 34/34，自由计量 20/32，首差均在纯解码。Q32 前缀外没有 32-token 连续重复片段。GDN 固定布局有序 34/34，自由 21/32，单轮 +1.11%。[HA-NPU 布局规划](../../../projects/qwen36-paper-portfolio/tools/ha_npu_20261218/README.md)在留出样本比固定慢 2.33%，停止该项。无新增正式配对或精度。

- [Q32 原生图与 P-PAS](../../../projects/qwen36-paper-portfolio/tools/q38_monthly_20261218/README.md) 单轮 132.28 → 129.21 token/s，计量仅 25/32 完全一致。停止该限流参数。原生混合批 87.72 秒。[Q64 原生](../../../projects/sparse-prefix-ascend/APC_HEADROOM_030.md) 单轮 37.82 token/s，客户端 32 路、在跑峰值 11，混合批 363.74 秒。先压缩混合批计算量和访存成本。两档各自均无三轮与下游精度结论，本阶段四卡已释放。

- [HYPIC 自然调度长答](../../../projects/hypic-paper-ascend-20261209/reports/HYPIC_FREE_030.md) · 08 在相同成员的八路自然到达测试中通过。分离预填充解决第 30 题末态差异，再按提示摘要调整已经放行的执行器行位置。两轮跨服务 15912/15912。仅 dev4 wheel 不含公共调度及行重排扩展，无部署吞吐结论。
- [前缀上界与真实 64K 输入](../../../projects/sparse-prefix-ascend/APC_HEADROOM_030.md) · Q32 当前 16K 槽位最多额外复用 8192 行。Q64 已按原文顺序冻结 2+32 条，完整输入公共前缀为 19。另见 [P-PAS 的 Q32 预填充预算](../../../projects/qwen36-paper-portfolio/tools/q38_monthly_20261218/README.md)。

- [一个月默认目标](INFERENCE_GOAL.md) · [持续任务台账](TASKS.md)。有效期至 2027-01-18 13:52 UTC。Qwen3.8-27B，32K 与 64K 输入分别验证，均为固定 512 输出、BS32，同时放行。每档独立要求吞吐提升至少 30% 且精度无损。先运行 `python3 -B scripts/check-task-ledger.py`。15% 仅为任务精度启动条件。保留各论文独立进展，插问不取消前序工作。
- [HYPIC 受控长程](../../../projects/hypic-paper-ascend-20261209/reports/HYPIC_LONG_DIAG_030.md) 的 dev2 在原生 16K 边界下单发 7968/7968、同调度并发 8037/8037。自由调度 0/8。最终 dev3 独立单题 1024/1024、同调度八路 8037/8037，四卡已释放。分块与同批构成均可改变输出，不计为两档部署性能结果。
- [Sparse Prefix Caching 新边界离线筛选](../../../projects/sparse-prefix-ascend/ALIGNED_030.md) 的 2560 阈值按文档顺序复用输入 25.56%，乱序仅 0.77%。须扣原生切块成本和真实建档开销。

- [自动版精度和权重核验](../../../projects/hypic-paper-ascend-20261209/reports/HYPIC_AUTOMATIC_QUALITY_030.md) 18 个分片与 Qwen3.8-27B 官方版本匹配。原题三轮 A 165/381、B 172/381，只有 2 条预热重复命中。8 条强制命中长答 0/8 完全相同，题 30 首差第 3 个 token。低复用场景优先减少无收益建档。不得把单一位置上的收益当作整篇 HYPIC 或长程无损通过。

- [Sparse Prefix Caching 首测](../../../projects/sparse-prefix-ascend/SPC_030.md) 在 Qwen3.8 / 0.30、TP4 上确认不同深度的四秩恢复。两个方案各 11 道独立短答及重复、建档和驱逐共 34/34 与原生一致。DP 在留出题少复用 768 个 token，暂停整模测速。QuALITY 离线回放、真实命中与吞吐须分开。

- [HYPIC 0.2.0.dev1](../../../projects/hypic-paper-ascend-20261209/reports/HYPIC_AUTOMATIC_PREFIX_030.md) 在独立 wheel 加 `--enable-hypic` 下完成热共享前缀三轮。Qwen3.8 / 0.30、TP4、32K/1024、16/16/8、关闭 MTP 与 APC。吞吐 +38.06%，TTFT −44.49%，TPOT −19.66%，请求 E2E −28.07%。首 token 120/120，完整 45/120。35 条多前缀及短答计分请求序列和结束原因均相同。只作该负载结果，未确认长程无损。

- [HYPIC 精度与命中](../../../projects/hypic-paper-ascend-20261209/reports/HYPIC_SHARED_PREFIX_QUALITY_030.md) 三轮 127 题重建集原生 165/381，dev1 173/381。含两道试跑的 383 条调度行为 native，不支持归因到复用。另测四秩实命中，dev2 在 22 道单选短答中 22/22 序列相同，8 道长回答 0/8 相同，最早第 3 个生成 token 分歧。下一步优先用真实调度核对第 3 个 token 前的状态和 logits，并加入必须读取缓存内容才能作答的问题。

- [HYPIC 同位置前缀](../../../projects/hypic-paper-ascend-20261209/reports/HYPIC_SHARED_PREFIX_030.md) 在 Qwen3.8 / 0.30、32K 输入、前 16K 共享、16/16/8 波次、无 APC 与 MTP 下，独立 dev1 自然 EOS +34.56%，固定输出 +34.32%。dev2 复用固定输出 A，原生写页后三轮 +36.27%，TTFT −42.36%，TPOT −19.15%，E2E −27.01%。三组各有 120 条四秩命中。吞吐增幅与参考 +35.9% 都相差不到 2 个百分点。dev1、dev2 的负载与精度证据分别记录，未证明逐 token 无损。

- [v2p2 同历史协议复验](../../../projects/hypic-paper-ascend-20261209/reports/HYPIC_V2P2_C16_030.md) 在 Qwen3.8 / 0.30、32K/1024、滚动 C16、无 MTP 下完成一对。APC 两臂均开，40/40 四秩命中，吞吐 +35.79%，TTFT −50.00%，TPOT −21.47%，E2E −28.06%。完整序列一致 0/40，拒绝无损。主要节省在含预填充的 46 步。后续同位置前缀实验独立计量。

# 维护者接续 · 2026-12-17

- [HYPIC v2p2 0.30 复验](../../../projects/hypic-paper-ascend-20261209/reports/HYPIC_V2P2_RELOAD_030.md) 已收口。直接加载 dev5 的 v2p2，同条件干净 A 一次，B 一次。16K 正文偏移 3264 和 5760 均有四秩命中，各跳 16376 行，首差在输出 22 和 21。串行诊断吞吐 −0.25%，TTFT −45.25%，TPOT +4.50%，E2E +0.26%。拒绝无损结论，HYPIC 正式 BS32 0/3，未测任务精度。保留 A 和 `hypic-paper62-v1/launch.log`，只按现有证据核查，不原样重跑。

- [独立 GDN 图回放](../../../projects/gdn-layer-replay-ascend-20261217/README.md) 单独归档。两种实际调度下各 34/34，合计 69,504 次层级验证通过。独立服务同时放行的三轮配对已完成，吞吐中位 +10.43%，未达 15%，未测任务精度。自由调度跨组完整输出仍有差异。不得计入 HYPIC。

- [BS32 五条首差与下一步](../../../projects/hypic-paper-ascend-20261209/reports/HYPIC_BS32_ORDER_AND_BUDGET.md) 已通过受控重放。原生单独改变入批条件即复现历史插件 B 的全部 34 条输出。相同顺序下插件与原生 34/34 一致，实际 329 步调度相同。保持正式同时放行协议和数值门槛，保留上次失败。首层归一化只命中 1/32 条计量请求，不再按该方案预期整模提速。

- [HYPIC 独立 monkeypatch dev5](../../../projects/hypic-paper-ascend-20261209/reports/HYPIC_MONKEYPATCH_DEV5.md) 以现有 vLLM-Ascend 0.30 为宿主。安装、显式挂接、撤销及两个 32K/512 单流样本通过。旧 v2p2 的整层跳过仍被无损门槛拒绝。BS32 为 22/34 条全输出一致，首差在 request-13 的第 30 个输出。唯一计量命中是 request-31 的首层归一化 256 行。保留拒绝，禁止把单轮差值当作净收益。第二次原生与第一次仅 24/34 完全一致，也有同一首差。两次原生一致而插件不同的 5 条需做实际调度对照，见[增量插件检查](../../skills/paper-to-ascend/references/independent-plugin-and-reuse.md)。

- [HYPIC 可安装插件与复核](../../../projects/hypic-paper-ascend-20261209/reports/HYPIC_ASCEND_PLUGIN.md) 已在 yyp 物理 2–5 的 0.23 和 0.30 服务真实命中。0.30 MTP1、32K/512、并发 1，512 行片段首次分歧在第 22 个 token。调大预填充预算后完整 16K 正文跳过 16376 行，第 22 个 token 开始分歧。保留无损否决，不把 0.23 的 38.04% 外推到本版。

本页以下日期条目按当时回执留存。当前优先读 [HYPIC 复核与复现](../../../projects/hypic-paper-ascend-20261209/reports/HYPIC_V2P2_VALIDATION.md) 和 [Qwen3.8 目标协议](../../workstreams/qwen36-damp-ascend-20261006/YYP_REPLAY_20261213.md)。

- v2p2 历史验收限定在 Qwen3.6 BF16、0.23、TP4、无 MTP、APC 打开、16K 热文档。三对吞吐均值分别为 +35.13% 和 +38.04%。240 对输出的首 token 均一致，完整 1024 token 无一对完全一致。保留 C16 失败，C1 零命中，命中题另列。
- [0.30 迁移实验](../../experiments/exp-20261217-hypic-v030-mtp1.yaml) 仍未通过。Qwen3.8 固定输入去掉 16384 token 后跨请求无相同的连续 64 token，先判断可复用量。保持原生 MTP1 与 34 路长程、三轮配对及精度启动门槛。
- 2026-12-17 原生 MTP1 单轮诊断 34/34 完成，107.44 tok/s，TTFT 49.327 秒，TPOT 187.562 毫秒，E2E 145.172 秒。无候选增幅。实测 APC 16128，扣除后跨请求没有连续相同的 512 token。
- [连续接管核验](../../skills/ascend-inference-tuning-loop/references/recurrent-takeover-and-replay.md) 和 [既往 BOLE、DeltaLog 证据](../../workstreams/qwen36-damp-ascend-20261006/YYP_REPLAY_20261213.md) 与 HYPIC 分开。任何历史设备与窗口都需重新核对。

# 东莞迁移接续 · 2026-12-02 至 2026-12-04

### 2026-12-08 05:10 UTC 真采样与整模数值

yyp 的 ieFBFjDU 已在同一张 114 行票上完成 48 个 GDN 层、16 个注意力层和原生 sampler。四秩各自实际返回的 103 个 token 均与原生同角色、同位置的 ID 一致，尚未提交。192 个层秩组合的 BF16 输出及所有深度 FP32 状态均与原生逐字相同；原生与候选各自只有 83 项通过冻结 FP64 数值。109 项拒绝均涉及 BF16 输出。独立回执 SHA-256 为 7626f0fd9a98d401d97007b0a04deee69ffbe7122aa1470309ea3a660ab00aaa。

真实 zpbNclrg 在早段 BS32 为 10 个角色生成 60 个额外草稿，构成 124 行私有包，同一原生公开路径 34/34 完成。六步 MTP 模型体的流区间合计 9.84–10.86 ms，六次 dense head 合计 6.41–6.42 ms。逐位恢复读回和打包分别占约 61–63 ms 与 30–31 ms 的流区间，均含主机等待。bmXKl3Qg 单层同输入拆分实测确认 key、tape、BF16 输出一致，严格路径完成墙钟 1737.64 ms，纯计算路径 2.09 ms。这是单层诊断。早段私有包尚未验证宽目标前向，两个实验都没有正式吞吐收益。

### 2026-12-05 真机续跑回执

回执仍位于 yyp 的 `yyp-dynamic-48h-20261204T132413Z.qOJ3MWZz`。本节模型为
Qwen3.8-27B BF16，vLLM/Ascend 0.30.0，物理 2–5 TP4，32K 输入、512 输出、并发 32。

- **自然入队的排空后接续。** 新运行完成 34 条完整 SSE，独立 FP64 和状态校验
  通过。四 rank 通过 D1 序号 692、696、700、703、707 后各一次强制原生 K2
  接续。上次失败发生在第六次 D1 序号 710 之后，最新轨迹在 710 运行纯解码
  K2，未触发第六次接续。原始失败保留，本轮仍未判定拒绝字段。
  诊断吞吐 105.2864 tok/s，均值 TTFT 52.595 s、TPOT 178.462 ms、E2E
  143.789 s。回执 `twig-natural-postdrain-veto-probe.uw1bDEev/model-run/KV938_FULL_METRICS_INDEPENDENT.json`
  SHA-256 `04274c04364ffc433fb9f5b18cd308de7787e1de5f290cd2c75153c02f8c7119`。
- **两段宽二与宽四真帧对照。** rank 2 的 L20 对齐 30 个请求的输出历史。
  其中 13 行同时满足逐位初态、两段 B/A 输入及中间态等条件。
  证据 `v030-twig-L20-two-M64-30-role-exact-event-join-CPU.RHLn2XUP/PAIR.json`
  SHA-256 `a492200f066c8acb370ca1bacd92c5c807fc84a5d76ea28b282f8ccdf1e06a53`。
  按行记录资格与实际范围，整批拆分待新的独立证据。
- **request-28 原生边界。** 旧原生观察器因未设置的 `route` 字段在序号
  158、159 写回执时失败。原生同臂 34/34 完整输出仍通过。修复后先写入再清除
  待观测偏移，设备屏蔽回归覆盖两个实际分支。新真机 TP4 原生 MTP1 再次达到
  34/34，并取得 rank 2、L20 输出偏移 38、39 的边界收据，对应逻辑位置 32805、
  32806。回执 `dispatch-v030-ordered-native-K1-r28-L20-emitter-repair.sNwGd5MR/INDEPENDENT.json`
  SHA-256 `b6e6f2ab60c73fba9899ea4490c62cb3d263be80b0dd0a9947956ddee694ff32`。
  冻结 BOLE 同臂复核和对应位置真帧均通过。在偏移 39 的 rank 2、L20，
  QKV、B/A、g 与 beta 逐位一致，FP32 递推种子和首个终态已分歧。BOLE
  紧邻的原生宽三帧从偏移 36 接受三枚 token，后继读取的槽 398 符合现有选槽规则。
  真机补证确认了前一帧终态、采样后该槽内容、准备读回及保护帧消费逐位一致。
  两路最后共同的 FP32 状态位于偏移 37 之后。偏移 38 在同一起始 FP32 状态、
  QKV、A 和 g 下，原生宽三的 B 与 beta 已分歧。冻结原生 K1 的这个位置是
  逻辑位置 32805。回执 `dispatch-v030-full-BOLE-r28-Q3-predecessor.rItaB0fM/INDEPENDENT.json`
  SHA-256 `abb57eeb7d45df0072fece3f339db031fb4ccbe87eabd41f56ada70aabf18372`，
  对照 `queue-BOLE-full-R28-after-parity.cExEsPT0/PAIR_INDEPENDENT.json`
  SHA-256 `a6c6634f280a7640796dd756da0a5b1956708dd9ebc716804fc3b6178decc2d2`。
- **整模关键路径诊断。** 省略后续 46 层只用于相等检查的 CCE 计算后，
  同 BOLE 34/34 逐 token 一致。受保护前向中位数 378.05→342.10 ms，
  采样区间中位数 1017.74→1109.47 ms，吞吐 108.3804→108.2277 tok/s。
  以冻结角色恢复正证 `v030-twig-original-native-parity-only-46-live-role-join-CPU.K9pmdg01/RECOVERED.json`
  SHA-256 `fc478e76edf8a14f7cdc6a0749dd10817b5bd78be577eb4a0cc7ce4b85b04335`。
  单步编译分区复用在四 rank 分别命中 65 个预热分区，外层仍为 NONE，
  原 48 个 GDN 层回调保持。34/34 同臂逐 token 一致，该步前向
  445.987→470.780 ms。`twig-B32Q4-one-compiled-under-NONE.Nsd5oQrG/model-run/COMPILED_NONE_SAME_ARM_INDEPENDENT.json`
  SHA-256 `6fc18b05c1d215587dd189f6a934d6aae376a4a913be3c58a58d06953e152c7e`。
- **普通尾段草稿修复。** 实际恢复 55 步原生草稿，原 FP64 和状态校验
  通过。诊断吞吐 108.3804→109.9169 tok/s（+1.418%），TTFT +0.298%、
  TPOT −1.020%、E2E −0.521%。同 BOLE 28/34 条完全相同，与原生 MTP1
  24/32 条测量序列完全相同，首个差异仍是 `request-28` 的偏移 39。
  整模仍低于两次同序原生诊断均值 12.896%，跨模式原始逐 token 否决保留。
  回执 `twig-ordered-tail-fit-effective-mtp1.3fkz8QUW/model-run/ORDERED_TAIL_FIT_INDEPENDENT.json`
  SHA-256 `b555bba86f0fad03b70b714b74261731c73f2607b31a18f41fdbdefcd69d6393`。

- **保护帧 CPU 报告并行。** 维持逐节点的原始设备取数与提交顺序，四 rank
  共记录 40 个帧收据和覆盖两层的 400 次 CPU 校验分派，回退 0 次。同 BOLE 34/34
  完整输出逐 token 一致，原 FP64/状态判定通过。相同实际接受集合下，受保护采样
  区间中位数 1017.74→881.32 ms，整模诊断吞吐 108.3804→108.5942 tok/s。
  与原生 MTP1 的严格序列仍为 20/32 条测量序列一致。
  回执 `twig-ordered-FP64-parallel-report.zt8EN7sf/model-run/PARALLEL_CPU_REPORT_ROWS_INDEPENDENT.json`
  SHA-256 `790348d6ead9f794de938e591dba94c7cc3dceaead00c401c4a9c1f1d2e8d399`。
- **尾段窄递推覆盖否决。** 首次整模运行通过原 FP64/状态，四 rank 接管
  回执数为 0。原安装栈为卷积的接受数建立了新 Tensor 视图，首版误以对象身份
  判定该视图。保留原否决，后继需在实际建造器验证视图的物理范围及索引等价。
  回执 `twig-ordered-tail-recurrent-view.6cTxF76V/model-run/ORDERED_TAIL_RECURRENT_INDEPENDENT.json`
  SHA-256 `20ef7d72a97c995595b7c856a484fea35b56f71ab80f8c4f53fa92e8bbe4bae7`。

- **尾段索引打包与草稿修复配对。** 同存储视图校验修正后，四 rank 中
  171 步实际把尾段递推索引从三列打包为两列，计算继续使用原生 GDN。
  原 FP64/状态判定通过，同 BOLE 34/34 完整输出逐 token 一致。
  吞吐 110.3245 tok/s。与草稿修复组合后，146 步使用紧凑索引并恢复 55 步草稿，
  34/34 与仅修复草稿的 BOLE 相同，吞吐 109.8227 tok/s。与原生 K1 的
  严格对照仍为 24/32 条测量序列一致。单独窄递推吞吐较高。
  单独回执 `twig-ordered-tail-recurrent-view-alias.jAvS6XiW/model-run/ORDERED_TAIL_RECURRENT_INDEPENDENT.json`
  SHA-256 `edcd5b06632765efe5fe0f00f5e0af5b779a500d9554496663a263d04c40c223`。
  组合回执 `twig-ordered-tail-fit-and-recurrent-view.RAHw9NGy/model-run/ORDERED_TAIL_COMBINED_INDEPENDENT.json`
  SHA-256 `105ffabd7ed1af0727cb9f3f98a6b5999811a7e30072c53ae71cad65e01f30c1`。
- **L0 FP64 预计算。** 40 个 rank 帧均命中。与四线程报告版本相比，保护步
  前向至结算中位数 1293.09→1234.15 ms，整模吞吐 108.5942→108.5700 tok/s。
  原始判据通过，同 BOLE 34/34 一致。回执
  `twig-L0-immutable-reference-prefetch.duxLgRk9/model-run/L0_IMMUTABLE_REFERENCE_PREFETCH_INDEPENDENT.json`
  SHA-256 `d28972b6b682c8dae687feb71d69e83cd6038ea3c7c599a2e3df21ca690fa662`。
- **原生 Q2 状态发布。** 序号 686 的四 rank 在真实草稿取回前都通过原
  align 事件的非阻塞查询，观测到同世代槽位发布和两枚原生草稿，调度器收到
  原对象里的草稿。无额外事件或等待。第三枚草稿需使用可隔离的原生缓存写入，
  待在获准的同一真实物理 arena 验证私有页租约与四 rank 提交。
  回执 `queue-BOLE-passive-Q2-after-tail-view.zj6oYtEf/INDEPENDENT.json`
  SHA-256 `c05d826280feb5774565bcde99aa328db19eb5292e7abfc5a902a5451b5d38f0`。

- **Q2 续推与物理页。** 序号 686 的四 rank 在真实 PIECEWISE 运行观测到
  草稿 FA 的第 0 组，缓存两侧的形状为 `[6566,128,1,256]`，896-token
  物理页包含 7 个原生 128-token 块。938 页中有 23 个非活跃页（包含
  可驱逐的前缀），无哈希的非活跃页为 0。四 rank 的第二步 Python 事件各发生
  一次，首版采集器只接受 NONE，未记录真实 PIECEWISE 续推局部变量。当前未
  预留页或生成第三枚草稿。
  回执 `dispatch-BOLE-fixed-Q2-passive-COW-census.kw68Hj5I/INDEPENDENT.json`
  SHA-256 `390968dd466b4a5d9fa569ceddd2ba4566428f11bb019e9cac9108213cfefa75`。
- **DeltaLog 单组件实测。** 物理 3 对 160 步按原顺序交替配对，候选与原
  写回路径逐位相同。预热后的 152 步中，原实现与候选的调度总耗时为
  393.117→344.518 ms（−12.36%），原写回相关设备流区间为
  132.735→77.907 ms（−41.31%）。纯原生对照仍有 4 步 FP32 状态超线。
  100 步达到 BF16 最佳可表示精度后仍超原输出阈值。原否决保留。
  回执 `dispatch-DeltaLog-160-stock-run-latency.DTwbK9P1/INDEPENDENT.json`
  SHA-256 `9dca187a9f6554b62a785918cecb9a57d00f0b2bdae24c31bef40f6b966a85b0`。

- **原生 Q2 续推真机读回。** 序号 686 的四 rank 各在原第二步 Python
  循环中读到一次 PIECEWISE 非捕获续推。各 rank 的 hidden 为 BF16
  `[32,5120]`，position 为 int32 `[3,32]`，第二枚草稿 ID 为 int64
  `[32]`。原生发布结束后，三组局部对象的弱引用在四 rank 均失效。执行存储
  生命周期尚未证实。匹配的 drafter 组有 23 个非活跃页，均有哈希。未取得私有
  页租约或产生第三枚草稿。独立回执
  `dispatch-BOLE-fixed-Q2-direct-piecewise-continuation.fv5QHic1/INDEPENDENT.json`
  SHA-256 `5928c33281d896e344603d406821e8c0a962c64024bde129fe3a9ea6bd2e56eb`。
- **R28 前 BA 观测的原生前向流。** 旧原生 K1 实际回执确认同一 rank 2、L20、
  PIECEWISE、目标角色及实际 capture 为 false，唯一否决是观测点与
  `global_stream()` 不同。同一 owner 的原生 rank2 和 34 条完整输出通过。
  前向观测现以释放版 `_model_forward` 的确切 runner、上下文、线程、逻辑
  设备和入口当前流为归属，先核对实际 capture 和流，再读取张量。原采样与
  状态更新的 `global_stream()` 判据继续适用。旧否决
  `r28-passive-BA-canonical-query-true_k1.GoyzOQPs/model-run/R28-PRE-BA-LIVE-RANK2.json`
  SHA-256 `eb310c192cbd49b9a40f4ec091aaf449db294e76e0332ba7d074911b86df33f1`。
  新入口通过设备屏蔽验证，回执
  `v030-R28-L20-passive-pre-BA-forward-stream.fkJRYr7F/PASSIVE_FORWARD_OWNED_STREAM_BOUNDARY.json`
  SHA-256 `6dab51328d6eae709e38b96d3bbcaa42907a90c68f299dc6ce77422135e2be0d`。
  新真机双路已排队，当前无配对结果，句柄
  `queue-R28-passive-BA-released-Qwen-class-dual.P5cQTqkL/`。
- **独立 AOT 暖启动。** 四 rank 回放已封存的历史冷启动图。同一配置下，固定
  本地请求的原始输出一致，启动至健康检查的文件回执墙钟为
  250.284→146.152 s，原生引擎初始化日志为 97.68→44.46 s。四 rank 仍缺
  暖启动尝试时钟，保留原冷启动否决。这些数值描述本次启动诊断，AOT 净贡献
  和服务吞吐尚未验收。独立回执
  `aot-gated-backbone-warm-only.ohHsibVb/aot-fresh-boot-pair/WARM_ONLY_INDEPENDENT.json`
  SHA-256 `37f5ee9582fe04554f085d551a8ef4305e3af0be7ad83d9d6f0ba225ea5aacb1`。

已验证的正式吞吐配对为 0/3。达到相同模型和负载吞吐提升 15% 后再执行任务准确率。

### 续跑接续点

下列四项新回执位于 yyp 的 `/home/chicaihong/ascend/qwen36-resume.61jWrLqC/execution-20261202T131927Z/yyp-dynamic-48h-20261204T132413Z.qOJ3MWZz`，路径相对此目录。

**Twig V9 EAGER 连续接管。** Qwen3.8-27B BF16、vLLM/Ascend 0.30.0、TP4 物理 2–5 的 B32 宽四在 compact 序号 693–695 连续发布三步。原生 K2 排空、原模型四 rank 状态、采样及 34 条完整 SSE 通过，独立 FP64 覆盖 768 个 rank/层记录。第四步在 compact 696 进入 rank 准备前被原 FA 逻辑页门槛拒绝。第三步有一行的 128-token 逻辑页内偏移从 122 接受四个 token 后到 126，896-token 物理页内偏移为 638。随后的原生宽三排空实际跨逻辑偏移 126、127、0。以全部 32 个请求的原生采样结果匹配，排空和 K2 交接对应另一套 dynamic 时钟的 692 和 693。保留三步资格和第四步拒绝。回执 `twig-V9-eager-four-adjacent-protected-v2.tlEmIQm5/model-run/FOUR_ADJACENT_INDEPENDENT.json`（SHA-256 `81314497da2112684a6c23bdfceb47ebc8f171fbf873f8f73f1650149e18af19`），同运行 `model-run/compact-native-private-worker/DYNAMIC-ENGINE.jsonl`（`6e16a8de6ff7639370e3f8466c98b6354d5d5a246f76e34c3ee8061594e3b7f4`）及该目录下的 `ACTUAL_NOMINATION-3-ef7708ce48b1b2b130e0a68efce4db2e8c67967596436edc6c5411fa330d5dab.json`（`b25ac7a58acc5fd84e86ef500a36d3a3685a2412a104884271087898c47a8327`），时钟复核代码 `v030-twig-work-reuse-independent-clock-join.AARnJXFc/read_workspace_reuse.py`（`ac54896726a1b4dfde68ae80aa32e896b6cc94d7061eccfa21bc918ab3c72322`）。

**Twig V9 PIECEWISE 选中图。** 修复 inference tensor 捕获上下文后，四 rank L0 私有图启动通过，HTTP 完成全部 34 条 SSE。rank 0 的当前空闲 HBM 未达到保留因子与一个稠密候选暂存区的门槛，11 次准入均取消。候选接管、实际候选 FP64 行数均为 0。owner 退出码 0，独立验收退出码 2。118.364 tok/s、TTFT 52.615 s、TPOT 145.690 ms 只描述本次原生路径诊断。独立回执 `twig-V9-piecewise-captured-selected-dense-native-inference.q2bQODfs/model-run/PIECEWISE_CAPTURED_SELECTED_INDEPENDENT.json`（`75183f69c6633668205d550d74520247fce533a83e4e57e277f38f2bd835d14d`），准入轨迹 `twig-V9-piecewise-captured-selected-dense-native-inference.q2bQODfs/model-run/compact-native-private-worker/COMPACT_CANARY_ENGINE.jsonl`（`a6cf5d61f00f6cb446ab105ba4ca48411bf6bddaa749b8e25d2c8e6a78ddf10a`）。

**Twig 冻结吞吐门槛。** 正式同配置整模配对的吞吐提升需达到 15%，随后执行任务准确率，原数值门槛继续适用。32K 输入、并发 32、固定输出 512 的原生实测墙钟为 129.016 s。同等输出达到目标需节省 16.828 s。原生纯 B32 迭代耗时 10.761 s，较小批次的纯解码迭代合计 16.964 s。在其余耗时固定的假设下，移除所有纯 B32 迭代也只有 9.10% 的吞吐提升。这是用历史实测时间做的预算计算。回执 `v030-twig-native-15pct-decode-wall-budget.QdXE2gww/PERFORMANCE_BUDGET.json`（`e6652df385d98eaeaf524028ca6a73dfd5d70ee1b7c2b61cc211109cbf807f73`）。

**DeltaLog 单流整图。** vLLM/Ascend 0.30.0 在物理 3 对 B8 的物化、原生回退、保留状态及候选重入完成一次整图捕获。捕获返回的三组对象保持存活，两次都在同一显式流回放。两次回放的三阶段六类状态张量及三个 BF16 输出缓冲区均与 EAGER 逐位一致。FP32 对独立 FP64 的最大归一化误差为 9.8114e-8，最大相对 L2 为 4.7016e-8，均通过原 7.92e-7 状态门槛。BF16 逐位相等只覆盖图重放一致性，其独立 FP64 输出验收仍保留原 0.00303 上限和历史下界失败。owner 与 verifier 退出码均为 0，物理 3 已释放。独立回执 `dispatch-DeltaLog-graph-selected-fallback-one-stream.GeZpoYrz/INDEPENDENT.json`（`edf003394ec7d30dd154c35a3b838de946e09b448aa6e742199802d9b22807ab`），结果 `deltalog-graph-selected-fallback-one-stream.physical-3.KXOdKzQE/selected-native-seam/RESULT.json`（`1da6e4f57d5eb52e8806be2adae305119b053d536a747a3adb2f0ab5868b88a4`）。

### 12 月 4 日续跑真机回执

以下回执均位于上述 yyp 目录。运行内正确性与隔离诊断仍按各自范围验收。正式整模同配置配对需达到吞吐提升 ≥15%，再执行任务准确率，沿用原独立数值、状态与逐 token 门槛。

**Twig 原生宽二与宽四的 L20 输入边界。** 固定顺序的两个实际 TP4 arm 重现四 rank 的 L19 和 L20 边界及原始采样结论。当前行的 L20 输入、QKV 与 B/A 投影、卷积输出、递归 QKV 和 G/beta 在四 rank 逐位相同。首个已记录的差异是 rank 2 的 L20 FP32 递归种子 `[12,128,128]`，随后该 rank 的递归输出分歧。两个 arm 读各自真实历史槽位，前序接受数及种子来源有别。继续用实际 L20 rank 2 前缀逐步读交接与写入，随后需要同一历史状态的对照来区分历史累积和宽度本身。独立回执 `dispatch-Twig-Q2-Q4-layer20-gdn-seams-pair.4FqLovfz/PAIR_INDEPENDENT.json`（SHA-256 `5988ba1a6020f5a247b70069b4a995376c0d073fd6d01d3d8fafc8cb83e36dbb`），前缀调度 `dispatch-Twig-Q2-Q4-L20-rank2-prefix-pair.cyFzvq0e/`。

**Twig EAGER 独立 FP64 快读回与原生终态别名。** 快读回及其历史对照均实际观测 10 个受保护帧，采样区间中位数为 3318.889→2226.358 ms，整模诊断为 75.93→80.42 tok/s。四 rank 操作数完整对应的跨次帧数为 0，两次诊断各自保留原门槛，正式吞吐未验收。独立回执 `v030-twig-fast-FP64-diagnostic-readback.OMz3h2u6/INDEPENDENT.json`（`d6fb18c491042d124e023b14f55e75836516adf4afc286e718d380227a5fb4c6`）。后继实际运行证实 320 个设备端原生终态相等且有限，复用同一读回消除了 7.5 GiB 重复主机传输。原独立 FP64 覆盖 2,560 行，34 条流完整、零抢占，EAGER 整模诊断为 82.21 tok/s。独立回执 `twig-V9-work-accept3-exact-fast-FP64-alias-live.zzAvMdvX/model-run/TERMINAL_ALIAS_LIVE_INDEPENDENT.json`（`f6962990ed9e16b207a25055f08bb456d8ddaa9bd6aa13d5983a357b154b78b6`）。

**Twig PIECEWISE KV940 与 KV938 的 Work 保留边界。** 两轮均实测三次全 rank 宽四图、34 条完整流与零抢占。KV940 第一次尝试再次接管在 compact 序号 698 被 rank 0 拒绝，空闲 HBM 为 269,185,024 B，较 279,943,384 B 的实占 Work 下限少 10,758,360 B。其余三 rank 已领取的 Work 取消，原生路径继续。独立回执 `twig-V9-piecewise-kv940-work-accept3.CyEQXkGr/model-run/KV940_GRAPH_WORK_ACCEPT3_INDEPENDENT.json`（`1d8bbb74b7e1c0e05c8b136dfb20f571d48b061540d016423bb7f4718040a075`）。KV938 的四 rank 首个同批次原生 K2 已通过，rank 0 在后续实际纯解码接管点（compact 700）为 289,456,128 B，高于持有 Work 的 279,943,384 B 下限。当前 Work 租约只覆盖一次原生 K2，其存活期已在后续候选重新准入前结束，该步按新分配的 517,009,408 B 门槛拒绝。四 rank 完整 Work 重入仍待通过。独立回执 `twig-V9-piecewise-kv938-work-accept3.0zodBzbA/model-run/KV938_GRAPH_WORK_ACCEPT3_INDEPENDENT.json`（`36f7c4150da5eac73b8571632f6f83d8187cf0a2b959c0fcab56518751766293`）及同目录 `WORK_REUSE_CLOCK_JOIN_INDEPENDENT.json`（`1d3aa4f6a8d3aa25ed29d123068a93e843f2589e4acc12cb20d6afb51d47a08c`）。

**Twig 当前 B31 四层接续。** 新入口已封存，设备屏蔽的安装、B31→原生 K2 类型交接与独立读取均完成。仍需在外部 TP4/32K/512/BS32 的自然运行中观测真实纯 B31，保留混合原生 MTP1 和 B32 原路由，复核四层、四 rank 数值、状态、采样及原始流。入口封存 `v030-twig-B31-four-layer-current-main-owner.Dh4HzfQC/READY_SHA256SUMS`（`abafd195c1e6e05cfdf986af6afc25dda8177f3ed7d4b29945241ddbe7d6e9f4`）。

### 续跑回执 · 12 月 5 日 01:31 UTC

**实测工作量给出的纯解码覆盖上限。** 同 KV938 原生总耗时 127.33 s，纯解码 26.28 s。保持其他阶段及其时钟不变，吞吐 +15% 要求纯解码降至 9.67 s。即使把 BS32 纯解码的 10.46 s 全部消除，整模上限也为 +8.95%。只允许 B16–32 加速时，该段需要减少 88.71% 耗时。按实测轨迹预算解释，扩展中小批纯解码和降低原生路径开销都有必要。回执 `v030-twig-native-phase-envelope-CPU.lJkfCu81/INDEPENDENT.json`（SHA-256 `e4c347bc16fbab31fd3a30549a7cc55a10e72ad7bba957260f86aae732a935b2`）。

**DeltaLog 真实权重派生输入 160 步。** 物理 3 对同一槽位、同一世代、连续原生 q1 的合法复用，将实际状态物化从 560 降至 210 次，35 步省去整组物化。两条路径的输出、状态和全部 12 个未分配槽位逐位一致，换槽与重置均经过真实物化。候选和旧路径的 FP32 状态最大归一化误差均为 4.446181e−7，符合 7.92e−7。纯原生控制的 FP32 最大为 8.198217e−7，4 步超限。100 个有原生行的步骤在最近 BF16 可表示值下已超过 0.00303，上界观测为 0.00372082。保留原始数值否决和 N16 失败。回执 `dispatch-DeltaLog-160-stock-run-elision.RN5nJ5jg/INDEPENDENT.json`（SHA-256 `8a3ef7c5b2a24dcce05a07b1785439e893dd659931350be2e91ed2649335a53d`）。

**固定 HTTP 入队下原生 K1 复现全部 token。** 两轮同模型、同已安装 vLLM/Ascend 0.30.0、同容量 KV938、32K/512/BS32。在第一次真实发布版 Core 调度前，按冻结角色顺序积满 32 个等待请求，并核对准确的 prompt 摘要及原运行队列为空。两轮真实全长收据通过，前缀预热相同，32 条计时请求与两条预热的 512 个 token 全部一致。采用此入口进行因果正确性诊断，正式吞吐仍使用冻结的性能协议。回执 `queue-native-ordered-http-correctness.OiNzAWAT/ORDERED_HTTP_NATIVE_PAIR.json`（SHA-256 `5f3930e04a266383b77753df921229fba6c193f4037b08e3e9054bb38ba77ab3`）。

**真正原生 K1 的实时 GDN 索引及逐 token 重复性。** 四个 rank 在纯 BS32 确认三个 GDN 组各 16 层使用 [32,2]。按发布版分支条件走直接重排。原生整模两轮的负载均为相同 KV938、32K/512/BS32，各自 34 条流完整、零抢占，两轮仅 20/32 条计时请求和 2/2 条预热全长一致。两轮均采用原生 MTP1。固定原生同模式的真实入队顺序与状态后，再做索引候选的归因对照。回执 `v030-native-K1-provider-reproducibility-CPU.SS2xHpE1/INDEPENDENT.json`（`bd8b422de5ca9756160272027f2e4b9d600d3eeb2ced17a41db6f108a177b19c`）。

**固定 HTTP 入队下纯 q2 GDN 优化通过完整逐 token 校验。** 同源 K3 双槽实际 K1 的原生对照和投影两臂，各 34 条流与前缀预热相同。4 个 BS16 与 108 个 BS32 步都通过真实的逐 rank 索引证据。BS32 的逐步配对中位耗时降低 25.38 ms。对同结构对照，吞吐 119.97→123.11 tok/s（+2.62%）、TPOT −4.28%、E2E −2.37%、TTFT +0.29%。相同固定入队的真正默认 K1 两次吞吐 126.07 和 126.31 tok/s，默认 K1 和无投影结构对照的全长输出也完全一致。此候选仅优化纯解码中合法的原生 q2 索引，仍需整模 BOLE 验收。回执 `queue-native-ordered-http-correctness.OiNzAWAT/ORDERED_HTTP_STRUCTURAL_PAIR.json`（SHA-256 `95c1e0d56660ff4d762b69e8f56206def1071aac1cd0fe98d06b6b6fce6af300`），计时与真机索引 `v030-native-K3-ordered-q2-timing-CPU.84FfnKki/INDEPENDENT.json`（`97e365afba19ae63695fa89a2710af42b6ac50b77e0a9f7288716dc786ccfda9`），跨结构原生复核 `v030-native-ordered-K1-versus-structural-unprojected-CPU.kQKWxohA/INDEPENDENT.json`（`e2c550ea577dd343084505471b261349896c911d3029e6740c39fff241bc6fb5`）。

**结构 K3 实际 K1 的两列 GDN 索引真机诊断。** 同源 shadow 和 projected 两轮均 34 条各 512、零抢占、原 rank 形状和各自 owner 验收通过。108 个同序号 BS32 步的中位耗时从 115.345→96.785 ms，逐步配对中位差 −18.245 ms。整模吞吐 +1.525%，TTFT +0.130%，TPOT −3.203%，E2E −1.800%。完整逐 token 对照为 19/32 计时请求，另两条预热一致。较早未修改结构对照和这次 shadow 本身只有 17/32 计时请求一致。实际首次投影在 seq685，两轮聚合几何首次不同在 seq793，现有收据没有请求级投影前沿，无法归因原始流差异。真机对照 `queue-native-structural-q2-direct-AB-authority.8ay2p4iw/INDEPENDENT.json`（SHA-256 `5a7440bf5bf5b581bca4198bae19a9bcc4e8a04a87d1327cdd8c30950f25a397`），三方读回 `v030-native-K3-q2-triangulated-raw-and-geometry.pJCSw9IN/INDEPENDENT.json`（`f2c8a7e7af417ff5695bdd3bba82350f74eba31dd5ee3550a96946a46462e594`）。

**四 rank 并行 FP64 与固定 HTTP 入队的 BOLE 整模。** 自然入队的并行校验轮在第 6 次原生排空后的送入条件失败。已执行的 11 个保护步的所有 88 组 FP64 和 352 组终态摘要确认为并行原计算，保护采样中位 1.146 s（上一 NEON 轮 1.377 s），自然整轮无吞吐结论。固定入队轮完成 10 个保护步、5 次排空和 34 条完整 SSE，80 组原 FP64 和 320 组终态摘要均实际走并行。逐步 FP64、递推状态和分配器通过。与固定入队真实原生 MTP1 相比，匹配 20/32 条测量序列及两条预热，最早首差为请求 28 的偏移 39。该候选的诊断吞吐 108.38 tok/s、TTFT 53.25 s、TPOT 171.04 ms、E2E 140.65 s，原生同口径两轮均值为 126.19 tok/s、52.67 s、135.09 ms、121.71 s。原逐 token 门槛仍否决正式配对。回执 `twig-full-bole-ordered-kv938.1ScUSvDa/model-run/ORDERED_FULL_BOLE_INDEPENDENT.json`（SHA-256 `30e88f09e9779744f5a537f28f0a35460c8bfd32d5ab6214c57468637311bd5d`），并行真机 `KV938_ACTUAL_PARALLEL_HOST_PROVIDER_INDEPENDENT.json`（`aea6d5e70f84a83390b8fec49572b01fa3f6c184d7cb8da502bb0a1cc7e435af`），自然轮部分已执行回执 `v030-twig-FP64-parallel-aborted-prefix-CPU.L03urdD8/INDEPENDENT.json`（`4cdf52c2c54bc821229836f7af09304d85e4b84583cc2701c92c4c5f35337bec`）。

**NEON 真机整模诊断。** 同 KV938、32K/512/BS32 的 NEON 轮保留原判据，实际 12 个保护步、6 次原生排空、34 条完整流、零抢占。15,360 次走 NEON 精确完整指标，12,288 次沿用原 BF16 和回退指标。吞吐 103.00 tok/s，TTFT 52.84 s、TPOT 186.47 ms、E2E 148.13 s。此前标量轮实际 10 个保护步。保护采样阶段中位 1452.08→1377.49 ms，总量 14.63→16.63 s。外部测试负载相同，接管轨迹不同，整模差值不能归因 NEON 叶子。严格跨模式逐 token 仍失败。诊断 `twig-original-full-metrics-neon-kv938.rLzVwoMV/model-run/KV938_FULL_METRICS_INDEPENDENT.json`（`6a961de1e41cdc959102f225280475870c951522b9b1f6026e4a93fdf3e3e139`），两轮内部覆盖核对 `v030-twig-neon-scalar-actual-coverage-CPU.Ic6bdhLy/INDEPENDENT.json`（`649192a22743fad54f1ee1fd15c4cf5be473c0d5e40f38c9e7bf0334ffe7d9a6`）。

**固定 HTTP 入队下混合 q2 索引逐 token 通过。** 同结构在原生混合预填充保留 1、8、16、24、31 行推测递推组时，活跃候选只改变该子批的索引。两臂 34 条流与前缀预热相同。吞吐 122.21→120.64 tok/s（−1.28%）。两臂 433 个计时步形状逐序号相同，24 个候选形状的混合步合计 −0.102 s、配对中位 −4.065 ms，其他混合步 +0.389 s，纯解码 +1.630 s。分 rank 的实时证据只记录各形状首次执行，阶段时间按真实运行形状归类。整模收益仍待证明。回执 `queue-native-mixed-q2-ordered.Esbp7yxh/ORDERED_MIXED_PAIR.json`（SHA-256 `e6995670d0e84996a1ee5d3987999800062e3b535ca3779c2ebe3fe85ba0c4b5`），分阶段读回 `v030-native-mixed-q2-ordered-phase-CPU.C7yzCQ9U/INDEPENDENT.json`（`fb43a37d7de5a15d6b5297f5b41606c6e05bc16d6b9b0060ad81ed53945b75cf`）。

**固定入队 B24 双接管与原生剩余分叉。** 实际 C1 20 行 CCE、4 行原生回退，C2 22 行 CCE、2 行原生回退，两次独立排空与逐行数值通过。对同入队顺序的原生 PIECEWISE K1，候选 B24 EAGER 的 32 条测量序列均在 C1 起点之后出现首次差异，原拟的两个接管前观测位置未合格。请求 28 在 C1、C2 均为原生 K2 补集，C1 实际输出偏移 36–38，首个差异紧接在 39。请求 24 两次经 CCE，首差在 157，晚于 C2 输出偏移 84–87。需要在当前请求 28 的实际原生状态交接位置定位。回执 `v030-twig-B24-ordered-cross-profile-raw-CPU.b6Ptidk0/INDEPENDENT.json`（`635a7eaf2c35030f00cd08e7e3dee9959e96c011b220c3f65cf1857e159f8bb0`），四 rank 当前路径与偏移 `v030-twig-B24-ordered-r28-stock-episode-boundary-CPU.Sh1cflxu/INDEPENDENT.json`（`31d9f7cbb3b6adf8df88f9992b854e51b8f4586144a75af3f555c9dae2405c01`）。

**真实混合预填充的原生 q2 子批。** 同源结构 K3 实际 K1 真机探针在解码 B1、B8、B16、B24、B31 的混合步分别获得四 rank 一致的原生 48 层索引、独立解码/预填充槽位及实际草稿口径。原始整模 34×512 与零抢占均通过。首次独立读回把真实预填充行条件误用于只读负例，收尾四个纯解码步正确记录了拒绝，没有改动原张量。在新读回中按实际发布版调度时钟核对全部 20 份正回执和 16 份负回执后通过。激活和性能待下一轮。回执 `v030-native-K3-mixed-q2-recurrent-projection.kk46wckv/ACTUAL_MIXED_RECOVERED.json`（SHA-256 `0355218e01ed16e602b5b7ac488b538956bbd4355920ac152b6e8d3973d1668a`）。

**四请求首次排布变化通过真机对照。** 原先 q4 被 HBM 保留门槛否决，同一轮的两个实际原生宽四步在移除探针 NPU 临时聚合后通过。q2、q4 均完整逐 token 复现各自 34 条归档，并保留原始状态、FP64 和真实采样条件。在第 154→155 步的首个观测排布变化，四个请求的四 rank 已证实同一真实前态和输入。L19/L20 所记录的 BA、QKV、递推种子和末态均相等。晚期观测已出现更早的输入分歧，后续定位继续沿真实前态连接。回执 `queue-Twig-first-layout-q4-host-snapshots.cXwbmjU2/PAIR_INDEPENDENT.json`（`1a415777d85e22d492b9aed3b7838cacaf0a056f14175f05c1be01cad39035c9`）。

**结构性 GDN 当前 q2 的 CPU 正向和真机观测负例。** 发布版对齐 block table 依据实际保留量生成两列或三列。真实 K1 预期两列，结构 K3/实际 K1 仍保留三列。CPU 用发布版原通用索引路径复核，严格均匀 q2 且当前合法时，前两列等于原 gather 输出，覆盖 B1/2/8/24/31/32 和 17 个退回条件。真机只读探针将主模型和 drafter 的同号层误合并，在首个实际纯 B32 停止，原探针负回执保留。当前没有真机索引提速结论。CPU 回执 `v030-native-K3-effective-K1-GDN-q2-three-to-two-cpu.aJvPKgGF/MASKED_GDN_Q2_INDEX_EXACT.json`（`c11cf371c866c9d0cbcb03b5ac3cb2f8e05feef693f290cb9dec0e65ede01616`）。

**真实四请求晚期观测及采集上限。** q4 同臂归档的 34 条流均逐 token 相同。三帧各三个逻辑位置的 BA 观测超过 192 KiB 旧采集上限，完整新判据保留否决。独立部分读回在四个请求最早观测位置都看到四 rank 递归种子已不同，BA 记录完整的位置则在 L19 和 BA 输入都已经不同。后续前移到真实排布首次改变的原生第 154/155 步，检查同请求位置与前态。回执 `v030-twig-multi-role-L20-actual-partial-readback.z56qPNdI/sealed-partial-CPU.y39WX5Tx/INDEPENDENT.json`（`afc7be44b4770752c7a10409eecf7a2f8ca531e0078d1b3276f0096166458b21`）。

**原判据 CPU 叶子的 NEON 对照。** 保留的 128 份 FP32 原生终态和 32 份 FP64 错父对照与原 Torch 及当前标量实现完整结果相同，峰值逐位一致。15 个异常/回退用例及 393,216 个浮点相对边界对照通过。OMP2 同时段标量到 NEON 中位耗时分别为 148.20→119.56 ms 和 49.48→36.68 ms。真机整模收益待验证。回执 `v030-twig-terminal-metrics-neon-cpu.PgzGOnv5/OMP2_NEON_INDEPENDENT.json`（`26ddc29e57a87ad4a0d1840686dcbc58ed1386b19c1c1041606254c42d7793a7`）。

**结构性 K3 双槽、实际原生 MTP1。** 调度与提议器真机全程限制原生深度一，未执行 BOLE，物理 KV938、静态配置 K3、每个 GDN 组双槽。两次测量的步数与总执行 token 为 404 与 548,864，均实际 BS32，34 条流完整、零抢占。相对真正配置 K1 的原生 128.68 tok/s，本次为 120.58 tok/s（−6.30%），TTFT 52.60 s、TPOT 144.30 ms、E2E 126.34 s。32 条正式计时请求中的 19 条和两条预热与真正 K1 原生完整逐 token 一致。当前追踪和物理结构均可能影响时延。首轮启动判定错误地期待 K1 配置深度，修正为验证真实配置深度三与四 rank 正内存捕获回执，实际 K1 单独依靠四个 rank 的调度和提议证据。零宽或大于一的提议均未计入原生 K1。独立回执 `native-structural-K3-slots2-effective-K1-KV938-startup-v2.muXEojo4/model-run/NATIVE_STRUCTURAL_K3_EFFECTIVE_K1_KV938_INDEPENDENT.json`（SHA-256 `1070f6d9e81697ec01df8f0a11e728f6b391a6c0d34ddff3d81dfc6d38d008d4`）。

**B24 真机两次接管、两次排空。** 第一次 23 行 CCE、1 行原生回退，D1 排空后从真实 B32 原生草稿桥接到第二次接管。第二次 22 行 CCE、2 行原生回退，22 个候选行均实际接受第四个 token，四 rank 完成状态发布及 D2 原生排空。两轮采用原第 0 层逐行 FP64、BF16、原生回退、采样及状态判据。34 条 SSE 各输出 512，owner 和独立验收均退出 0。回执 `dispatch-Twig-B24-two-original-epochs.e4kTDHeg/INDEPENDENT.json`（SHA-256 `fdf48a3996d6e62529965c1c95383cd688f5e2656502fc46817e86db361eaaea`）。

**B24 真机两次接管的整模逐 token 对照仍失败。** 同一冻结的 34 条输入和测试角色，相对默认 EAGER 原生 MTP1 与此前只完成第二次准备/撤销的 B24，完整匹配的都是两条预热和 0/32 条计时请求。首个不同输出位置在第二次接管前的请求分别有 3 条和 9 条。局部状态证据不能归因整模 token 差异，也不启动正式配对。独立回执 `v030-twig-B24-two-episodes-raw-parity-CPU.X415AxDw/INDEPENDENT.json`（`f2098dcccba10f2854a94148838e2b4b357d0c8a35e23637204652ff25a71198`）。

**B24 真机第二次接管准备与撤销。** 第一次 B24 真实发布 23 行 CCE、1 行原生回退。原 D1 四 rank 与随后 dynamic 690 的新鲜原生 B32 K2 桥接均通过。依据当前真实采样、草稿、分配和各 rank HBM 门槛，四 rank 完成独立的第二候选准备与撤销，原生前沿不变、34 条流完整。第二次前向、状态发布和 D2 尚待验证。独立回执 `dispatch-Twig-B24-detached-C2-prepare-cancel.ruLpVH3B/INDEPENDENT.json`（`72e63c272965fc9fb00d66fa6b7b3f19411e2d499d33b7d3e10066d8b6039196`）。

**L19/L20 四请求只读对照。** 默认 q2 的实际四 rank 覆盖全部 21 个已接受观测位置，原 34 条完整 token 流逐位复现。q4 对照已接续，待据真实输入和递归状态定位另外四个分歧。回执 `dispatch-Twig-multi-role-L20-holdout-q2.humUosO0/ARM_INDEPENDENT.json`（`942d4cf0ebbcd7b4ea56f7ba67486cb89318f1c5618109a5b0b1c8fa97aa516f`）。

### 续跑回执 · 12 月 5 日 01:04 UTC

**L20 反向因果与全 34 条核对。** q4 真机只替换实际相同输入的 rank 2、L20 B 投影的 12 个值，取由默认 q2 对应行计算得到的值。目标请求与未干预默认 q2 在输出偏移 39 的前两项分数、argmax、实际 token 和完整 512 token 都一致。其余 33 条完整输出均与原 q4 相同。相对默认 q2 的完整流一致性从 23/34 到 24/34，尚有 10 条分歧，最早为请求 17 的零基输出偏移 177。默认只读 q2 和实际独立未植入 q2 的 34 条流完全一致。反向回执 `dispatch-Twig-reverse-q4-default-q2-L20-BA.wSZlTA5d/Q4_REVERSE_DEFAULT_Q2_BA_INDEPENDENT.json`（SHA-256 `bcaf18f4fd92a49d715361f043cff8edae31999dc49671b1c25a0045b08e8a33`），全批复核 `v030-twig-reverse-q4-all-34-default-q2-raw-parity.bzUV6vID/exact-role-wire-CPU.6n270hi8/INDEPENDENT.json`（`f4cff1206b1c9b9073b70ac50969b842192e4523ad19caab694ad8e15806063b`）。

**B24 真机原生交接和普通 B32 桥接。** 第一次确实发布 22 行 CCE，2 行原生回退，保留原始真机数值和四 rank。原生 D1 在 dynamic 689 全部归位，随后同一 32 请求固定世代在 690 的普通原生 K2 目标中，证明真实原生提议器产出深度三的草稿。34 条流完整、零抢占。初次独立验证从 JSON 回读后把 GDN 层号作为字符串重新排序，导致四个已签名原始 drain 摘要比较失败。核对独立四 rank 原始 worker 记录后，只恢复原有整数层号序，原始摘要、世代、采样、动态图和源码条件全部通过。第二次接管尚未准备。原负回执 `dispatch-Twig-B24-typed-ordinary-bridge-only.mKVLDoUu/INDEPENDENT.json`（`07098177c5bc1d5958a6f9b60ce0c8d7d527b544238b2e843fd7e542d1ed1f7b`），恢复 `v030-twig-B24-actual-bridge-JSON-type-recovered.EhhmpyS3/INDEPENDENT_RECOVERED.json`（`45b2a4f73d07c5df55205c3a887c25493eb0da0d232bde06e2d372297069fff3`）。

### 续跑回执 · 12 月 5 日 00:41 UTC

**同 KV938 原生 MTP1 诊断。** 原生 PIECEWISE 0.30.0 的四 rank 使用实际同模型、KV938、32K/512、外部 BS32，原始 34 条流各返回 512、零抢占。原生吞吐 128.68 tok/s，TTFT 51.73 s，TPOT 132.39 ms，E2E 119.38 s。当前同容量 BOLE 诊断为 105.87 tok/s、52.50 s、178.38 ms、143.65 s，变化 −17.72%、+1.48%、+34.74%、+20.33%。参照这次原生读回，吞吐 +15% 对应约 147.98 tok/s。当前版本的严格跨模式正确性仍待通过，正式 MTP1 配对和任务准确率尚未执行。回执 `native-stock-mtp1-piecewise-KV938-diagnostic.GS7OWRx3/model-run/NATIVE_MTP1_KV938_INDEPENDENT.json`（SHA-256 `13d9924ad12a1bfae2588355596365b2aa9f0ac95a543ed27bc9b2cde8e35568`），诊断对比 `v030-twig-same-KV938-native-versus-current-diagnostic.H2xYxvHL/INDEPENDENT_COMPARISON.json`（`a08618137579df7506d66e9a1cb08aed7e2d38f0bd39b0fb7b7265977a77efa4`）。

**首次分歧的 q2 单臂因果对照。** 真机只替换请求 28 在 rank 2、L20、逻辑输入位置 32805 的 12 个 B 投影值。其余调用及准备前状态原生。干预后的该位置递推终态和下一输入种子与归档 q4 逐位一致。首次分叉的输出偏移 39 上四 rank 实际处理结果一致，前两项分数与 q4 一致。该请求完整 512 token 与归档 q4 相同，和未经干预的 q2 从原偏移 39 分开。当前 34 条流全部结束且与真实 rank 采样匹配。因果结论适用于目标请求和观测坐标，归档 q4 只有前两项分数。正式对照保持默认 MTP1。独立回执 `dispatch-Twig-treated-q2-L20-rank2-BA.Tg9YTNn1/Q2_COMMON_BA_CAUSAL_INDEPENDENT.json`（`5ba863845456c8863037d293f705f5e27e5030053b38b72a73630d352e5369ac`）。

### 续跑回执 · 12 月 5 日 00:24 UTC

**KV938 完整原指标的 CPU 比较优化。** 实际模型调用了 12,800 次先前已逐位验证的原完整指标计算，保留 10,240 次原 BF16、向量和回退计算。独立复核保持原 FP64、四 rank 状态、图、Work 和原生排空判据。整模诊断为 105.87 tok/s，TTFT 52.50 s，TPOT 178.38 ms，E2E 143.65 s，历史同范围去重诊断为 102.06 tok/s。原跨 EAGER 逐 token 仍有分歧，正式对照需保持原门槛。独立回执 `twig-V9-piecewise-kv938-work-original-full-metrics.YXtWDfSd/model-run/KV938_FULL_METRICS_INDEPENDENT.json`（SHA-256 `411489dcca6319ea8ffe4b99d23fc638625ece215f783c370683bbfdbc70302b`）。

**原生批不变投影的真实 L20 行。** 用真实 ND 权重和前述 rank 2、逻辑位置 32805 的 BF16 行，已发布的批不变投影在 M64、M96、M128 的 288 个位置产生逐位相同的 B/A 与 FP64 最近 BF16。在原真实 M96 装包中当前行结果与原 q4 一致。历史默认 q2 在该行的 B 结果仍有差别。原模型返回的 q4 共 34 条完整 token 流逐位复现，下一项因果验证只需要处理默认 q2 的实际该位置。独立回执 `dispatch-Twig-Q4-L20-rank2-BA-released-anchor.gKPE7RmU/BA_RELEASED_REAL_INDEPENDENT.json`（`711b430e5c64e5f90d03c8fa0d0c47e59b3c15197a9c4aef871817065f20969e`）。

**逐请求单卡分流及原生回退。** 物理 3 的严格 all31 合成验证被宽四的第 8 行 BF16 门槛拒绝。候选与原生在该坐标逐位相同，四个 FP32 终态通过，错误位置是零起算 node 0、head 8、列 110，离最近 BF16 差六个可表示序位。原报表把联合判定误用于单独 q2 字段，CPU 恢复确认原生 q2 卷积、递归、FP64 和真实对齐均通过。恢复回执 `v030-twig-B31-plus-one-fp64-veto-readback.LZ2lnGf7/INDEPENDENT.json`（`e0234e8a6bc28bbeddccc46013b9c0cb4f376b8aada5a4719b2ee955963e6040`）。改用原有逐行准入逻辑的后继实际运行，30 行发布候选四宽状态，失败的一行沿用已经分配的原生 q4，独立原生 q2 继续通过。旧联合失败与回退行的 BF16 失败继续保留。独立回执 `dispatch-Twig-B31-plus-one-q2-rich-mask.MpYu2Bnb/INDEPENDENT.json`（`0de11a3034e8906387eb834d86d45767cf99147a59b4822e66c12127c26fc59c`）。四 rank 真实缓存分配、递推、长程和原生排空仍待联合验证。

### 续跑回执 · 12 月 5 日 00:04 UTC

**共用上下文余量双臂。** 33,284 上限的 stock 和 B26 实际加载同一模型、相同物理 FA 页与 628,401 KV tokens，两组各 34 条流、零抢占。候选观察到 dynamic 780→781 的 32→31 收缩边界。原生目标最大位置加宽度为 33,279，四 rank 真实完成深度三提议。原上下文 33,280 会拦下这一整批提议。B26 自身的三个深度三来源帧为 dynamic 810–812，仍受原剩余或页内门槛约束，连续接管 0 步。原强判定器要求输出写在已关闭的实际 owner 目录，初始派发目录外的读取失败保留，使用同一工具和原判据写入 owner 目录的独立结果为负。整模 104.66 tok/s 属于本次诊断。双臂几何回执 `queue-Twig-B26-common-headroom-pair.Zm8JjJXu/PAIR_GEOMETRY.json`（SHA-256 `53440e1d49d523177c315af82f1e1c73769cb73fd472485da0aaa4638e94f061`），派发读证负回执 `dispatch-Twig-B26-common-headroom-b26.m3LkWj3W/ORIGINAL_B26_INDEPENDENT.json`（`8f0382e10ed8579f27f9b86a52894115b677db32d175802538bb98315527cb5d`），恢复后严格负结果 `twig-b26-headroom-b26.eq6TYUC6/model-run/ORIGINAL_B26_HEADROOM_OWNER_LOCAL_INDEPENDENT.json`（`0440a990c257e6f0308470779b3d4f28c321aa32944cd595a6d3c71c5ebb905a`）。

**KV938 两帧采样分段。** 四 rank 两帧原运行范围独立通过。引擎采样 2,192.21 和 2,066.39 ms。各帧最慢的 rank 0 两层终态及错误父节点比较合计 971.26 和 950.82 ms，写真机状态并原位置回读的主机区间为 67.39 和 54.61 ms。原 FP64、四 rank 状态、图和选中态去重范围维持，原跨 EAGER 与逐 token 门槛仍失败。诊断不插入设备同步，区间包括原排队工作，保持正式性能未验收。独立回执 `twig-V9-piecewise-kv938-two-frame-sampler-phase.bNUbtkU1/model-run/KV938_SAMPLER_PHASE_INDEPENDENT.json`（`8e0458e91b4a46bf647dd117a66c81ed1c8db5e94f2ab11cf95a94a801e05ac4`）。

**按行拆分纯解码。** 现有原生三槽扁平索引在混合 q2/q4 上会读到其他请求的槽位。安装栈设备屏蔽的 CPU 诊断验证了 q2 原生成员与私有 q4 成员按组投影、带槽位角色的 126 个位置原序回拼，以及按行接受数处理。原强判定继续应用于每个选中行。真实队列、缓存写入、四 rank 路由、长程、原生排空和正式性能资格仍待验证。CPU 回执 `v030-twig-B31-plus-one-q2-CPU-owner.Fk2wajKL/CPU_PARTITION_DTYPE.json`（`f6db5736d56c8928b8840bcc1f82382c1be621cf48de5302a108942112f5d88f`）。

### 续跑回执 · 12 月 4 日 23:50 UTC

**纯 B8 当前真机。** 34 条流完整，owner 退出码 0，独立验收退出码 2。dynamic 913 收到八行带真实来源证明的原生深度三草稿。原剩余或页内门槛阻止了首次候选发布，当前连续接管 0 步。整模诊断为 99.02 tok/s。回执 `twig-narrow-b8-real-draft-origin.OmRZpDvi/model-run/B8_RICH_DOUBLE_INDEPENDENT.json`（SHA-256 `822b450ad15b87e022ab50ea6ab007b57ad191bc496549f4988acb3e28ca7f6f`）。

**原生批不变 BA 单卡。** 物理 3 直接运行已安装的 Ascend `linear_batch_invariant`，未启用全局模式。三组固定合成输入各自比较 M64、M96、M128，共 864 个输入行。候选 A/B 均跨行及跨形状逐位一致，并与合成测试中的原生输出及独立 FP64 最近 BF16 一致。预热后典型设备时间约为候选 0.27 ms、原生 0.11 ms。真实 L20 行及原生 MTP1 完整逐 token 对照仍待验证。独立回执 `dispatch-Twig-released-batch-invariant-BA.Z0aNkxc5/INDEPENDENT.json`（`a0a6469cc8c7a46bdc77d45ea4c78383e04ac5acc28482bf14a0b6b9713828f4`）。

**共用上下文余量原生几何。** 实际 Qwen3.8-27B 加载后确认有效目标与 drafter 上限 33284，四 rank 物理 FA 页均为 896 tokens，KV 容量为 628,401 tokens。固定 32K/512 外部并发 32 的 34 条流全部完成、零抢占。13 个实际固定长度的批量收缩点在新上限下满足长度条件，未观察到带四 rank 签名的较宽 donor。当前原生几何对照的配置深度为三。B26 候选已由同一 MAIN 系列接续，正式 MTP1 配对仍待正确性资格。独立回执 `dispatch-Twig-B26-common-headroom-stock.QOEOeMMB/INDEPENDENT_GEOMETRY.json`（`6fbe000f34a83ba97a79844e588a77ef40f55c630043eaf7a86e03ace755785f`），系列句柄 `queue-Twig-B26-common-headroom-pair.Zm8JjJXu/`。

### 续跑回执 · 12 月 4 日 23:35 UTC

**L20 实际分块行对照。** 当前固定顺序 q4 的 34 条完整 token 流逐位复现原 q4。将 rank 2、逻辑位置 32805 的同一 BF16 输入行复制到全部位置后，M64 的行 32–63 和 M96 的行 48–79 复现历史 q2 的 B 投影，其余行复现历史 q4 的 B 投影。A 投影全部一致。14 个稀疏邻行对照和另一分配的对齐视图均维持各行原结果。FP64 最近舍入检查在该坐标复现 q4 的 B 投影。原严格跨宽度逐 token 门槛仍适用。独立回执 `dispatch-Twig-Q4-L20-rank2-BA-row-layout.O0j2z1qi/BA_ROW_LAYOUT_INDEPENDENT.json`（SHA-256 `55849c92c694352ae5cb3e70b8a823aedbed018fe7a539fbce9460e10cc7d3a7`）。

**纯 B26 草稿来源真机。** 全部 34 条流完成，候选连续接管 0 步，独立验收退出码 2。当前实际收到了五帧带四 rank 签名的原生真实草稿，其中 dynamic 813–815 各有完整 26 行深度三。真实来源分支没有收到全零草稿行。本轮在 compact 818 触发原剩余输出或页边界门槛，819 缺当前普通 FA 前瞻所有权，820 到达剩余输出或上下文边缘。负回执 `twig-narrow-b26-real-draft-origin.Al60Hmzi/model-run/B26_RICH_DOUBLE_INDEPENDENT.json`（`91277f130f5160ab3538c3459612fbbb2006b9fbeb64c14a9e1676c031a5d4ea`）。对固定 32K/512 的请求终止边界继续核对整批 drafter fit。两个已有尾部观测的原生目标最大位置加宽度为 33279，原生全批 fit 再加 3 后超过 33280，四 rank 均停在提议器调用之前。独立回执 `v030-fixed-length-draft-shrink-origin-readback.RB4d6zF4/INDEPENDENT.json`（`58bbbd49cb0cf07bc711077afd8a7dde9ef945a414789989e5f6d58c050572aa`）。

**KV938 选中态 SHA 去重。** 480 秒入口的完整客户子进程因外层时限停止，保留结果 `twig-V9-piecewise-kv938-work-firstframe-selected-alias.dXe64Yki/model-run/NATIVE_RAW_ARM_RESULT.json`（`22f8edf8fa3cc1a020b26788f63890bc1ebea498fae8fd89522159a653a5cdf6`）。沿用已完成历史运行的 900 秒预算后，34 条流、十步保护帧、四次单 K2 后 Work 重入均有真实证据。两个重复采样 token 映射导致旧式排空读证无法唯一关联，保留负回执 `twig-V9-piecewise-kv938-work-firstframe-selected-alias-retry900.IZCUolaB/model-run/KV938_FIRSTFRAME_SELECTED_ALIAS_INDEPENDENT.json`（`23febe527ee4021311dc2aa15e19a3054358a03a7f5af65fa441c72379bda22e`）。用签名时钟和实际逐请求输出偏移恢复同运行独立交接，80 次选中态 SHA 复用节省 1.875 GiB 逻辑重复回读，另有 2,560 行原 FP64 及 320 次原终态别名。整模诊断为 102.06 tok/s。多轮 K2 条件和原跨 EAGER 逐 token 对照尚未通过，正式 MTP1 配对仍为 0/3。恢复回执 `v030-twig-KV938-selected-alias-signed-drain-readback.JuaR66HL/KV938_SELECTED_SIGNED_DRAIN_INDEPENDENT.json`（`4fab0f242fe9ba599aa60ee091ff2664e238c3396ebb2f73717f192965c37281`）。

### 12 月 4 日收敛回执

**Twig L20 同输入行对照。** 当前固定顺序 q4 完成 34 条流，所有原始 token 序列与原 q4 逐位一致。rank 2 的 L20 在逻辑位置 32805 用同一 BF16 输入行和同一已加载权重。在行 57，M64 与 M96 均复现历史 q2 的 B 投影。固定 M96，行 57 与行 86 的投影不同，行 86 复现原 q4。该位置的因果对照确认了行放置影响。继续分离分块位置、同块邻行和存储对齐，保持跨宽度逐 token 门槛。独立回执 `dispatch-Twig-Q4-L20-rank2-matched-BA-shape.mOLafs7O/BA_MATCHED_SHAPE_INDEPENDENT.json`（SHA-256 `e086d10ded007b6f0bf42d0811731eab37c6784e9c7dffde066c7efc3853fdbc`）。

**Twig 当前纯 B26。** 真机完成 34 条流，owner 退出码 0，独立退出码 2，候选连续接管 0 步。整模诊断为 103.77 tok/s。11 个不同的前端准入点记录缺失或不兼容的第三个真实草稿。dynamic 801、802、803、805、807 的四 rank 实际运行原生深度二提议器，形状为 26×2，旧全零过滤每次只保留两行。dynamic 799–809 的同一组 24 个请求每次原生采样都返回两个 token ID 0。dynamic 809 确认在进入提议器前停止，入口收到 26 行深度三零占位。下一轮通过当前 worker 真实提议与跳过分支、同一草稿张量回读及请求世代证明草稿来源。当前回执 `twig-narrow-b26-rich-double-current.xVmtKwp7/model-run/B26_RICH_DOUBLE_INDEPENDENT.json`（`46c67723d1eed13d9619f05f5c9ae4f8ae24f0857af2c4b8f96c442d86b2a343`），来源复核 `v030-twig-B26-genuine-zero-frontier-readback.ZIzCmAwR/INDEPENDENT.json`（`1973686786bfd37ed5d67ac24758635895082cc8baeae9b597d0e0a14e068788`）。

**Twig KV938 快读回与终态别名。** 34 条流完整、零抢占，十步宽四覆盖 2,560 行原独立 FP64。九步在四 rank 实际捕获图，其中四步与 Work 重入同帧。320 个设备端原生终态节点通过有限及逐位一致检查，实际省去 7.5 GiB 重复主机回读。整模诊断为 101.96 tok/s，原 EAGER 逐 token 对照仍有分歧。正式三轮配对完成 0 轮。独立回执 `twig-V9-piecewise-kv938-work-fast-FP64-alias-diagnostic.sadewh07/model-run/KV938_FIRSTFRAME_ALIAS_DIAGNOSTIC_INDEPENDENT.json`（`6bb42bda722c1efcaee5a03aa77365904095ebb66a321e084deff979d508d37d`）。后继逐层选中态 SHA 去重已在目标镜像通过设备屏蔽的真实启动，四卡回执见 `dispatch-Twig-V9-PIECEWISE-KV938-firstframe-selected-alias.CUARGdUS/`。

### L20 投影、窄批接管与图模式 Work 的后续回执

**L20 实际前缀与 B 投影。** 首次前缀独立读取因 JSON 列表与 SSE 元组的表示差异退出。保留失败 `dispatch-Twig-Q2-Q4-L20-rank2-prefix-pair.cyFzvq0e/L20_TEMPORAL_PREFIX_INDEPENDENT.json`（SHA-256 `4a290d3458da02767f5b4e211fc36fe876a3539945eb87b6327022ea4f791135`）。只统一容器表示后重开原始回执，改动单个 token 摘要的反例仍被拒绝。39 个实际位置的首次分歧在 rank 2、L20 的 32805。原生采样前缀、上一位置 FP32 终态和当前 q/k/v/g 相同，只有 β 分歧。32806 的当前操作数重新一致，此时读入种子已分歧。恢复回执 `v030-twig-L20-prefix-exact-representation-readback.p7mpikXt/INDEPENDENT_RECOVERED.json`（`1c6da0287072557b834d68b02a8bdb6f273a1b901eaca3f94ba6fa6a2361337a`）。随后真机配对确认 32805 的 L19 输出、L20 hidden/residual、RMSNorm 输出和 B/A 投影入口 BF16 行逐位一致，实际打包 `M=64` 与 `M=96` 的 B 投影结果首次分歧，原门控输入 b 和输出 β 随之分歧。两个 arm 使用的局部查询行分别为 1 和 2。矩阵形状和放置位置的作用待独立控制。投影回执 `dispatch-Twig-Q2-Q4-L20-rank2-beta-seam-pair.ENuhkZgj/L20_BETA_SEAM_INDEPENDENT.json`（`11610372b99d05e88da6a2a52a0ee21fbdc29a813728c30582d5c946101e2f0f`）。

**B31 原生真机与 B26 准备。** B31 本轮完成 34 条原生流，诊断为 103.62 tok/s。没有 124 位置的候选发布，旧读取器找不到 `COMPACT_CANARY_ENGINE.jsonl`，外层退出码 1、独立验收退出码 2。原始流回执 `twig-narrow-b31-four-layer-current.gZHtZwXD/model-run/NATIVE_RAW_ARM_RESULT.json`（`860977b4e87c5aadc370dff1c98ddfa060233303384de7324b931091cd889a25`），独立负回执同目录 `B31_CURRENT_HYBRID_INDEPENDENT.json`（`09fb9e8c351a2e633afa287c0284c26b04d02a769efd12fc128fe8c6a736b2c5`）。dynamic 782、783 的上一帧各有 31 行真实深度 3 草稿。本帧最少剩余 7、4 token，均低于原接管前的 8 token 下限。实际首先执行的拒绝分支未留记录。推导回执 `v030-twig-B31-archived-readiness-floor.EQ6YqUYM/ARCHIVED_READINESS.json`（`52596f47d9d7e06aec4d7fb70e4ef53ce66cf7385e545e0033403c0d291dc884`）。当前 B26 EAGER 四层入口的设备屏蔽安装及原门槛对照通过。旧 B26 的两步真机与原生清退只用于尺寸和所有权，当前两步各 104 位置、四 rank 的独立 FP64/BF16、采样与清退仍需真机。封存 `v030-twig-narrow-B26-rich-double-live.72vEoCbJ/READY_SHA256SUMS`（`4761f6c577469525643b662802b52a0907cb8093aac8ed75cb7287d7f803f6c9`）。

**KV938 PIECEWISE 同运行图捕获与 Work。** 实际模型完成 34 条流、零抢占和 2,560 行原图 FP64 检查。四 rank Work 重入共 4 次，全 rank 图帧共 3 次，其中 2 帧在同一当前帧同时证明 Work 重入和图结果。已通过的范围只覆盖一轮原生 K2 后的工作区复用，多轮 K2 和单行 accept3 的原组合门槛仍失败。原有三份 EAGER 对照的逐 token 检查仍失败，正式吞吐未验收。范围回执 `v030-twig-KV938-spanned-live-Work-graph-readback.TaEVOvJZ/SUSTAINED_WORK_GRAPH_INDEPENDENT.json`（`ba0eb2a7bbaea21826b2b5669cb3ba5e44a513136833f57fce05cc2d2d775da0`），原组合负回执 `twig-V9-piecewise-kv938-work-four-pure-handoffs.44HfjgjR/model-run/KV938_GRAPH_WORK_ACCEPT3_INDEPENDENT.json`（`067df21d9bd52659761f25145dac22adbae5f23d2b015111660a31923332dd35`）。后继图模式 FP64 快读回与终态别名诊断已启动，写入时待结束回执 `dispatch-Twig-V9-PIECEWISE-KV938-Work-fast-FP64-alias-diagnostic.nUhFJyg2/`。

连续原生 scratch 版 EAGER 真机过关。两个真实 L0 接管步的 8 个 rank 帧使用图选中结果，省去 8 次 eager 选中提交与 192 MiB 选中态主机回读。所有原 FP64、原生状态、原输出回读与当前原生调用均通过。独立回执 `twig-V9-eager-L0-captured-selected-assembly-v2.AuUSrlRA/model-run/L0_CAPTURED_SELECTED_INDEPENDENT.json`（458ba102…）。

后续 PIECEWISE 组合完成了原生发布图和融合预热，但新增私有图在进入真实 `capture_begin` 时触发 PyTorch inference tensor 上下文检查。没有进入客户请求阶段。对归属已验证的失败进程组执行清理后，下一组前向差异真机对照接续启动。保留组合失败回执 `twig-V9-piecewise-captured-selected-dense-native.xz9VrcK6/model-run/PIECEWISE_CAPTURED_SELECTED_INDEPENDENT.json`（b48f049f…）及同目录清理回执。修复在安装的 torch-npu 图入口验证捕获前后上下文，后继真机启动与准入回执见上。

真实 q2 与原生 q4 固定顺序的 request-28 输出偏移 39 前缀一致。四 rank 观测到进入拒绝采样前的 argmax 已分歧。q2 前两项 23.375、23.25，q4 为 25.625、19.375，其各自采样与对应 argmax 一致，两个完整 HTTP arm 和原判定通过。回执 `dispatch-Twig-Q2-Q4-first-processed-logit-pair-retry.SSMS2r7x/PAIR_INDEPENDENT.json`（470b76d2…）。首个分歧层待按实际输入行、位置、历史状态和输出定位。

运行内 q3 草稿预算的独立证据覆盖 40 帧。两帧在四 rank 均先因一个请求的三组缓存块增量退回深度 1，该请求也恰好跨 896-token 物理页。回执 `v030-twig-q3-first-denial-live-recovered.w0QWec3n/INDEPENDENT.json`（207876ac…）。保留跨页原判据。普通 q2 去拷贝 V2 的 7 个 rank 帧，688,128 个 BF16 输出及 88,080,384 个 FP32 终态字逐位等同原生。两帧的两条 rank 记录各有 2 个原生与候选共同超出 FP64 参考的 1 ULP，另一次因保守显存门槛未执行。回执 `v030-twig-q2-L0-v2-strict-negative-readback.9uo9B3Dg/INDEPENDENT.json`（4687ef1c…）。

L0 图选中组装的首轮被原生私有 scratch 布局门槛拒绝，四 rank 均在发布前退出。原生运算临时状态是连续布局，捕获图的持有区与模型缓存使用带填充步长。首次独立回执 `twig-V9-eager-L0-captured-selected-assembly.5Y9mr1q2/model-run/DEFERRED_L0_INDEPENDENT.json`（ae984dc1…）。随后按真实分配角色修正，屏蔽安装验证和上述独立真机重试均通过。最多四步连续接管首次真机完成一帧 128 token，第二步旧图 epoch 判定拒绝，回执 `twig-V9-eager-four-adjacent-protected.ykumJKml/model-run/FOUR_ADJACENT_INDEPENDENT.json`（9dd05b53…）。保留近邻状态、真实原生和逐 token 门槛，后继修复其 scope 连接。

设备图先经 L0 私有影子通过，再在两次真实受保护帧、四个 rank 上成为实际 BF16 与因子的生产者，每步省掉一次候选 eager 校验计算。仍由当前真实原生递归一次提供全部 FP32 状态、独立 FP64 和回退检查；整模 34 条流通过运行内复核。影子与活跃回执分别为 `twig-V9-eager-L0-private-device-graph-shadow.RkzimUyI/model-run/L0_PRIVATE_GRAPH_SHADOW_INDEPENDENT.json`（b7e31039…）和 `twig-V9-eager-L0-active-private-graph-verify.uaxYa2gj/model-run/L0_ACTIVE_GRAPH_INDEPENDENT.json`（28cd9dda…）。本轮只完成 L0 路由资格。

最新预热 PIECEWISE 的 19 个归位步合计 4.180 秒，两个保护步及排空合计 8.182 秒。四次真实 B32 宽三前驱请求深度 3，四 rank 均在同一个缓存批次组合检查中回退至深度 1。耗时与各步签名的回执为 `v030-twig-V9-prewarmed-actual-phase-diagnostic.QQM7Nij4/INDEPENDENT.json`（1c64f947…）。采样分数观测首轮在完整模型初始化的源码摘要检查提前停止。修正模组指纹中的一位后，两个同镜像设备屏蔽入口均通过，保留首轮原始错误。

DeltaLog 修复输出对象生命周期后，通过物理 3 单流整链图，捕获一次并完整回放两轮。两轮的初始物化、原生续步和 Delta 重入状态及 BF16 输出逐位与 EAGER 一致。原整模 BF16 输出判定继续沿用历史结果。分段与单图回执分别为 `dispatch-DeltaLog-graph-selected-fallback-segments.TuL0Tmck/INDEPENDENT.json`（1872a83a…）及 `dispatch-DeltaLog-graph-selected-fallback-one-stream.GeZpoYrz/INDEPENDENT.json`（edf00339…）。

原生宽四对照重试完成 34 条流与 17,408 个 token。原生交付 L0/L1 与候选宽四的全部输出一致。首个固定请求分歧在 request-28 输出偏移 39，两条宽四路径的该步前缀、调度顺序和真实草稿相同，且与原生宽二出现同一差异。独立回执 `v030-twig-exact-controlled-q4-native-vs-cce.Mf3EYHrV/actual-triad-recovered.TwUuB7Ee/NATIVE_Q4_STOCK_CCE_FIRST_COORDINATE_RECOVERED.json`（6a54ab3f…）。补原生采样前实际 logits 的观察可进一步定位差异。

预热 PIECEWISE 达到 112.266 tok/s。四 rank 19 帧融合全部使用已预热组件，34 条流、原数值与状态在本次运行内闭合。自然入队跨模式的计时请求 10/32 完全一致，谓词保持失败。相对原生 126.992 tok/s，诊断吞吐 −11.60%、TTFT +1.69%、TPOT +19.44%、平均 E2E +11.79%。独立回执 `twig-V9-piecewise-integrated-fused-prewarm.BHvxBTc9/model-run/PIECEWISE_FUSED_PREWARM_INDEPENDENT.json`（27e4e90b…），启动回执同目录 `PRECLIENT_FUSED_STARTUP_INDEPENDENT.json`（4f1e3fb2…）。

物理 4 的 q2 独立初始索引真实组件保留 BF16 与两步 FP32 全量字节。真输入 B25 的设备耗时 0.568→0.206 ms，墙钟 0.662→0.914 ms。B32 证据包含 7 个复用输入。下一步先在纯 q2 的实际 L0 证明影子路由能避开额外逐层同步。组件回执 `dispatch-Twig-Q2-explicit-temporal-seed.CXIeRbHH/INDEPENDENT.json`（b00fbf1c…）。

DeltaLog 图诊断在 EAGER 前置阶段的自定义 decode kernel 报 507035，捕获与回放次数均为零，物理 3 正常释放。保留回执 `dispatch-DeltaLog-graph-selected-fallback-seam.LCDBKeKA/INDEPENDENT.json`（d98edb09…）。下一轮用有标记的流边界区分缓冲区生命周期与操作本身。

Qwen3.8-27B BF16、vLLM/Ascend 0.30.0、yyp 物理 2–5 的动态 V9 扩展 EAGER 已闭合。四 rank 15 个真实融合归位帧覆盖 28–32 行，其中 8 帧为新增尺寸。34 条 SSE 的 17,408 个 token 与同进程采样记录一致，原保护层与规范状态判定通过。91.532 tok/s 为本轮诊断。独立回执 `twig-V9-eager-integrated-fused-expanded.O3PLI3qj/model-run/FUSED_V9_EXPANDED_ORIGINAL_SCOPE_INDEPENDENT.json`（124b4656…）。

同一模型此前的固定入队 EAGER/PIECEWISE 各自通过运行内复核，跨模式逐 token 仍有 7/32 条计时请求出现分歧。旧自然 PIECEWISE 诊断的原生/候选吞吐为 126.992/103.881 tok/s。正式三轮继续要求原数值、状态及长程门槛闭合。纯原生宽四对照首次在预热耗尽有效窗口，保留回执 `dispatch-Twig-V9-EAGER-controlled-HTTP-native-q4.XjbFm7UX/Q4_DEADLINE_NEGATIVE_INDEPENDENT.json`（a0f893f9…），同源重试使用 1320 秒阶段额度。生成归位预热在原四 rank Worker 启动后执行，当前实际 EAGER 证明和屏蔽安装回放已通过，待正式图路径长程复核。

DeltaLog 在物理 3 通过真实 B8 部分退回原生并重入，四个选中槽位先物化 FP32，再由原生算子推进一步。六步最大状态误差 9.8114e-8，原门槛 7.92e-7，未选状态逐字节一致。独立回执 `dispatch-DeltaLog-selected-fallback-seam.Xt5TlLCL/INDEPENDENT.json`（9737c9f7…）。此前 BF16 导致的整模数值判定仍失败。

四 rank 一次性回收缓存实机确认，实际驱动空闲各增加约 847 MB，活跃分配值不变。四卡重新达到原 475,066,368 B 门槛，合计两次相邻宽四序列共四个活动步。回收耗时 62–66 ms/rank。该轮整模诊断为 98.478 tok/s，增加覆盖的同时吞吐未超过此前两步诊断。保留回收为关闭的诊断开关，优先减小活动步原生重复计算。回执 `dispatch-Twig-B32-cache-reclaim-once-after-native-drain.wKN7tz3V/CACHE_DIAGNOSTIC.json`（c49e6105…）。五次真实纯 BS32 作用域中，各请求首 token 均早于首次候选接管，回执 `v030-twig-B32-TTFT-activation-order.AyGMTuds/INDEPENDENT.json`（f9837e1f…）。

L0 失效复测保留逐行子判据。rank 3 两行的候选和原生 BF16 逐位相同，二者的 BF16 参考检查同时失败，其余原始子判据通过。四 rank 仍各执行前向 0 次、采样后 1 次原生，当前行未发布且原 owner 已清理。本次清楚识别为共同输出判据，早期 rank 1 的联合拒绝仍有独立证据。回执 `dispatch-Twig-B32-L0-lossless-per-row-gate.CgsfJLOQ/DEFERRED_L0_INDEPENDENT.json`（2e4f21f2…）。下一阶段按行执行原验收与原生回退，保留全部当前输出与原生 BF16 的逐位检查。

混合 B8 拿掉每 rank 576 MiB 的主机日志，使用 6 MiB 可复用设备快照，现场原数值、状态隔离、真实下一步 K2 和 34 条流均通过。回执 `dispatch-Twig-B8-bounded-three-GDN-groups-piecewise.5ByHSpAZ/INDEPENDENT.json`（a37de9fb…）。八个普通受保护层依次完成设备驻留影子和实际省掉重放。后一轮四 rank 共 32 次单原生前向，八层重复原生回放为 0，原四层直接候选原判据仍保持。回执 `dispatch-Twig-B8-omit-eight-original-replays-piecewise.kgYHTglw/INDEPENDENT.json`（063d3f6a…）。丰富核验耗时仍高，未计入性能。双缓冲证据单卡原路径 150.422 ms，新路径 150.446 ms，未获得收益。

物理 4 单卡混合宽度组件实机通过。24 个宽四与 8 个原生宽三的联合执行，在角色连续、交错及两种前序采纳模式下，与分离原生执行的 BF16 输出、FP32 多终态、已选状态、补集与 K2 接续匹配。测试用同机留存输入和明确标明的合成第四位置，暂无整模收益结论。回执 `twig-all-spec-b24-b8-native-fixed-v3.physical-4.rJfgNA9i/TWIG_ALL_SPEC_B24_B8_NATIVE.json`（ba20baa0…）。保留此前拼接入口的失败回执。

BS32 合并状态核验实机通过两步连续宽四和原生续步。每 rank 每步保留原来 288 项元数据检查，按视图缩为 13 次首读及 1 次批量核对。实际归一化调用 48→3。48 层完整 FP32/BF16 写后核对保持，相关主机读回 48→25。新鲜原生 MTP1 与候选吞吐 104.462→101.192 tok/s（−3.13%）。TTFT +4.66%，TPOT −7.12%，E2E −2.76%，独立回读真实采纳第三稿 60 次，两 arm 零抢占。回执 `v030-twig-B32-exact-scoped-pair-reopen.yIyF5BKV/JOINED_FRESH_PAIRED_ACTUAL.json`（b5125653…）。

延迟分配前向未使用的每层 24 MiB 临时目标后，带调度和 HBM 诊断的另一轮两步通过，吞吐 102.405 tok/s，为诊断口径。13 个纯 BS32 提案中两步实际接管，9 个先在页边界或剩余输出检查被拦截，另两个实际触及 HBM 门槛。四 rank 排空后同时恢复同等活跃占用，分配器保留量各增加 287,309,824 B，后续驱动可用量比 475,066,368 B 工作区留量少约 35–100 MB。回执 `dispatch-Twig-B32-deferred-target-eligibility-hbm.ri956NqB/INDEPENDENT.json`（0fe3e31b…）。区分工作区已经释放和驱动可用量恢复。后继一次性回收诊断保持原门槛，单独记录回收及同步开销。

L0 两步资格试验首个宽四帧实际做到四 rank 前向原生递归 0 次、采样后各 1 次。候选与同帧原生 BF16 输出逐位一致，rank 1 的原 FP64/所有终态联合判据仍拒绝。失败保护在首个 GDN 规范写回之前拦截当前 HTTP 采样并回收隔离进程。FA 与 worker 局部动作已经在隔离 owner 内投机执行。回执 `dispatch-Twig-B32-two-step-current-L0-deferred-native.qev9TSbJ/DEFERRED_L0_INDEPENDENT_RECOVERED.json`（1c9c28de…）。需要把联合数值拒绝拆成每行的子判据诊断。原限制原样保留。

DeltaLog 在物理 3 单卡的 Qwen3.8 真实相邻 B8 L0 帧通过 7 次满日志合并、六个缓冲区的迁槽以及非空槽位的清空重置。独立复核了 24 项带原 FP64 参考的状态判定，零状态失败。三组各有 3/8 处真实 BF16 不可表示误差超过原阈值，没有新增输出失败。回执 `v030-deltalog-adjacent-state-slot-reset-real-single-readback.OT02Sehk/INDEPENDENT.json`（72dfb510…）。整模 BF16 输出与原 N16 失败结论保持。

四 rank 实际预热通过后，BS32 生成卷积后缀成为两步连续宽四的实际发布输入。旧后缀重算为零，每步 48 层和 24 个分组完成原生规范化写回与回读。两步共 3,072 个层×请求通过四 rank 共同字节门槛，34 条原始 SSE 闭合。诊断吞吐 99.163 tok/s。现有持久证据为 `dispatch-Twig-B32-ttir-bound-prewarmed-causal-suffix-timing.4wXe4SS1/INDEPENDENT.json`（a726fc0c…）。运行时导入修复与实际预热分开验收。此前回退的两个编译产物二进制和元数据完全一致，TTIR 仅 47 个准确来源的路径标注变化，复核 `v030-twig-prewarmed-ttir-gated-original-k2-diagnostic.FBIcJRfl/actual-readback-v4.IVDnyo26/NATIVE_K2_FALLBACK.json`（2cb71e5b…）。

紧接候选的新鲜同配置原生 MTP1 为 104.462 tok/s，候选 99.163，变化 −5.07%。TTFT 为 51.683→54.252 s（+4.97%），TPOT 172.087→161.105 ms（−6.38%），E2E 139.620→136.577 s（−2.18%）。四 rank 独立原始帧复核确认候选只在两次接管实际采纳第三稿，共 64 次，MTP1 此位置为零。两 arm 零抢占，仍为单轮诊断。回执 `v030-twig-ttir-B32-fresh-MTP1-pair-third-join.5j4tQ8Js/PAIRED_ACTUAL.json`（937db858…）。

与同形状旧分组诊断相比，两个活动步的采样及内部收尾分别缩短约 128、120 ms，前向仍需 428、354 ms。两个活动步实际分别输出 128 token，邻近 15 个同服务 BS32 原生 K2 步中位数 232.29 ms，下一原生步输出 96 token。按观测产出比估算，活动步约需到 310 ms 才持平。活动步只占轮内引擎时间 0.73%，混合时段占 60.80%。后续两个宽四提案有齐全候选 token，因四个 rank 的实际工作区空间不足而未提交。估算与候选时序证据不同于整轮配对净收益。先削减前向重复原生见证，再扩作用域，保留每个 rank 的旧数值验收。

B8 共用 PIECEWISE 真实验证通过。四 rank 运行图捕获，已记录 245 次普通原生图路由，其中 23 次为实际 BS32 宽三。候选与排空两步走 eager。三组 GDN 原生 K2 卷积回读共 1,536 项，34 条原始 SSE 闭合。回执 `dispatch-Twig-B8-all48-three-GDN-groups-piecewise.Ot7pyHDe/INDEPENDENT.json`（a18c895b…）。候选真实时序递推覆盖四层 GDN，此轮未计图性能或 BS32 候选正确性。

真实 B8 已通过相邻两步持有状态的验收。调度步 491→492 上为同一组 8 条请求，中间无需 K2；其后一次原生 K2 正确读取了第二步写入。每次状态交接四 rank 合计核对 1,536 项 BF16 卷积及 1,536 项 FP32 时序状态，34 条原始 SSE 闭合。回执 `dispatch-Twig-B8-adjacent-four-current-v2.zyakd3Qs/INDEPENDENT.json`（c8e5c4d9…）及独立复核 `v030-twig-real-adjacent-B8-corroboration.RQaw1CyN/INDEPENDENT.json`（4a93eef4…）。三个 GDN 组各按自己的真实物理槽位读取 48 层生成后缀，单独通过 1,536 项原生 K2 字节对照。回执 `dispatch-Twig-B8-all48-generated-three-GDN-groups.SnDoUNNZ/INDEPENDENT.json`（3b344fa5…）。

真实 BS32 卷积后缀影子通过两步宽四，四 rank×两步的 8 次真实跨流等待均完成。48 层原快照与生成后缀逐位一致，原生写回、一次排空及 34 路 SSE 完整。原始无事件版在采样的全局设备流处退出，证据保留。修复版回执 `dispatch-Twig-B32-retained-chunked-causal-stock-shadow-event-v2.Wwz8y7fz/INDEPENDENT.json`（693de316…），独立复核 `v030-twig-real-B32-causal-stream-corroboration.UKHTJWo4/readback.eNj7xvqn/INDEPENDENT.json`（deb8c982…）。真实 BS32 布局组件的后缀打包耗时 121.167→0.900 ms，包含前向快照 122.292→7.651 ms。组件回执 `dispatch-Twig-generated-suffix-B32-and-B8-reuse-singles.NOoTJds4/B32_SUFFIX_AB.json`（e6fb25e7…）。

原生三稿的同配置单轮诊断完整闭合，纯解码峰值 28，吞吐 104.995 tok/s。回执 `v030-native-MTP3-unexpected-prewarmed-fallback-diagnostic.J5BwPiZv/NATIVE_MTP3_DIAGNOSTIC.json`（3e2f2143…）。按资格生成第三稿的整模诊断中，四 rank 最后一个累计刻度 640 次调用里有 620 次直接生成两稿，另有 20 次保留三稿。真实接管六步，整轮 99.657 tok/s。狭义指标相对历史同配原生 MTP1 为吞吐 −3.02%、TTFT +3.20%、TPOT −5.06%、E2E −2.02%。统计包含启动预热和至最后检查点的实际提议。回执 `v030-twig-eligible-Draft-K3-actual-diagnostic-independent.0HU7ez9O/actual-readback.MgYKUHgo/INDEPENDENT.json`（508d3963…）。整轮吞吐尚需进一步改进，正式配对仍独立完成。

最新实际 TP4 混合 B8 在 L0、L1、L2、L16 四层通过，29 个层×请求组合提交了候选选中态，26 个实际接受第四 token。每 rank、每层保留 1 次采样前原生验证，采样后原生递归为 0。全部 34 条 SSE 闭合。回执 `dispatch-Twig-B8-direct-four-current-one-native.EGcx89Dr/DENSE_DIRECT_FOUR_CURRENT_INDEPENDENT.json`（10769718…）。四层独立回读覆盖 128 个 rank×层×请求的 BF16 输出以及 512 个 FP32 终态，候选与原生逐位相同。三条原判据拒绝由两者共有的 BF16 舍入造成，仍按原 gate 回退。

生成的 L0 卷积后缀打包已在真实 TP4 的原提交路径执行，四 rank×8 行逐位一致且下一原生 K2 读回通过。实际原始 34 条流闭合，18 条原生旁路完整。整模正确性回执 `dispatch-Twig-B8-L0-generated-causal-suffix-shadow.XEhQMEJ8/INDEPENDENT.json`（a5370b79…）。真实 B8 日志布局的 48 层同卡组件 A/B 由 44.879 ms 降为 0.121 ms，单独记录描述符与分配耗时。回执 `dispatch-Twig-B8-48-layer-generated-conv-pack-ab.c7nHAWw7/DENSE_SUFFIX_AB.json`（7b75af5d…），本组用合成数值，原对照已具备稠密快照。

两次同配置原生 eager 的原始流独立复核也有 10/32 条计时请求发生 token 差异。较早 eager 与 PIECEWISE 为 8/32，两个 warmup 始终逐一一致。此结果表明原生独立运行已有输出漂移，图模式的单因素原因继续用同输入串行对照定位。回执 `v030-native-MTP1-eager-PIECEWISE-frozen-wire-drift-independent.b9wEHSth/INDEPENDENT.json`（2056f999…）。

正常 EOS 首波独立任务对照已给分，GSM8K 2/2→2/2，HumanEval 2/2→2/2，MMLU 0/2→0/2 且相对下降未定义。六条计分请求中仅 GSM8K 的 test0000 有实际候选接管；这些结果为分值流程诊断。评分复用两个已闭合的真实 TP4 服务输出，修复了旧 `Path.open` 的 `opener` 调用，未重跑模型。回执 `v030-current-short-six-case-MTP1-smoke-pair.bPFaCEkP/DIAGNOSTIC_COMPONENT_PAIR.json`（d62ddb3a…）及 `v030-current-short-HumanEval-two-case-smoke.BxX0VNsP/HUMANEVAL_DIAGNOSTIC.json`（4bf0b027…）。

当前通过的真实八请求混合批次保留 1 条预填充以及 18 条原生旁路，8 条 L0 候选中 7 条接受第四位置，34 条原始 SSE 闭合。首跑 37 个真实提案在写入前全部被 820 MiB 设备显存门槛拒绝。将 rich 资格路径的 576 MiB/rank 回滚快照放入同机主机内存后通过四 rank 原数值、状态与接续判定。回执 `dispatch-Twig-dense-mixed-eight-host-journal.KHZF2iJQ/INDEPENDENT.json`（1b34a615…）。使用该帧的四份本机真实输入，每卡 12 次配对的 L0 设备中位耗时从 0.418–0.432 ms 降为 0.204–0.210 ms。整模的直接选中状态回放随后独立通过。本次帧每 rank 执行一次采样前原生核对，采样后原生递归调用为零。组件回执 `twig-B8-real-input-four-rank-component-ab-readback.OF9KnOZT/INDEPENDENT.json`（107fc58c…），整模正确性回执 `dispatch-Twig-B8-direct-L0-current-one-native-witness.vXWQmuch/DENSE_DIRECT_L0_CURRENT_INDEPENDENT.json`（6b4b7858…）。整模配对吞吐另行验收。

发布版原生 MTP1 调整共有容量至 6400 和 0.955，102.762→109.094 tok/s，实测 +6.16%。这项性能记为运行时配置收益。候选与同配置原生对照一并测试。回执 `dispatch-Native-MTP1-6400-0955-common-throughput.Pw47flRG/INDEPENDENT.json`（a93cbbd8…）。生成算子使用实际运行镜像内 Triton Ascend 3.6.0.post2 与 CANN 9.2.1，在独立缓存中针对 Ascend910B4 编译。整模数值主链保持已验证的 CCE 实现，新的字节校验和卷积状态准备算子以独立真机配对为准。

实际单卡生成算子回执已读回。物理 3 的卷积后缀打包保留相同 BF16 布局，并在 B1、B8、B32 的 18 组测试中逐位通过。固定 masked/256 版本的 B8 设备中位耗时 1.011→0.120 ms，B32 为 2.410→0.121 ms。原对照包含旧准备步骤，输入采用真实布局及合成值。真实调用点需要独立的候选输出缓冲区，逐位通过同帧写回准备和回滚校验后才计入候选。物理 2 的生成比较算子和原字节校验结果相同，B32 FP32 路径实测慢约 46%，保留原算子。回执分别为 `twig-triton-A2-conv-suffix-pack-ab.physical-3.lgbFesM7/SUFFIX_AB.json`（345ad57c…）和 `twig-triton-A2-fused-exact-finite-ab.physical-2.doZrBI38/TRITON_EXACT_A2_AB.json`（d5d13fa7…）。

原生 MTP1 PIECEWISE 四 rank 实际完成捕获，34 条原始 SSE 均闭合。诊断吞吐 124.810 tok/s，eager 为 102.762 tok/s。10 条请求的完整 token 序列发生偏差，保持原判定并排除这次图模式诊断的性能验收资格。独立回执 `dispatch-Native-MTP1-PIECEWISE-common-throughput-v2.Ip4dmZDf/INDEPENDENT_GRAPH.json`（0954d66f…）。正常 EOS 短输入实跑另通过一条 L0 候选的四 rank 数值与原生宽三状态接续，保留真实预填充与 27 条其他原生请求。该行在选中步继续存活。首波完成及状态回执 `dispatch-Twig-mixed-normal-EOS-short-exact.0x3cva8i/SHORT_EOS_RANKS_INDEPENDENT.json`（59871dd0…）。选中步 EOS 退役仍待真机证据，正式质量继续独立执行。

当前优先提高 32K/512/BS32 的整模输出吞吐。实际发布版原生 MTP1 为 102.762 tok/s；同配置宽四两步候选原逐层字节核对为 97.711 tok/s（−4.92%），合并为一次四 rank 核对后为 99.813 tok/s（−2.87%）。后一候选 TTFT +4.49%、TPOT −6.21%、E2E −2.27%。各运行闭合 34 条 SSE。两次候选分别接管 8、6 步，仍是作用域诊断。独立配对及阶段回执 `twig-released-MTP1-and-collective-cost.pfpT3tRS/INDEPENDENT.json`（f5d7a9dd…）。

合并核对的宽四活跃步中位数 620.87 ms，同服务邻近原生 K2 宽三 217.54 ms。活跃步进入采样前 326.08 ms，采样与内部状态写回 288.51 ms，随后 RPC 5.79 ms。实测最后活跃步与紧邻原生接续合计分别交付 379 和 284 个 token。以相邻原生时延作敏感性参照，宽四步约需到 290 ms 才吞吐持平。优先省掉全宽原生重复计算及同步，然后重新决定扩大覆盖。归因回执 `twig-batched-byte-device-cost-attribution.PMqxEymr/ATTRIBUTION.json`（6ae24924…）。同上限 33288 另有 L0 两步零原生影子并完整 512 token 一致的实际正确性证据 `dispatch-Twig-cap33288-L0-two-step-zero-native-shadow.wbqZvFuJ/INDEPENDENT.json`（46ea9326…）。

真实 TP4 BS32 连续两步的 48 层 CCE 回执 `dispatch-Twig-B32-two-adjacent-width4-all48-exact-candidate.pOpEf1L7/INDEPENDENT.json`（58e53c401b7093e9c837f701cb9cc58e4d69c7603cdd5262c96b656e66bab513）。每步 6144 项原门槛检查，两步 48/48 层均实际接受第四位置，分别 1372 和 1296 个层×请求组合提交了候选第四位置。四 rank 选中态复绑，原生 K2 准确续步，34 条原始 SSE 闭合，无额外全局槽位。该证据仍属两步正确性，整轮计时、净收益与长程质量各自验收。

原生 K2 的实际混合调度回执 `dispatch-Twig-mixed-original-native-K2-shadow-real-v2.EdZAGRmn/INDEPENDENT.json`（70f16417…）。147/147 个混合步出现满足当前结构检查的原生草稿行，所有 rank 核对原生槽位，34 条 SSE 闭合。混合候选须保留非入选推测请求和实际预填充的原生布局、结果与槽位，独立检查下一步读取选中状态。当前宽四纯解码候选和混合专用检查彼此独立。

原生正常 EOS C32 校准第一波 32 条全部结束，11,338 tokens / 217.79 秒。第二波 31/32 条正常结束，保留原 300 秒客户端超时。独立报告 `qwen38-v030-quality-full-ready.ERGCUUjW/native-short-c32-calibration.2DmgjIX3/native-short-c32-partial-readback.FcGuAgtm/SALVAGED_NATIVE_SHORT_C32.json`（9f825b27…）。质量门槛仍冻结，固定长输入和忽略 EOS 的性能入口无法给正常 EOS 的短任务候选评分，需要实际短输入与正常 EOS 的入选和状态读回。

真实 BS32 连续两步的 L0 CCE 已独立通过。两步各 29 条通过原门槛、各 26 条真实接受第四位置并选中候选状态，四 rank 复核前步归属与最终 K2 续步，34 条原始 SSE 闭合。回执 `dispatch-Twig-B32-two-adjacent-width4-L0-exact-candidate.gJNbjVwD/INDEPENDENT.json`（7e5184cb…）。扩层的单步回执 `dispatch-Twig-B32-exact-candidate-all48-layers.bJz0iINs/INDEPENDENT.json`（830ec74d…）完整覆盖 48/48 层实际接受四 token 的候选提交。1536 个层×请求组合中 1388 通过原门槛、148 走原生保护。真实动态 B31、外层并发仍为 32 的四层样本也独立通过，回执 `dispatch-Twig-dynamic-pure-B16to31-four-layer-candidate.mJTqJSHY/INDEPENDENT.json`（9d123fc7…）。

请求输入与输出始终为 32768/512。在固定上限 33280 的同服务原生与私有原生对照中，实际 510 宽二且草稿器越界，511 宽一；两臂首个不同输出发生在 510 且其采样前分数已不同。把同服务两臂共同上限设为 33288 后，实际 510 宽三、草稿器有余量，并同一次发出两个尾 token，两臂完整 512 token 相同。跨上限独立证据 `dispatch-Twig-tail-cap-wide-33288-live-private.n34Ah4Xj/CAP_CROSS_COMPARE.json`（1aa93956…）。在该相同 33288 配置下，真实 CCE L0 两步候选与同服务原生及两份早先同上限对照逐一匹配完整 512，并通过原数值、状态与 K2 回读。回执 `dispatch-Twig-cap33288-L0-two-step-exact-CCE-pair.YFlc9Pt6/INDEPENDENT.json`（6d937a3d…）。原 33280 长程失败保留，正式计时仍按两臂同配置执行。

侧枝 L0 状态和 L2 BF16 校正后，L3 实际原生与候选 Q、完整逻辑 KV 前缀及可见后缀全四 rank 逐位相同，首个差异来自原生 TND 与分页 BNSD 的输出。L3 单因素改用同已发布 TND，根宽二、选中子宽一，四 rank 通过原 FP64/FP32 门槛，原模型输出返回 271，全部 64 token 与原生分组逐一相同。独立归因 `dispatch-Twig-side-L3-FA-residual-native-alternate-pair.eujaHwuW/INDEPENDENT.json`（c31c27e2…），实际修复 `dispatch-Twig-side-L3-released-TND-exact-output.zEI6baet/INDEPENDENT.json`（a42a8026…）。

Qwen3.8-27B BF16 在 yyp 物理 2–5 的真实 BS32 宽四先以原生保护路径通过，128 个模型位置、30 个请求实际接受四 token，四 rank 选中态与原生 K2 立即续步，34 条原始 SSE 闭合。回执 `dispatch-Twig-B32-real-one-width4-protected-native-worker-v3.03PxU2Ho/INDEPENDENT.json`（8490e619…）。同一入口随后接入实际候选 L0，32 个请求中 29 通过原逐请求、逐 rank 门槛，3 走原生保护。27 个已通过候选的请求实际接受四 token 并发布候选时序态，接续原生 K2 读回，34 条原始 SSE 闭合。回执 `dispatch-Twig-B32-real-one-width4-L0-exact-candidate.haeOR93f/INDEPENDENT.json`（75cc997c…）和独立轨迹 9fb58eb9…。单步、单层启动覆盖已验证，连续接管及正式计时仍单独验收。

两份实际原生 K2 与上述原生保护 K3 的三份整批原始结果使用相同冻结输入。27 条请求具有三方逐一相同的活跃步前缀，在实际宽四和紧邻的 K2 样本窗口内全部保持相同。独立跨进程对照 `twig-B32-real-one-width4-full-wire-attribution.LqWWHIj7/INDEPENDENT.json`（8986666d…）同时记录原生 K2 对照之间的后段差异，维持独立长程验收。

B1 双步 CCE、私有原生写入 canonical、私有原生写回四个原物理槽，三个实际长程 512 序列逐一相同，并共同在 510、511 处偏离同服务稳定原生。原槽对照 `dispatch-Twig-L0-two-step-private-native-stock-slots.OkCnD8g9/INDEPENDENT.json`（97bf3c52…），原始四槽和 96 个归一化平面已在真机核对。同输入的发布版 live 与私有 native 对照，下一步直接测量。

L0 连续两次 K3 交付真实 CCE BF16，四 rank 两次的四个终态与同帧原生逐位一致。首步选中态证实进入第二步，第二步与原生 K2 回读一致。独立验收 `dispatch-Twig-L0-exact-protected-two-step-live.EdCpQ3LL/INDEPENDENT.json`（584b4c4d…）仍为失败，两次候选轨迹只有最后两个 token 510、511 不同，172 个 SSE 分块边界全部相同。同服务两次原生 K3 严格对照通过，A/B/冻结三条 512 序列逐一相同，四 rank 每次 96 个状态平面及三租页关闭。可复用的独立证据 `v030-twig-k3-same-serving-stock-independent-recovery.lPpfQz88/INDEPENDENT.json`（0923c387…）；旧复核器只因内存元组与持久数组比较失败，按原完整数据值重开。零 CCE 的等归属原生控制用来分离状态落点与递推。

侧枝 28173→11 的真实四 rank 对齐显示旧因子与原生 L0 BF16 逐位相同，逻辑位置和 L0 起始前态对齐。原生影子重建实际用于子节点的 FP32 终态，旧因子的 FP32 父状态存在差异。使用相同操作数时各自的原生卷积结果对分组方式保持逐位一致，实际缓存归属与回读一致。真实回执 `dispatch-Twig-side-L0-predecessor-alternate-exact-v2.blUMJKBr/INDEPENDENT.json`（9b0dd6a6…）；下一次独立干预只换选中 FP32 父态，保留原 BF16 和门槛。

BS32 真机单卡的原生私有保护路径保持 BF16、全部 FP32 终态、无效授权保护及后继 K2 逐位相同。物理 2 上，同轮原生四宽单次递推 0.30364 ms，旧保护重放 1.89699 ms，直接搬运 CCE 加克隆输入 0.96052 ms，保留原有效输入对象 0.70002 ms。最后一组仅验证默认流的实际张量完全未改，整模图的别名和生命周期另验。回执 `twig-K3-fused-scratch-owned-input-repeat-B32.physical-2.kb5uI2Gw/TWIG_FUSED_NATIVE_SCRATCH.json`（7ed57911…）。组件保留 25 真行与明确标注的补齐输入。

B32 真实 worker V2 的首次启动在健康检查前被确切来源闸门阻止，实际 Ascend 平衡调度包装在主进程加载前已生效。已保留退出回执。后继预检通过实际发布版 EngineCoreProc 多进程子入口加载并验证确切包裹顺序，前置禁用 balance 模式，DP1 使用原生基础调度。真实 worker 后继验收独立进行。

L0 实际零私有原生递归回放独立通过。源请求四 rank 的七种实际输入与前态哈希、原生 BF16 和四个 FP32 状态全部等同于新请求中的候选。四 rank 选中态写入真实 canonical 槽，后继原生 K2 读回，活动 512 个 token 与对照逐一相同，34 条原始 SSE 闭合。实际见证 `dispatch-Twig-L0-native-witness-eight-observations.G9l97ogI/INDEPENDENT.json`（e1699f61…），零私有原生调用实跑 `dispatch-Twig-L0-exact-witness-stock-free-replay.Ee6rH9Ka/INDEPENDENT.json`（ae4bfc8b…）。范围为实际单个 K3 步的 L0，源输入见证、独立数值和四 rank 所有权同时通过。

BS32 调度入口在 23 个满批次实测了 736 条真实第三草稿。四 rank 在无状态授权时完整回落 K2，34 条 SSE 闭合。紧张批次原共享页池有 16 个空闲 ID，原生同队列第四位置需要另外 96 个。读回 `dispatch-Twig-B32-real-MTP3-draft-veto-over-K2.IpPtPgqf/INDEPENDENT.json`（bd45c8fb…）和 `twig-B32-real-MTP3-K2-reclaimed-ID-reader.2kZdhW2Z/INDEPENDENT.json`（5367e7d3…）。在已接受最初两个草稿的 703 个请求帧里，同一原生 K2 的 bonus token 与第三草稿哈希匹配 684 个。该条件只对应这 23 步的 K2 输出，宽四的正式接受率待独立实测。回执 `twig-B32-real-MTP3-K2-target-third-opportunity.9CetWHlN/INDEPENDENT.json`（b1a3cd18…）。

V128 私有热终态版本在同卡等宽组件实测通过。0、25、50、75、100% 命中下候选设备中位分别为 0.22642、0.22218、0.21575、0.20693、0.19480 ms。全命中原生为 0.22978 ms，旧缓冲提交为 0.24908 ms。独立物理 2 回执 `twig-K3-hot-terminal-graph-B32.physical-2.n4pYBJst/TWIG_HOT_TERMINAL_GRAPH_AB.json`（40547aad…）；25 条真行和 7 条标记补齐，原数值、15 项无效授权和实际设备图通过，仍属单组件。热终态每层每 rank 需保留 24 MiB 到采样后，部署须按最紧 rank 的真实显存及原生回退成本核配额。

全 48 层实际 K3 同帧核对覆盖四 rank 共 192 层帧。候选 BF16 与原生逐位一致，四个 FP32 终态也全部逐位一致。40 个 GDN 层获准使用候选 BF16。其余 8 个层各有一个 rank 的单元素同时触发原生与候选的原独立 BF16 一 ULP 闸门，涉及 rank0 的 34、41、48、56 层，rank1 的 8、58 层，rank2 的 36 层和 rank3 的 40 层。全组状态提交按协议否决，192 个原生终态恢复，34 条原始 SSE 闭合且活动 512 个 token 逐一对齐。连续两步入口保留该否决证据并在真实模型启动前停止。

精确来源和真机回执保留在 `dispatch-Twig-K3-live-all48-exact-native-order-output.04JpF4ex/INDEPENDENT.json`（f56d333bf5a1ab8fed8931ce9f24eb32c99c0c1af45b92950f5fb967c90cba80）。原门槛保持。后续无原生见证接管从原门槛已过且可绑定相同输入的层开始，八个失败层继续走原生。

BS32 同卡原生四宽图的成对设备中位为 0.223270 ms，Twig V128 缓冲输出并直接提交为 0.233910 ms。样本有 25 条目标机真输入及 7 条标记补齐，四个终态、BF16 与原生逐位一致，15 项无效授权均保护所有槽位。回执 `twig-K3-native-order-v128-buffered-graph-B32.physical-2.2wCY7lDb/TWIG_K3_BUFFERED_DIRECT_GRAPH_NATIVE_AB.json`（149f6b219e88654ab7765cb23838b8f67ec8ea0443efe8ef72372bae5f9c9f1d）。同宽算子差为 +0.010640 ms，整体仍需实际 BS32 所有权、每次前向接受长度和对照 MTP1 的配对实测。

K3 主链保留发布版 CANN 的 FP32 运算顺序。验证读取一个原生布局前态，保留各节点紧凑更新因子，按已选路径重放并提交。B1、B25、BS32 实卡同输入比较的 BF16 输出和四个 FP32 状态全部逐位等于原生，原独立 FP64 及错父节点控制通过。BS32 的 25 条真实前三节点数据保留来源，7 条补齐输入和第四节点均作夹具标记。原生四节点设备中位 0.29827 ms，候选验证加私有选中重放 0.29771 ms。证据 `twig-K3-native-order-chain-B32.physical-2.TCB2DxJE/TWIG_NATIVE_WIDTH4_AB.json` SHA `b2c295c1067c42ede3eb0d2a54cac6e3f024a23fed0777543c774f6c98513845`。BS32 同卡的 V128 设备图直接授权写回、15 项拒绝控制通过。相同四节点图设备中位原生 0.22857 ms，候选 0.24887 ms，配对差 0.02047 ms。证据 `twig-K3-native-order-v128-direct-graph-B32.physical-2.M4QTsCij/TWIG_K3_DIRECT_GRAPH_NATIVE_AB.json` SHA `fc6e69fa4abab083743a5612593fc62b8408d7c2267ea17b3b0747af8cf787e3`。缓存容量目标仍须整模实测。

精确顺序算子已在实际 K3 B1 的第一层生成模型消费的 BF16。四个 rank 的输出和四个 FP32 终态与同帧原生诊断逐位相同，选中状态写入实际页，后继 K2 读回，完整活跃 512 序列对两份独立历史回执一致，34 条原始 SSE 均闭合。证据 `dispatch-Twig-K3-live-L0-exact-native-order-output.vjYrf0RR/INDEPENDENT.json` SHA `be2bbf2206c8c28291340bdd5b22fe66273344852bf017abd556c494df8d158f`。原先两步状态诊断的逐位写回链完整，活跃序列只在零基 510、511 不同，保留 `dispatch-Twig-K3-live-two-step-canonical-L0-selected.49jhdF1H/INDEPENDENT.json` 的严格失败。第 0 层诊断仍计算私有原生对照，下一步是 48 层实际替换、连续请求与整模同配置计时。

真实侧枝的所有被核对发布页与下一轮实际读取一致。与分组原生在同一位置、同样输入行比较，首次观测到不同的卷积物理页与时序前态在第 0 层，首次产生可见 hidden 差异在第 4 层。同一层当前卷积输入相同、卷积输出不同，已接受偏移对应的三行历史中两行不同。证据 `dispatch-Twig-C1-side-state-first-layer-attribution-pair.qr5MR6hW/INDEPENDENT.json` SHA `a586ce36ee437234dff75f1d1b4eebafb0a993ab9a84ef4c74cde0f826af5a05`。独立核查下一步固定真实前序投影与缓存，比较原生卷积合并和拆步。

真实 K3 原生租约已取得三个提案并四位置全部接受。第一层候选算术和第三层实际 FA 归属的只读比较通过，34 条原始 SSE 闭合。随后候选只写第一层选中 FP32 页，紧随的原生 K2 在四 rank 读取该页并保留卷积后缀，原 native controller 退还三页。三臂都完整匹配两条 512-token 热身序列，唯一接管请求也在其中。另 31 条未接管请求在两条全原生轨迹之间已有尾部变动。仍保留原 34 条严格比较失败 `dispatch-Twig-canonical-true-primary-K3-actual-L0-selected-commit.WhwDGHVt/INDEPENDENT.json` SHA `13598510db9fdf62708ca6e00c697764e75f51ba408e1eb27d520dd2545dff61`，狭义接管通过由独立 `v030-twig-k3-l0-owned-active-scope-independent.kkP6Wrvh/INDEPENDENT_ACTIVE_SCOPE.json` SHA `635921888a73f267a3ca33ff39a8b6430627b8b84bae4472984502c39ff9bc5b` 支持。新的同帧 BF16 逐位门在 rank 0、1、3 拒绝，四 rank 保持原生输出及写回。闭合 `dispatch-Twig-K3-actual-L0-BF16-bit-gated-publication.uSJDESKF/INDEPENDENT.json` SHA `3b3fc340e14a3e0487343563c17155f1df559dc0b13f3d62dee17b113d66623f`。

侧枝首次分歧与采样前 BF16 分数对齐。绝对位置 32780 的真实 token 1697 后，原生 logits 的 271 与 430 均为 22.625，原生取 271。Twig 侧枝路径的 271 为 22.500、430 为 22.625，取 430。真实原生分组对照把同一位置放入与侧枝相同的双行输入，恢复了与原生 bonus 位完全相同的 BF16 logits 摘要及 token 271。原生分组本身无法复现差异。独立 `v030-twig-tail-pair-v3-exact-reader-dependency-recovery.JoloB1yn/INDEPENDENT.json` SHA `1caa6c87592799ddbdef5c667d95845eb9ac6704d612ea7679e8e14b9e1bf3d3` 及 `v030-twig-native-grouping-v3-exact-reader-dependency-recovery.AJxd2y6D/INDEPENDENT.json` SHA `b452608f6c0306815a5da0d44f3ff6a43606222bd20e62c9dc037498852f5082`。下一独立路径查询各层前态、卷积、FA 与 hidden 的第一次差异。

BS32 同卡同前态组件图对照使用 25 个真实请求及明确标记的 7 条补齐数值。原生三节点图设备中位 0.18439 ms，Twig 组合四节点验证与选中状态提交 0.28791 ms，配对差 0.10162 ms。原精度及授权页写回均通过。独立 `twig4-current-packed-vs-released-native-graph-B32.physical-2.iFBloFRx/NATIVE_CURRENT_GENUINE_GRAPH.json` SHA `f6a2ede017ecc49cd711bee52fdd967e376401ee59d87109525f746cf83f0812`。接入真实 C1 第 0 层后，424 个 rank 帧中的 256 帧由打包内核实际提供输出，168 帧 BF16 逐位控制回退，保留原数值与 320 个完整原生相同 token。严格全帧打包资格失败 `dispatch-Twig-C1-packed-BF16-real-layer0-dual160.VY2qyuqG/INDEPENDENT.json` SHA `6f03a878543454800845ee83bf64db80fbfd6e53a64d53479219f80d63f912d2`。另行用原始独立 FP64 和 BF16 相邻可表示值检查候选，保持完全相同的整模双请求门槛。

四节点树在 yyp 物理 2–5 的主路径长程复核通过。两条 160-token SSE 逐一比对原生，实测 106 次接受主孙节点、20,352 次候选 GDN 替代、同进程四次普通原生解码迭代，四 rank 退场通过。独立 `dispatch-Twig-four-node-C1-all-layer-positive-native-control.dQD7CByH/INDEPENDENT.json` SHA `53c9f05b2bb4f17e243df65e3a3d749699e3ef93b0e1913ae7efd0b80a4a8776`。本轮没有接受侧枝。真实侧枝共识运行中，5 层一致通过分页核、11 层一致使用原 FP16，所有发布判据通过，64 token 返回完整，第 14 个 token 仍是原生 271、候选 430。两次不同 FA 实现的实际候选输出 64/64 相同。独立 `v030-twig-alternate-fa-consensus-actual-independent.SN8WB70X/INDEPENDENT.json` SHA `4d3240eb4b39bf4c52ed72312391f43f8b9a88cfcb9b4ab564b17b978153e50d`。以 token 1697 的绝对位置 32780 关联原生 bonus 与候选后继 target 打分。

同卡同前态的实机组件对照，实际 B25 的原生三节点时延中位 0.224 ms、旧 Twig N4 私有路径 0.417 ms。B32 由 25 个真输入和明确标记的 7 条补齐输入组成，分别为 0.252、0.528 ms，两臂独立原数值通过。独立 `twig4-native-K2-N4-genuine-B25-B32.physical-2.XsQ1wP9T/TWIG_GENUINE_K2_N4_AB.json` SHA `65d3f4b00252b42675df11dac0baabdbbbfe157a595c66892be8cd6c79edbbe0`。A2 原布局组件合并全 V128、稀疏祖先、原生 Broadcast、选中页直接提交后，验证设备中位 0.439→0.387 ms，私有提交加复制 1.030 ms，设备图内原地提交 0.086 ms。四个终止态与原提交逐位相等，变动选中节点及错页、重复页、不合法索引控制通过。图内设备时间和 Python 墙钟分别保留，旧与新这两组有限比较均不签署整模。组件回执 `twig4-selected-resident-combined-B32.physical-4.Ez110sTf/TWIG_SELECTED_RESIDENT.json` SHA `f5e36e81fa061916edea83ee8ec7f496dff4a0583b8483a9d2be07cddecc837a`。

实际混合 B25 第一层影子观测，候选独立原 FP64 四项均通过，原七项门槛全 rank 一致通过 21/25。四个请求的失败限于邻近零附近的 BF16 逐 ULP 比对。保留原规则和全部原写入，独立 `v030-bole-mixed-output-bit-attribution.scEB1PTS/ATTRIBUTION.json` SHA `6e05db3e1d5452a601acc3add3c176fe9b10714031831cc880b294ed1015ef3c`。HumanEval 同宿主隔离评分，/0、/1 原生和候选均 2/2，损失 0 pp、相对 0%，保持原 EOS 与 3 秒限。独立 `dispatch-HumanEval-frozen-two-case-local-isolated.UBEuXiT4/HUMANEVAL_ACTUAL.json` SHA `6b796591d6bcb9a0d4d855d1389117be888e88350708a5e93392677fe59e0ef2`。全量质量和三轮正式整模配对仍待完成。

实际原生 0.30 全模分层事件通过，34 条原始 SSE 均闭合。四个 32×96 纯解码步的 48 层原生 GDN 递推 7.716 ms、16 层 FA 22.367 ms、目标前向 219.223 ms（rank 帧中位）。把原生递推假设为零后，按四 rank 最大值计算每步前向缩短的中位 3.472%。两条实际混合 B1 样本为 1.191/632.314 ms、0.188%。`dispatch-native-MTP2-full-layer-stock-GDN-FA-actual-budget.83LTC4vD/INDEPENDENT.json` SHA `1905daace2bf3284600287cec121ba3dd14e898f50849394725c2a2706e2af4d`。后续优先实测因子状态页回收及额外接受 token 能否减少整模轮数。

真实窄批原生 K3 修复通过，34 流及原 B32 23 步闭合。B2 真实两请求均接受第四位置，四 rank 各 192 个精确卷积/时序状态平面，6 临时页清理。独立 `dispatch-native-K3-adaptive-after-stock-lifecycle-flush.c4hCXBB8/INDEPENDENT.json` SHA `8182916a364736650e582275a33d5cbb917b34418240d315b2696bc950a1a31d`。全 B32 原生未改分配器时至少 1,011 raw pool ID（14.686 GiB），相同 .955/6400 保守零激活预算最多 14.298 GiB。若每请求在三组各释放一页，96 个可复用 ID，其中按真 K2 轨迹至少需 90。实际约束、冻结 prompt 页 trie、独立源码及反事实进度 `v030-twig-k3-capacity-economics.hxd4uii4/CAPACITY.json` SHA `4bf1570f86d815574af58608cd55abae94279e44b1720b80467f85a12265c3d8`。CPU 原三个槽强行插宽四会让发布版 flatten 跨请求别名，禁止作为晚期回退。

实际四节点两条 160 序列均逐 token 相同，均 53 步、424 个 rank 帧。首轮独立结果仍保留失败，因为正好 1+53×3 用完预算，四 rank 没有 unarmed 原生递推正控。入口 `v030-twig4-c1-native-precontrol.8QVYHLfe` 保持原两个请求和全部验收，先跑独立原生 cap8 正控。耐久运行队列 `dispatch-Twig-four-node-C1-all-layer-positive-native-control.dQD7CByH`。同模型 graph 单层 sampler 的 24 条实际 rank 样本逐位对应，首个读取器把末步释放的余下两个候选 token 误作 HTTP 必须返回，原生 scheduler 有明确的 cap=8 截断。独立回读恢复 `v030-twig-one-layer-lengthcap-reader-recovery.pMm5tJ30/INDEPENDENT.json`。

A2 四节点 40 核分片在同物理卡 B32 验证+选中提交 4.010→2.643 ms（配对中值 −33.89%），原输出、P/U、选中态和独立 FP64 全部通过。另行原生分页布局直接借用在相同 B32 图中去掉 25.166 MB 前态和 25.166 MB 全局返回转置，组件配对墙钟减 22.14%，状态不变和选中图可变通过。此路线仍需真实模型确证借用活跃前态不会被提前覆盖。另一方面实测 BNSD 分页前缀交错布局 22.69→7.60 ms（原实现的组件对照），实际整模次候选第 23 层两 rank 各一个越界坐标，原私有 FP16 对照过线，且未发布。独立 `v030-twig-alternate-paged-FA-first-failed-layer-proof.HJuyBG8L/INDEPENDENT.json` SHA `1bfda1f52b2ef714044b617793e6c0f57c321414e13eeff7ac126f273745647c`。未改原门槛，下一步四 rank 原判据一致后选布局，失败用已核过的原路径。

人类代码样例 HumanEval /0、/1 的原生及 V4 正常 EOS 双臂实机、独立读回通过。实际两臂完成文本在 yyp 本地 `v030-humaneval-two-case-local-completions.dZRlOPMA/packet`，安全隔离分尚待真实私有样本评分。DeltaLog 保持原 BF16 返回 ABI 门限。实际 vLLM-Ascend 0.30 gdn.py:422 目标分配 dtype=hidden_states.dtype 与模型 BF16 一致。独立模型权重派生的 160 步上，B1 45 步、B16 122 步的最近 BF16 也超原 0.00303 阈值。原 N16 输出失败及已修复状态证据全部保留。

三节点 Twig 前向保留因子、采样后沿已接受路径回写的全层 C1 验证通过。物理 2–5 同进程两请求各 160 token，与独立原生 SSE 逐一一致。两请求各 79 步、632 个实际 rank 帧、30,336 个实际候选 GDN 调用且 armed 原生递推计数为零。真机本轨迹均选主分支。回执 `dispatch-Twig-factor-selected-path-C1-true-tree-dual160-retry.d6Nw0V3x/INDEPENDENT.json` SHA `74b4e69e25c6f2fd35bc4dc9ebc4e6cdb607ffed9fc974848ff00cd67bce97d2`。独立读取器覆盖原数值、状态与退役。真实次分支源束复现后继 `dispatch-Twig-selected-factor-real-alternate-C1-sealed.Jw849pYi` 保留实际旧 64 token 尾部失配反例。

四节点闭式验证和仅选中状态提交的物理 2 B1、物理 3 B8、物理 4 B32 都通过 FP64 及错父节点控制。每核/算子诊断的中位分别 0.341、1.168、3.845 ms，跨批量没有同形状吞吐结论。B32 单选中全尺寸临时 25,165,824 B，四全尺寸等效 100,663,296 B。`dispatch-Twig-four-node-depth2-selected-state.fm3ocKNz` 保存三份结果；B8 具备拟实际拓扑 [-1,0,1,0] 的回执 SHA `0f9b60eaeca13deb78b7d0df8bf1ec7f05006717b15fc39ac87dc2d4735b2f5b`、B32 `3d54e84f6558cef2d1078f749ccc9e3d3a81f92ecbc0f738f3fcf54a8a31c1ad`。原生 MTP2 两级主链保留，旁支只有匹配实际根采样才选。实测同轨迹拒绝主节点次数给出 V4 BS32 满批上界 +0.1367% token（`v030-twig-real-score-budget-replay.q8pZc4z7/TWIG_K2_PRIMARY_REJECT_BOUNDS.json`）。四节点 B1 全层和 40 核分片诊断 `dispatch-Twig-four-node-A2-stripe-and-true-C1.fAf1qULk` 等前案。

GSM8K、MMLU 原生 MTP2 与 V4 实际 C1 发布闭合正常 EOS 小样本配对。GSM8K 原生与候选各 2/2，损失 0 pp、相对 0%。MMLU 著录两题各 0/2，双方四个响应均未满足冻结的首行 A–D 格式规则，绝对差 0 pp、相对比例无定义。两卷证据 `dispatch-Bole-C1-GSM8K-MMLU-clean-host-shadow-and-active.4OQVM5MG/SMOKE.json` SHA `5646f6ac5aa9e47da4b7af6e46788afbb3b0a769ba0a7dce7335f88d3ae1e392`。保留冻结评分语义，此样本不签署 full。

当前实际 C1 K2 released-worker 核对采样后私有 ACL Graph 提交 `dispatch-Twig-native-C1-A2-selected-commit-observer.jSMHInla`。四卡引擎调度独占。原生 K3 待结束通知回归 `dispatch-native-K3-adaptive-after-stock-lifecycle-flush.c4hCXBB8` 后接同输入原生分层 GDN、FA 事件计量 `dispatch-native-MTP2-full-layer-stock-GDN-FA-actual-budget.83LTC4vD`。物理 5 的页式 FIA/LSE 无复制路径首次 ABI/控制失败，保留 `dispatch-Twig-paged-prefix-LSE-B1-A2-phys5.zf3FRDeR` 与实际回执，后续按首错判定。

物理 2 的 BOLE 双 ACL Graph 组件在 B8 实测通过。三个迭代改动树拓扑、已选节点和不同前态槽位。校验因子、已选提交、原四项 FP64 以及未动原状态和未选目的地都通过。该形状的选中状态暂存 6,291,456 字节，相对三分支 18,874,368 字节，组件重放与 eager 配对中位 0.80262、0.85423 毫秒。证据 `twig-selected-path-aclgraph.physical-2.RnLpYGr9/TWIG_SPLIT_GRAPH.json` SHA `94c9cf85b68fedcf4277b1f6927069f4909495ad23a06922700021bb7e409470`。整模单层 released-worker 原生时序观察 `dispatch-Twig-native-C1-A2-selected-commit-observer.jSMHInla`，真实全层选中提交 owner `dispatch-Twig-factor-selected-path-C1-true-tree-dual160-retry.d6Nw0V3x` 执行中。首次全层入口缺精度证据的相对路径，保留首次失败，已恢复同字节历史 FIA 源文件。

真树三节点根加两个兄弟可验证机制，每步最多两枚目标输出。实际原生 MTP2 平均输出约为 2.71 枚（正常候选长度分母来自同配置真实引擎）。生产版本扩大到至少深两层同时保留一个旁支，避免以少接受 token 换取表面核耗时。新四节点 AscendC 精确库 `v030-twig-tree4-depth2-f65.QQZkRl4s` 已离线重建，依次核对独立 FP64 与错父节点控制。物理 2/3/4 的 B1/B8/B32 单卡由 MAIN 等待当前 TP4 出清后并行 `dispatch-Twig-four-node-depth2-selected-state.fm3ocKNz`，未扩大实际整模调度的树宽。

四条实测原始 SSE 臂做等输入逐 token 关联。V4 配对 32 条测量序列完整相同 2 条，而两次相同配置的原生 MTP2 完整相同 3 条，首次差异的中位零基位置分别 496.5 与 496。四个臂均有 34 条完整 SSE。当前观测同时包含原生自身尾部变动，七门连续写回复核与跨请求长程逐 token 对照都须保留。证据 `v030-v3-v4-cross-arm-output-divergence.1KcnXf1e/INDEPENDENT.json` SHA `28e3fe040adff2ec43dba9030d38648bd14cb9d1f5392cc7283cff9acf2d10d9`。

自适应窄批 K3 第 712 步准入选中 3 请求但旧原生结束通知仍待交给 worker，改调度输出后原校验抛错，31 条流完整，3 条尾批在 484、465、499 token 中止，无 K3 worker 下发。新入口 `v030-native-k3-adaptive-lifecycle-gate.mgjiol8O` CPU 验证先用原生 K2 交付结束/抢占，再按原条件准入。质量入口首轮在 Python 包装器中继承错误 PYTHONHOME，已核验四个原入口从干净宿主启动后进入同镜像 3.12，GSM8K、MMLU 原生影子和后继验证排队 `dispatch-Bole-C1-GSM8K-MMLU-clean-host-shadow-and-active.4OQVM5MG`。仍等待真实分数。

K2 V4 影子、连续发布和配对已闭环。影子逐项通过原七项判据，16 个实际 rank 帧节省 79.38 MB 重复传输，融合精确回退中位 82.71 ms。连续发布 20,608 个实际判据值、三份写回状态和 34 条 SSE 通过。回执 `dispatch-K2-V4-full-live-compact-publication.jFOndD3w/INDEPENDENT.json` SHA `c2e3876c2635995b23cfffa240365fe4c43bf2ed4bc018694b18adbb65b939c2`。

K2 V4 与相同配置的原生 MTP2 在 Qwen3.8-27B BF16、vLLM/Ascend 0.30.0、TP4 物理 2–5、32K/512/BS32 下配对。吞吐 108.0068→100.6274 token/s（−6.83%），TTFT 52.8511→52.9942 s（+0.27%），TPOT 148.8862→168.2820 ms（+13.03%），E2E 128.9321→138.9865 s（+7.80%）。`dispatch-K2-V4-compact-matched-real-diagnostic.estYoqbH/INDEPENDENT.json` SHA `9ec7543ce0bf6142db91f98faf7c4f007d42de2dc42c8721fc94af3422792444`。限定首层满批链式替换诊断，仍有净退化。按冻结原生轨迹，该范围内即使 23 个可接管步整步归零，相对同配置 MTP1 的理想吞吐增益也只有 9.68%。工件 `v030-twig-accepted-state-aclgraph-component.7rMBYhdc/V4_OPPORTUNITY_AND_TWIG_PORT.json` SHA `46433d1b1b7a2f8ac89ed5acd82d61022a6abd1ea273eca467ddadc7b1f7b03d`。

BOLE 论文修订版更名 Twig（https://arxiv.org/abs/2608.01651v2）。恢复此前 v6 同父分支的真 C1 全层通过证据，双 160 共 320 个在 HTTP 上与原生一致的 tokens，30,336 个实际 GDN 调用由候选完成。新增 `v030-twig-c1-selected-path.tT5Rz1B8`，候选前向只向写回事务保留因子，原有全节点 FP64 校验在固定阶段逐份临时运行，实际提交在采样后仅物化根与选中子节点。掩码 CPU 和源审计通过，排队 `dispatch-Twig-factor-selected-path-C1-true-tree-dual160.qMjLGtu1`。同一 F65 设备 ABI 的验证/提交双 ACL Graph 单卡探针已封存并排队 `dispatch-Twig-factor-accepted-path-ACLGraph-single.8iLkng4J`，用动态父拓扑、已选节点和槽位变化比较 eager 与重放。此阶段保留原数值门槛，性能待实际 NPU 及整模型配对。

原生自适应窄批 K3 同模型在 `dispatch-native-K3-actual-adaptive-narrow-cohort-strict.lduZPdSS`，原固定 prompt 角色在尾批激活前已结束，保留失败。下一条真实质量探针 `dispatch-K2-C1-actual-GSM8K-stock-quality-shadow.VxPeIotJ` 的两题保持正常 EOS 与 2048 上限。调度队列保持物理 2–5 单次 TP4 所有权并在 TP4 清理后让单卡探针进入。授权截至 2026-12-04 13:19:27Z。

K2 V3 同配置真机诊断配对复核完成。两臂分别 34 条完整 SSE，原生 MTP2 与 BOLE V3 吞吐 102.5371→97.1817 token/s，TTFT 53.0315→52.9867 s，TPOT 154.2395→174.6667 ms，平均 E2E 131.8480→142.2415 s。变化 −5.22%、−0.08%、+13.24%、+7.88%。V3 候选满批步中位约 509 ms，较上一版约 812 ms 下降，使用各自配对轨迹。新独立 `v030-k2-v3-actual-pair-reader-recovery.aajqfwOj/INDEPENDENT.json`，SHA `4ac332b8c98fff6f2ea7e3678377af1c803c0aaef6ebbd9ddb1e7168e99522fe`。首次读取在镜像解释器中执行了另一个按协议自启动同镜像解释器的读取器，外层恢复宿主 Python 后实际两臂证据完全通过；保持首次失败结果。

窄批原生 K3 实测独立复核通过。原生 qwidth=4 接受 4 后，同主槽恢复 qwidth=3，四 rank 各 96 个精确卷积和时序状态平面，3 额外页释放，34 原始响应和 23 个实际满批 K2 步完整。证据 `qwen38-v030-native-k3-fixed-narrow-live-proof.c5pm0O4Z/model-run/NATIVE_FIXED_K3_RESULT.json`，SHA `c27e232233f1dbc7a5a108437cb8d0bede3a11f292942d90cd4fa6ea5db665e1`。实际测量期窄批两到三请求后续 owner `dispatch-native-K3-actual-measured-narrow-cohort.ymdX6v68`。当前证据用于正确性。

CPU 融合 FP64 回退 V4 的实际真帧影子已入队 `dispatch-K2-V4-fused-bounded-direct-real-stock-shadow.VIdp0SZd`。仍要求原七项判据逐项一致和原生一次写入。绑定已实卡逐位通过的 46 ms 证书，并复用主机头部 q/k/beta，整模独立时间等待新 owner。

K2 V3 真实连续发布通过，同 0.95/4096 入口、自然满批 27 步。每 rank 候选写回 2,325 个 token 行，原生子集 267 个；24,192 个实际 rank gate 值、三份终态、保持原生的 sampler 和 34 条完整 SSE 均由实际回执复核。首版独立读回在宿主 Python 3.11 中序列化 AST，偏离了 worker Python 3.12.16 的 AST 形式。保留首版 FAIL，使用目标镜像解释器从同一原件复核通过。新回执 `v030-k2-compact-v3-active-reader-recovery.2Ffub42l/INDEPENDENT.json`，SHA `045679e32508224e2c187711d5e4c8cda93c03c77adb4b0ae7ed3efa3f13758b`。

V3 的 52 ms 设备校验、提前 BF16 精确判定和私有小前态在 `v030-k2-compact-v3-timed-pair-v2.nKhJ4RlH` 进入相同输入和原生 MTP2 配对诊断。计时端沿用原紧凑计量，只在候选子进程设置并消耗真实 V3 验证回执，沿用原生入口与 profiler 关闭条件。完整配对取得后再报告损益。当前实卡单因素 46 ms 版与量纲变化分开保留。

固定窄批原生 K3 实机 owner `dispatch-native-K3-fixed-live-narrow-lease-proof.ubez79h5`。已观测同主槽正式验证四位置并实际接受 4，三组额外页留存至下一步，K2 三位置继续且归一化接受计数从 1 起，四 rank 归还确认。全 34 条流与真实满批 K2 回执闭合后才定性。

K2 紧凑 V3 的真实整模影子通过。自然 32×96 四步、16 个 rank 帧、3,584 项掩码与原判据全同，原生唯一写入，34 条流结束。提前以原生 BF16 与供体舍入区间判定，使独立 FP64 坐标从 228,563 个降至 51,953 个，减少 77.27%。精确回退中位 126.82 ms，组合设备校验中位 52.64 ms。独立 `dispatch-K2-combined-early-BF16-real-stock-shadow.lK7DZahd/INDEPENDENT.json`，SHA `8cd67c759b2450c9c1f68d49a2390036166ecba7d9d224b0eeb188dc4bb7f1ab`。真实 V3 连续发布资格 `dispatch-K2-V3-full-live-compact-publication.1Sctr8j6`。

合并 40 核分配和逐头准备后的设备内核在同卡 B32 诊断 71.56→52.50 ms。扩大 UB 范数没有收益。另行复用原生逐头区间 52.08→45.97 ms，逐位门槛及五组同卡配对通过。V3 当前整模被绑定到已完成真实影子的 52 ms 版，46 ms 版另需真实输入证据再启用。

K1 V4 实机影子保持原判定，16 个稀疏调用共返回 5,753 行备选终态，零稠密物化。原生镜像使用 33 个私有槽，未复制整块带页间隔的活跃状态。回执 `dispatch-K1-private-mirror-compact-live-v4.EoIXaGYI/INDEPENDENT.json`，SHA `f091a6f88cdf97f5a7d8e29c12303d0d7a209f9cc394f27469455f612d63ce00`。两次不同实机影子的原紧凑组件中位 203.10 ms 与新 211.39 ms，独立备选终态每帧中位 2.35→1.05 ms，费用和整模验收分开。

原生 K3 实机只读接入对齐 34 路 SSE、13,968 个 rank 采样关联、23 个 32×96 K2 步。测量中有 1,768 个窄批次请求行满足结构资格，实际 K3 草稿与状态写入均为 0。回执 `qwen38-v030-native-k3-structural-eligibility-live.Q3lrmDeD/model-run/K3_ELIGIBILITY_SHADOW.json`，SHA `b4fef29b3eef9e94377d7c30128ce4effcc5f4966dcbfe568a80e2e3d3790ae5`。K3 正确路线用附加页租约与归一化收尾保持实际原生 K2 满批约束。

首轮真模型 K2 紧凑七门影子在自然 32×96 帧失败。代码对发布版分页状态调用整缓存 contiguous，分配 726 MiB，实际最少仅余约 416 MiB。原生一步路径按策略完成并关闭真实流。新 V2 只复用本帧真实 32 前态，镜像使用正本地槽，候选终态使用已校验的零基本地槽，精确回退每次最多 4,096 行。新的真实验证 `dispatch-K2-private-compact-seven-live-v2.mKUKwlTb`。K1 稀疏终态 v2 在真实 16 帧逐项过线，全部因分页视图检查回退到原生稠密，证据 `dispatch-K1-sparse-alternate-real-shadow-reordered.4y6FO3aZ/INDEPENDENT.json`。V4 用同一已加入的 33 槽做原生镜像，物理 4 的 224 行实机对照全部逐位一致，整模 `dispatch-K1-private-mirror-compact-live-v4.EoIXaGYI`。

分核固定浮点顺序的单卡 B32 诊断中位 110.48→71.19 ms，逐头预计算 111.48→81.00 ms，BF16 预取 108.78→110.43 ms。全部原 trace 数值及边界判定逐位不变。独立 `v030-f65-k2-compact-seven-ab-results-independent-v2.XYcpKmbs/INDEPENDENT.json`，SHA `f098a7af19bd55c9a50fb202f5b5dadfe2e12400a4fc99464910e503c0bc3c10`。保留前两项合并，配对仍取同一物理卡及同一逐头输入，对照 40 核分配版本。物理 2/3/4/5 的三组 A2 与原生 K3 状态复制生命周期有 22 秒实际重合，四作业均 0。

stock MTP2 的 .95/6400 有 70 个真满批步和 1 次抢占。保持 6400 和其余相同参数、显存利用率 .955 后实测 13.66 GiB KV，34 流，86 个满批步，零抢占。相对历史 .95/4096 诊断吞吐 +6.29%、TTFT −4.64%、TPOT +3.71%、E2E +0.28%。收尾 `qwen38-v030-native-mtp2-0955-6400-headroom.oTnpRotC/model-run/NATIVE_RAW_ARM_RESULT.json`，SHA `0d8dd386fa78ef5fa28349a511b4cade9bb690791f7ec1763df36853596f3295`。该改动属于原生配置对照。原生 K3 物理 4 的 FP32/BF16 原位与迁移复制通过 `qwen38-v030-native-k3-copy-real-physical4.physical-4.YQ7fKZOB/DEVICE_CONTROL.json`，在实际整模改变缓存槽之前仍需接入归还回执及当前有效验证宽度。

K2 快版真实连续接管通过。23 个满批步每 rank 由候选写回 1,980 行，原生回退 228 行。写回读验及真实采样到 SSE 对应均通过，34 路完整。独立 `dispatch-K2-faster-real-active-qualification.GjEmHjUB/INDEPENDENT.json`，SHA `0c6b3867a80c5b39206c92cd8125176bbc9eba4d5d01fdcaf9da90cb4ad4a3a4`。

K2 快版同配置原生 MTP2 配对实际完成。两臂 34 路原始 SSE、23 个真 32×96 帧、零抢占。候选定时入口每 rank 使用新实现写回 1,926 行，原生回退 282 行。吞吐 105.8847→93.2724 token/s，TTFT 53.072→52.893 s，TPOT 153.486→189.571 ms，平均 E2E 131.503→149.764 s。纯满批中位 212.01→812.01 ms，整模原始测量窗差 20.923 s。独立 `dispatch-K2-faster-diagnostic-pair.z7BMygSk/INDEPENDENT.json`，SHA `239e890c06e40f61a8b0834a83e622189d2b36cc0a5a217a3ee1842fb8c804d2`。七门槛保持，超过原生的性能验收尚未通过。

物理 4 的合成真实设备对照通过 K2 一次扫描的紧凑七判据。原 F65 taps 与三处精准终态逐位一致，原生宽度三证据绑定，注入输出错误拒绝。单卡 BS32 组件中位 111.428 ms。证据 `qwen38-v030-bole-k2-fused-compact-seven-real.physical-4.EpBXLjxb/F65_K2_COMPACT_SEVEN.json`，SHA `42c8ebdc3cf9b055317d7f1c440a944b7cb43454deaf12e3e086da1c64910139`。以真实帧检验精确回退并拆开设备扫描耗时，再进入实际接管。

K1 稀疏备选态和 6400 原生充填预算已重排至 `dispatch-K1-sparse-alternate-real-shadow-reordered.4y6FO3aZ` 与 `dispatch-native-mtp2-6400-ttft-control-reordered.WnphSEMI`。旧 waiting spool 含 `SUPERSEDED_BY_SHORT_K2_PROBE`，曾在设备准入前退出。仅新 spool 追踪实际运行。

K2 联合守卫在真实首层自然 BS32 上复核 16 个 rank 帧。节点主序保留四项 FP64 及五项原生参考中间量的全部字节，四次批量 D2H 复算 2,048 个候选判据不变，稀疏状态回传复算 1,536 个原生判据不变。边界 FP32 状态字节 250,255,872→8,273,920，原生三道判据观测中位 333.652→278.189 ms，原生回写，34 路完整。独立 `dispatch-K2-bundled-exact-proof-shadow.eqq2cRtc/INDEPENDENT.json`，SHA `7db7802876dab0131575e65d4f8ff65a7df8ebacea07c6fc7638cd9234d16372`。快版接管及随后诊断分别由 `dispatch-K2-faster-real-active-qualification.GjEmHjUB` 和 `dispatch-K2-faster-diagnostic-pair.z7BMygSk` 耐久日志驱动。

原生按阶段调度 V3 在 2–5 卡闭合 34 条实际流，逐请求复核混合 K1、纯解码 K2 及后续真实验证前缀，无抢占，纯 32×96 观察 71 步。回执 `dispatch-native-mtp-phase-awareness-v3.wx7Monfv/INDEPENDENT.json`，SHA `4bcf8532a8dc8252483eca8279c0261c365720edade33491b08447bcdf3f2832`。二者入口及队列独立，配对效益另以同栈、同模型和同输入核算。

K1 联合紧凑校验在 4 个实际满批步读回 3,584 个判据无差异且 34 条流闭合。原生完成实际状态写回。真实帧仍需完整备选状态，实卡单卡稀疏终态在所有对照逐位一致，1,024 行由 1.895→0.444 ms，5,809 行由 1.907→1.946 ms。阈值 1,024 以下的真实接入独立排队 `dispatch-K1-sparse-alternate-real-shadow.yg388xDZ`。K2 宽度 25/31 的原生稀疏镜像在物理 3 单卡的合成参考通过，扩大真实整模范围仍先完成热路径修复。

K2 首层连续接管配对在物理 2–5 完成。两臂各 34 个完整 SSE，23 个真 32×96 帧相同。候选实际写回 1,956 行，252 行原生回退，21 步两种路由并存。相同 0.95/4096 原生 MTP2 与 BOLE K2 的吞吐 107.6413→94.1150 token/s，TTFT 52.942→53.027 s，TPOT 150.615→190.789 ms，平均 E2E 129.906→150.520 s。满批纯解码中位 218.64→936.33 ms，23 步累计差 19.191 s，原始测量窗总差 21.876 s。两臂原件和独立结果见 `dispatch-K2-pair-exclusive.MYQz5ZKm/INDEPENDENT.json`，SHA `0b4eac86253aedde00cb4978a575b774dc4a09a4e6f1333b37d215637e7b1d0f`。当前先降门槛计算和搬运开销，幅宽扩展挂在已验收的快路径后。

两轮原生 MTP2 每请求 512 token 完全一致 1/32，与同轮 BOLE K2 配对完全一致 4/32。最早分歧都在第 18 个 token，原生重复的前缀中位 496，同轮配对中位 495。此对照用于理解实际轨迹变化，逐帧数值与文本任务保持各自原验收。独立 `v030-native-mtp2-cross-run-drift-independent.tc6XcHCT/INDEPENDENT.json`。

原生 K3 实测第三位置接收 3,682 个 token，按真实提出第三草稿的机会估计接收率 72.81%–73.24%。纯解码峰值 28，未出现 32×128。相同上限和输入下，调低原生保留槽的 CPU 精确对照会跨请求写状态或遗漏被接收的终态。两份独立回执 `v030-native-mtp3-actual-independent-v2.fpKt2jtj/INDEPENDENT.json` 和 `v030-k3-reserve-alias-cpu.dx5Uf6ZR/CPU_COUNTEREXAMPLE.json`。原生按阶段调度 V2 在真实服务启动时发现发布包装器，V3 已核对发布的 BalanceScheduler 和上游 Scheduler，先核实实际 K1 混合、K2 纯解码及草稿前缀承接。

BOLE K1 复用版两臂各完成全量 SSE 且原生 owner 均退出 0。外层打印收尾时旧网关管道断开，原始原件保留。CPU 独立重放只从原件重建索引，回执 `v030-bole-stock-reuse-timing-recovered-independent.R5Uo77JI/INDEPENDENT.json`。吞吐同轮原生 107.9333 与候选 66.6963 token/s，候选相对之前 71.3400 的历史结果回退。真实精确复算均值由 472 增至 5,681 坐标。该变体完成原数值资格，性能拒绝，优先使用此前节点主序候选当后续 K1 对照。设备侧三项原生判据在 A2 合成 B32 逐位重现，紧凑路径仅回传 561,152 字节前态，第一个真实模型接入实验仍需全七项判定。

网关重连后，新的主调度 wrapper 把日志写到目标机唯一 dispatch 目录。根据 boot ID、原进程启动时刻和现有 owner 核实运行，保留已经封存的设备及 HTTP 结果。K2 真实接管通过前置判据后实际开始 `qwen38-v030-bole-real-k2-continuous-first-layer-recovered.vv7xDo0o`，路径见 `dispatch-K2-active-recovery.VUWi1jgr`。实际独立通过才启动同深度性能诊断。后继原生 K3 机会验证保留相同 32 路冻结负载和 0.95/4096 预算，独立记录第三位置的接受率和真实 batch。

原生 MTP 深度对照 `0424` 在相同 0.95/4096、TP4、32K/512/BS32 仅切换 K1→K2，吞吐 99.8341→106.1374 token/s，TTFT +2.48%、TPOT −16.70%、E2E −9.76%。K2 在当前首层入口可触达的 23 个纯 32×96 帧合计 4.7317 秒，达到相对 K1 +10% 仍需 5.1730 秒。固定轨迹的理想上界为 +9.68%，扩大有效覆盖或改变实际接受深度再评估机会。回执 `v030-bole-k2-current-scope-opportunity.tzb5of18/OPPORTUNITY.json`。两种原生深度另行归因。原生按总批宽设置动态 K，宽度 32 同时出现纯步和混合步。可选的按阶段原生调度实现保持全局缓存预留，CPU 已通过，实卡收益待测。

K2 的首层原生影子 `03f4` 开始覆盖真实宽度 96 的同配置执行。四个自然步四 rank 一致通过 27/30/29/28 路，四项 FP64 和原生 FP32 状态均通过，拒绝位于两项 BF16 门槛。实际宽度三原生缩批 `03fb` 通过 21 个逐位对照。独立预测回执 `0428` 重开同样的原始 SSE 和 16 份 rank 帧，全部 1,536 个原生判定一致。实际连续接管资格 `0439` 已排队，连续接管后的同深度配对 `0460` 仅在独立证明通过后准入。

K1 中间量复用的实际 185 个纯步通过 `03fa`，2,960 个原 FP64 张量、94,720 个候选判定及 71,040 个原生判定逐项一致。真实富证据报告 `0456` 中，精确复算坐标均值由约 472 增至 5,681，最高 rank 的中位数从约 525 增至 12,624。注意原模型输入下的误差区间宽度对回退开销的影响。同配置计时 `040a` 与复核 `0441` 运行中。

DeltaLog 的 B16 间歇状态故障已在物理 2 根因对照 `03c8` 复现。旧版在延迟读回及逐步读回两种运行中均出现新追加 K 行的原始 BF16 字节损坏。已跟踪的修复给 K 日志写回使用独立 VECOUT 队列，输入字节与返回 ABI 不变。修复版两个 B16 副本各 160 步均无 K 损坏，FP32 状态全部通过。独立回执 `03ec`，SHA `396f285231f2a3ed3ec49012c1d0ec39eb9353f4d05402f53c4d3d2ba2c2bf7f`，同一目标镜像 CANN 构建 DSO SHA `ffafe081e0bb5fd552c1de73377d4a385d002d2efbbb1cee6b7c61799198e681`。原 BF16 输出阈值与旧 N16 失败继续保留。本回执覆盖模型派生输入的单卡状态和日志，整模资格及性能待验证。

BOLE 采用实际部署、资格和同配置配对的历史 HYPIC 验证经验。新路线先量真实候选机会。第一层纯 K1 的 185 步内，首草稿接收 5,842/5,920，第二候选只有 48 个额外 token 机会，固定轨迹理想增量 0.408%。证据 `v030-bole-real-sibling-coverage-audit.VNVcQqXd/TREE_COVERAGE.json`。改顺序和减少复制的新节点主序 FP64 参考在实际 TP4 测了 185 步、2,960 个原 FP64 完整张量逐位一致，独立 `0324`。配对 `0326` 与复核 `0397` 显示吞吐 110.0222→71.3400 token/s，TTFT 49.2682→49.3729 秒、TPOT 179.3000→334.7577 毫秒、E2E 140.8908→220.4344 秒。相对上一修复版历史观测，吞吐 +10.12%、TPOT −11.06%、E2E −8.79%。首层 K1 单组描述测试未达到原生净收益目标，纯步贡献 96.86% 的额外整批耗时。

一组短单卡并行实测分别绑定物理 2/3/4/5，四个作业生命周期实际重叠 12 秒且均退出 0。TP4 优先及限长回填源码见 `yyp-device-admission`，本地提交 `f25fe2e`，七项离线验证通过。三位置 F65 在实际 A2 的 32 组混合前驱上有 28 组七项全部通过，原生缩批复核 K2 组件实际通过。紧凑判定在实际 A2 混合合成 B32 只需 16 个 U 坐标的精细复核，候选阶段实测约 38 毫秒，原整请求回退约 144 毫秒，验收仍需真实模型与后三项原生判据。

原生 MTP2 在 `.94/8064` 和 `.94/4096` 无纯 32×96 帧。`.95/4096` 的 `03bc` 有 23 帧，32 路测量和 2 路预热完整结束，实际无抢占，仍使用冻结输入。该值仅供 BOLE K2 影子入口准入，原生对照和接管证据分开。下一批为原生三位置链影子 `03cc` 和 K1 独立原生判据的中间量复用 `03ce`。

DeltaLog B1/B16 原输入各 160 步的首轮 `0303` 保留 B16 状态失败。A/B/A 进一步观察到旧版重复 159/160 步状态失败，VECOUT 版本 160/160 步过状态门槛，首次稳定旧版逐行相同。独立 `03cb` 将间歇故障与当前未直接观察的 K 日志分开。B1 的 45 步和 B16 的 122 步在原 BF16 约束下仍不可过线，额外 K 日志因果验证已由 MAIN 排队为 `03c8`。详见新实验记录。

BOLE 热路径修复已接入 vLLM-Ascend 0.30.0 的实际 monkeypatch。共享两路校验的前态快照，合并 FP64 判定和原生回退判定的整张量扫描。实际模型资格 `0242` 和独立复核 `026a` 完成 185 个连续纯 BS32 解码步，四 rank 的 94,720 个新旧 FP64 判定逐项一致，三项原生准入判定和两槽写回继续沿用原门槛，32 路测量请求各完整输出 512 token。每 rank 的候选实际绕过原生 GDN 共 11,044 个 token 行，另有 796 个 token 行回退。资格复核 `v030-c32-v6-continuous-fused-hybrid-active-actual-independent.B8XQ31ks/INDEPENDENT.json`。

新一组 AB `026f` 使用 Qwen3.8-27B BF16、TP4 物理 2–5、32,768 输入、512 输出、BS32、MTP1，两个模型服务均退出 0。原生和修复版分别为 106.8242 与 64.7859 token/s，TTFT 49.3130 与 49.3454 秒，TPOT 182.3862 与 376.3765 毫秒，单请求平均 E2E 142.5125 与 241.6739 秒。修复版相对前四轮旧 BOLE 均值吞吐 +38.72%、TPOT −34.24%、E2E −29.30%。相比当前原生，吞吐 −39.35%、TTFT +0.066%、TPOT +106.36%、E2E +69.58%，未达到目标。两臂 24/32 个完整 token 序列跨进程一致，实际路由和 SSE 证据在各自臂内通过。范围为首层纯 K1，本轮单组诊断及旧版历史比较。首轮独立读回 `0275` 使用正式计时参数格式，修复读回器后 `0287` 复核同一批原封存流，保留原始失败。复核和比较分别见 `v030-bole-repair-final-independent.F9bD6UWs/INDEPENDENT.json` 和同目录 `REPAIR_RESULT.json`。计时修复在目标机保留，服务继续使用原生 MTP1。

单卡 `027d` 中，A2 分块判定在合成 BS32 上复现 49,152 行结果字节，整批耗时约 419 毫秒，前一实现约 513 毫秒。单卡 `027e` 用合成 BS32 对照发现，原生 MTP1 递推 0.227 毫秒，F65 验证 1.437 毫秒，含三次状态提交 6.833 毫秒。后继在短程先量递推、证明、提交的总成本，达到门槛再启动 TP4。两项单卡与 TP4 均已正常退出，实际查询物理 NPU 2–5 无运行进程。

连续 V6 正式配对 `01a9` 四组 AB、BA、AB、BA 全部完成，实际八个服务均退出 0。Qwen3.8-27B BF16，vLLM/vLLM-Ascend 0.30.0，TP4 物理 2–5，32,768 输入、512 输出、BS32、profiling 关闭，原生 MTP1 与首层持续替换用相同通用配置。四组配对变化的几何平均为吞吐 −56.6222%、TTFT +0.1770%、TPOT +211.0098%、单请求 E2E +138.4767%。四组原生和候选均值分别为 107.5767→46.7028 output token/s、49.2670→49.3542 秒、183.7913→572.3339 毫秒、143.1846→341.8171 秒。吞吐增幅及两项时延降幅均未达到 10%。独立 SSE 复核 `v030-c32-v6-final-formal-results.l11tZN4b/INDEPENDENT.json`，SHA `7e7fbd8d90165bece0014758768d8b06e1c9399ec2c6c490cc257ae8bdaaf953`。聚合 `SUMMARY.json`，SHA `f385dff5b8e4ec2c623721163f4556027a026e27e02feedcbb1c53aa1731a41c`。

四组纯 32 请求 / 64 token 步累计额外耗时 182.29–214.54 秒，整批 SSE 增量 185.25–213.95 秒。第一组纯步累计 42.406→256.942 秒。源代码在每 rank 每个活跃步将一份前态、三个终态及原生门控的第二份前态以 FP32 传至主机，约 120 MiB，再做 FP64 判定。热路径复核 `v030-c32-v6-final-formal-results.l11tZN4b/PURE_STEPS.json`，SHA `1c3453c0c3d5b61f403303b36f025752d4c6e9b8edcda6f774ad6137f0fb0725`。正式模式已关闭逐步诊断写盘，仍保留全部实际准入与事务检查。跨新进程的 token 一致性另按原生自对照背景解释。

后继设备内判定的原始 A2 中间值采集已实卡通过 `01fa`。C1 两种槽位和 B32 的原 F65 verify/三终态输出逐位相同，两块 V tile 的中间值一致，48 个实际设备行的独立 FP64 原四项均由区间参考覆盖。采证库 SHA `1704914883963af8f173c60d269daf5bd54ad248c44a29fd253587cdaccbc133`，单卡回执 `v030-f65-a2-tap-real-arithmetic.physical-2.635LLmFw/F65_TAPS.json`，SHA `3870eb9ae88b90c4b4ee5764cc51d9d768786245d50920e3ef8f9173b2c121d3`。设备侧完整七项判定、全层 BS32 和新性能结果待接续。前态快照共享及混合区间优化为独立 CPU 原型。当前物理 2–5 均显示无运行进程。

TP4 V6 首层 BS32 真接管 `0164` 已退出 0 并释放物理 2–5。独立复核确认实际 185 个连续 32 请求 / 64 token 的纯 MTP1 解码步。每 rank 的 11,028 个候选 token 行跳过原生 GDN 递推，占 93.14%。812 个回退 token 行使用原生缩批。175 步实测混合回退，10 步原生递推零调用。七项原门槛、各 rank 实际投票、候选两槽逐位写回、回退实际参数，以及 34 路完整 SSE 和采样偏移均通过。独立回执 `v030-c32-v6-continuous-active-actual-independent.xzkxr6lg/INDEPENDENT.json`，SHA `95cff32dfa823d3449f16b6ae0656bb226c9b21a783229f4ccdb0e4c79197741`。准入 `QUALIFICATION.json`，SHA `515349458a1b9f4866ac6820b7907afc4e5fbe81a6bd2abee408a9e13ba60de5`。该 B32 证据限于首层纯 K1。全 48 层 GDN 的真接管证据见此前 C1 V6。

修复后的三项全行原生门控预演独立通过 `015a`。真实四帧 × 四 rank × 32 请求 × 三项判定全部一致，四个自然步有 30、31、30、32 个可接管请求。32 路冻结长程完整结束。回执 `v030-c32-stock-gate-masks-v2-actual-independent.VOHgpTwk/INDEPENDENT.json`，SHA `53b6607e9497e6d32291eb02028aa7b60dc4e5e5cc0e9687fea3a70a535ad96c`。

新鲜连续 V6 与同版本原生 MTP1 正式配对 `01a9` 已启动。根目录 `qwen38-v030-v6-actual-mtp1-ab-20261203T141018Z-722906`，四组顺序 AB、BA、AB、BA。两臂共用 OMP/MKL 8 线程。独立 CPU 控制中原算术 2/4/8/12 线程结果逐位一致，8 线程的区间计算中位数为 347 ms，2 线程为 671 ms。CPU 回执 `v030-native-bound-cpu-thread-study.pDNSg5bQ/CPU_THREADS.json`，SHA `9b6db4123e296d27f99ed1ba4e4a6263c1dcc883f8af88a5b93018e89f0d5ad3`。资格与正式共享同一接管源、七项判定和事务，计时关闭逐步诊断写盘，保留实际按请求计数。四卡由 MAIN 串行独占。终态先核八个 owner 与独立 raw SSE，再报告吞吐、TTFT、TPOT、E2E 的配对变化。

SGLang 的 BOLE 论文初版报告 NVIDIA A100 和 GB10 上的端到端集成。修订版将方案改名 Twig，保留并行树递推、接受路径状态重建和整批验证预算。论文引用的 SGLang v0.5.12 给出框架来源，作者补丁和提交仍待核实。[BOLE 实验](https://arxiv.org/html/2608.01651v1#S6) · [Twig 修订版](https://arxiv.org/html/2608.01651v2)

首层四卡稀疏原生镜像在四个自然 BS32 步、16 份 rank 帧中覆盖 7 个原门槛失败坐标及 48 个通过控制。110 个 BF16 输出和 14,080 个 FP32 状态值逐位匹配原生。独立回执 `v030-c32-sparse-observed-mirror-independent.HyUfXsiY/INDEPENDENT.json`，SHA `a5d9f05f4bd1a211364d8bd60d8cd787f90dc30743a9344f18a49cc640f137fb`。物理 2 上另对比原生整批与 21 组缩批，所有选择输出、两槽写回和未选槽均逐位一致。回执 `v030-stock-subset-b32-native-bitwise.physical-2.I4I6g1Th/NATIVE_SUBSET.json`，SHA `c44cc0766232f8f3e0dc4270a946c7094d1dc8fe2c0fcd517a51c81e9f83c668`。

完整逐请求三项原生门控预演 `00d7` 在首次真 BS32 调用时因私有镜像要求连续布局而中止，零数值判定完成。保留独立失败 `v030-c32-stock-gate-masks-actual-negative.ishDBBYm/INDEPENDENT.json`，SHA `adeb1f2bc454357f64fe7de310a25c73dd79653f5396924293347bb66c2f2bf7`。后继按当前 accepted 位置复制真实前态至连续私有缓存并显式绑定坐标表。物理 2 的故障复现控制通过，三项逐请求判定匹配，错误前驱拒绝，925 个附加坐标使用实际设备稀疏复算。回执 `v030-stock-bound-compact-smoke-v2.physical-2.jyp9IJNT/COMPACT_SMOKE.json`，SHA `896b9d19a980a1c34f69cdc95a68157aa39b172de1efac928fee46260ae520f8`。TP4 实际模型重验 `0125`，目录 `qwen38-v030-bole-c32-stock-gate-masks-audit-v2.Dv0WiyGJ/model-run`。

同一冻结输入的四次原生 MTP1 原始 SSE 两两对照，仅 13–23/32 个请求的 512-token 序列逐位相同。旧 V3 与原生的对应范围为 17–22/32。回执 `v030-historical-mtp1-wire-drift-independent.XS56Tkoh/INDEPENDENT.json`，SHA `4559cc4ff1c52c3a6695936e33df70b6e0479a1ee489138a90433b92bed73a42`。跨进程逐 token 差异需要配对原生背景。各次实际采样到 SSE 的对应、候选原数值门槛和真实写回继续逐项验收。

12 月 3 日用户继续推进真正的 GDN 递推替换。V5 `0353` 的独立源码复核确认实际 C1 armed GDN 已走候选数学。后继 V6 `002c` 将该路径切至实际 B32 已使用的 F65 V6 设备算子，并在已安装原生递推入口增加正反调用计数。两条 32K → 160 的原始 SSE 均逐 token 对齐原生，四个 rank 各每请求 79 个树步骤、每步 48 层，总计 30,336 次候选 GDN 层实际执行和零次 armed 原生递推。两条请求均通过原 FP64/FA 判据、208 个写入位置/步/rank 和原生退休复核。独立回执 `v030-c1-v6-real-replacement-independent.rsWmN2Ew/INDEPENDENT.json`，SHA `5e9b510e7fb8a35b6e76a4293ece7ca0373ea6de50a460cf87b57b75bd39773d`。实际目录 `qwen38-v030-bole-c1-dual160-v6-replacement.syKyUKgB/`。该证据限于 C1。B32 仍需同配置原生数值等价或可信门控，实际持续接管后再对 v0.30 原生 MTP1 做吞吐、TTFT、TPOT、E2E 配对。

补做同配置 MTP1 增量归因 `0131`。四组新鲜配对按 AB、BA、AB、BA 串行，A 为原生 MTP1，B 为相同配置加现有 V3 首层防护。历史单次原生 MTP1 作为旁证。四组配对比的几何平均为吞吐 −1.918%、平均 TTFT +0.165%、TPOT +1.947%、单请求 E2E +1.330%，探索性 95% 区间均跨零。四组吞吐均下降，范围 −4.118% 至 −0.069%。TTFT、TPOT、E2E 的单组变化均有正有负。候选接管步仍执行原生 GDN，并增加候选计算、校验、投票和写回。四组首次真实纯 BS32 的接管步观察耗时增加 1.957 至 2.990 秒。独立回执 `v030-c32-mtp1-ab-actual-independent.siYW9Lag/INDEPENDENT.json`，SHA `ecd8e0f9d213969157b32186029aae0aab059daa0e8c14d49392a5a65b15da7a`。阶段回执 `qwen38-v030-mtp1-ab-phase-independent-actual.54VZo5GX/ALL_PAIRS.json`。最后一组退出 0，物理 2–5 均显示无运行进程。

正式验收执行号 `00aa` 已退出 0。一轮诊断与三轮正式配对均完成原始 SSE、实际 BS32、四 rank 接管和资源清理复核。实际 32K → 512、TP4、0.94 / 8,064、profiling 关闭。三轮相对于原生 AR 的吞吐分别 +25.3195%、+21.7589%、+20.3195%，平均 TPOT 分别 −31.7396%、−29.8711%、−28.5819%，平均 TTFT 分别 +6.5387%、+6.4764%、+6.6504%。吞吐和 TPOT 达到 10% 门槛，TTFT 未达标。正式回执 `qwen38-v030-c32-main-paired-series-dec03-mx78t40q/FORMAL_READBACK.json`，SHA `7e33ceac5248057081a0dae70f49d6370c1066bb794d146f893d7bfd924f8773`。独立回执 `v030-c32-matched-series-actual-independence.O35QxIZ7/INDEPENDENT.json`。

候选的正式激活覆盖每轮一次首层 GDN、三轮分别 31/32/29 个请求。同配置原生 MTP1 补测 `0100` 为 107.5461 output token/s、平均 TTFT 49.2846 秒、TPOT 178.7814 毫秒。三轮候选吞吐相对于该对照分别 −0.69%、−1.81%、−6.49%。独立消融回执 `qwen38-c32-native-mtp1-attribution-3-round-raw.AZ6hclVo/SUMMARY.json`，SHA `7118ac0efca7a72ef904a3527fcf81a1a41f020d195427985571560998948a4f`。各臂原生 SSE 已保留，跨轮输出有变化。最后一个自有进程组已退出，物理 2–5 均显示无运行进程。

0.94 显存比例及 8,064-token 预填充分块完成真实 C32。原生 MTP1 留下 187 个实际 32 请求 / 64 token 的纯解码步。独立复核保留旧 AR-only 检查的非零退出，并确认 32 个 32K → 512 请求完整。V6 的四 rank FP64 算术通过。首帧原生 BF16 两个 rank 各有一点超过一 ULP 口径，另有一个候选与原生对照点超限。见 `v030-c32-shadow-v5-recovered-review.N5bU3bRB/INDEPENDENT.json`。V3 对每个请求保留全部原判据，取得四 rank 一致通过才发布该行，其他行沿原生输出及状态。实机 V3 的一个首层 GDN 步有 32/32 个请求通过，四 rank 各发布 64 个槽，真实采样 token 均与原始 SSE 对应偏移一致，185 个实际 BS32，清理完成。独立回执与准入证据在 `v030-c32-active-row-v3-real-independent.jTsEwdEO/`。同参数的原生 AR raw 诊断为 85.7271 output token/s、平均 TTFT 46.2664 秒、TPOT 269.4408 毫秒，441 个实际 BS32 且零抢占。正式配对已用同一 raw SSE 定义启动，执行号 `00aa`，主入口回执目录 `qwen38-v030-c32-main-paired-series-dec03-mx78t40q/`。

2026-12-03 恢复 yyp 同一启动实例。AWMCP 重连后旧执行号 `0353` 的查询索引缺失，目标机原目录保留了退出码 0 和进程组清理回执。独立判定重新读取两路 SSE、真实 rank 回执和原生对照，确认两次 Qwen3.8 32K → 160 均逐 token 一致。每请求 79 个实际全层主候选步，合计 632 份 rank 帧，8 份原生退休回执和一次额外退休 barrier。独立回执 `v030-full-c1-v5-dual160-actual-join.d3NmQgb7/INDEPENDENT.json`，SHA `d4bad8f995b85cf8f3f564dea80bd141530d53518997cf467cd5a4a350da3fa8`。核对物理 2–5 空闲后，开始 0.94 / 8,064 的 C32 旁路验证。

本分支从 `6124711ba9d4ace84ec70fe8e934a28d2927e7b9` 接续。目标 `yyp` 的逻辑 0–3 对应物理 2–5。只复用本轮批准时段内的调度，接手时重新核对卡占用、进程身份和截止时间。

- 固定的运行栈为原镜像 (vLLM / vLLM-Ascend 0.23.0，CANN 9.1) 和逐分片验证的 Qwen3.6-27B BF16。原生 AR 在该目标运行栈完成同进程双请求 (32,768 输入 / 8 输出 / C1 / TP4)。两次 HTTP 完整结束，独立 SSE 校验及四个 rank 的调度完成与进程退出核对通过。
- BOLE 在真实 MTP 三位置链上，从首帧旁路推进到实际接管。物理 2–5 的四个 rank 各接管 288 次，两个 32K → 8 请求完整完成，token ID 与原生 MTP2 一致，首帧独立 FP64 与实际写回逐位核对均通过。分页注意力 8 例、卷积 12 例与原通用 GDN 72 例通过各自判据。下一步核对链式长程与完整同父树，整模正式性能尚待测试。
- DeltaLog 两次 64-token 真实 prefill 的请求及操作数哈希一致。FP32 递推候选四个 rank 的末态通过，两个 rank 的 BF16 输出下界 0.00369600、0.00319191 均超过 0.00303。较快的分块候选还在两个真实 rank 的末态超差。`yyp/ma/0103` 在 v0.30.0 的 Qwen3.8 上使用同样的 64 个 token 命中原生 A2 FLA。四 rank 递推候选的 FP32 末态通过。rank 0 的 BF16 输出达到 0.0031925542 的可表示下界，仍高于冻结的 0.00303。独立回执见 `qwen38-v030-delta64-independent.76Ykq6Z1/INDEPENDENT.json`。
- 证据根为工作区同级的 `execution-20261202T131927Z/`。原生与首帧旁路见 `native-ar-tp4-short8.AzGVBWsE/` 和 `bole-delta-live-tp4-short8.VlJ3AnER/`。三位置链与 BF16 下界见 `bole-chain-delta-floor-v4-tp4-short8.CNetDEuM/`。HTTP、rank 和清理回执保留在各自目录，性能与精度阶段沿用冻结协议。诊断方法见[真机数值与入口定位](../../skills/paper-to-ascend/references/numerical-and-entry-triage.md)。
- 接管回执为 `bole-chain3-active-v2-tp4-short8.v4QbmOBQ/INDEPENDENT_ACTIVE_CHAIN.json`，SHA-256 `526d4a133883cfd771d83235e8a611aa60bd7bfc35bd4b2188972f9636b7f141`。
- 160-token 链式附加诊断首请求到 91 token 后中止。rank 0 第 35 调度步的 FP32 输出和三个状态均达标，单个 BF16 值与先舍入的 FP64 参考相差 1 ULP，写回前停止。保留该诊断的原失败。BOLE 原验收分别检查未舍入 FP32 和实际 BF16 转换，后继按各自口径记录。

用户已修订性能验收为 `Qwen/Qwen3.8-27B` BF16、32,768 输入、512 输出、32 并发、关闭 profiling。协议在 `execution-20261202T131927Z/QWEN38_PERF_ACCEPTANCE_20261202.json`，模型换代后重新绑定两组运行。需要分别验证客户端并发、实际批处理与缓存容量，以及候选在相同请求上的算法接管。Qwen3.6 本轮结果作为正确性与迁移证据。保持冻结 v012 的 Qwen3.6 任务协议。原生 OFF smoke `yyp/ma/0148` 六个请求全部正常 EOS，GSM8K 2/2，MMLU 0/2，HumanEval 两份输出已留证且需原协议的隔离评分。旧口径仍待 ON 与全量。独立回执见 `public-qwen36-task-assets.963iEu1t/v012-off-native-readback.ioaGXXED/INDEPENDENT_SMOKE.json`。

用户明确先在 v0.23.0 完成穿刺，再切换 vLLM/vLLM-Ascend **v0.30.0 正式版**。完整同父树首次启动在插件注册读集处失败。目标机组件回执仍被旧 `bind_model` 当成原机 schema 读取。修正绑定后，真实 TP4 同父分支通过短验。两次 32K → 8 请求完整结束，均与原生 AR 的 8 个 token ID 逐个相同。4 步 × 2 代 × 4 rank 共 32 份独立数值回执，覆盖 2,048 个层检查和 4,096 次目标写摘要核对，1-token barrier 后两代均退休。首帧实际候选为 [1622, 13, 25]，选择槽 [0, 1]，发出 [13, 14569]。本组输入观察到选中 [0,1] 和 [0]，尚需覆盖选中第二同父分支。v0.23 原生 ID 追加随机后缀，独立终验以实际 HTTP、四 rank 调度和状态日志关联完整 ID，保留原字面规则的失败和全部数值原判据。执行与独立终验地址见 `STAGE_RECEIPTS_TRUE_SIBLINGS_AND_V030_20261202.txt`。

物理 2–5 的授权截止于 2026-12-04 13:19:27 UTC。MAIN 独占锁调度 TP4，短单卡走同一全组共享锁和各自的物理卡独占锁。两单卡可在不重叠时同跑。只有能回答新问题的短实验占设备，TP4 在入口就绪后优先。实际互斥检查见证据根的 `dispatch-cpu-proof.Ngw5Eqhi/`。网关断开时可在同 boot 的其他连接只读查看已绑定的进程和证据路径，原执行终态确认后再调度。

Qwen3.8-27B revision `6e218df9` 的 18 个 BF16 权重分片已通过 SHA 和全部 1,199 个 tensor 头检查。v0.30.0 官方 A2 镜像已在独立目录解包并通过 CPU 预检。目标机现有 HDK 25.5.0，官方验证组合使用 HDK 26.2.RC1。短验通过后，v0.30.0 在物理卡 2 用实际 HDK 25.5.0 和 CANN 9.2.1 完成原生 BF16 matmul 精确读回，确认实际加载 ACL、HAL、HCCL 和 TorchNPU 库。原生 TP4 C32 准入 `yyp/ma/0098` 已通过。32 个请求均完成 32,768 输入与 512 输出，478 个实际 BS32 纯解码步且零抢占。预热配置复用按 896-token 实际块对齐后命中的 16,128 个公共 token。原生准入输出 87.2619 token/s，平均 TTFT 47.6507 秒、TPOT 267.679 毫秒，均来自开启原生逐步日志的准入轮。独立回执见 `qwen38-v030-native-c32-independent.odgI0N3N/NATIVE_ADMISSION.json`。同父分支 F65 与新版原生 FLA 在物理卡 2 的算子对照 `yyp/ma/00e3` 通过，两个兄弟从同一根状态分开验证。Qwen3.8 真实首层观测 `yyp/ma/00ed` 已进入实际 prefill。原生传入二维卷积块表和首列的 SSM 槽，首版错误地要求两者均单值。重用原生卷积块表规范化后，V2 `yyp/ma/0111` 在两个真实 32K → 8 请求及四 rank 的 8 份首层同父分支回执通过独立复核。原生 MTP1 匹配对照 `yyp/ma/0126` 的两组 token ID 均逐个相同，证据为 `qwen38-v030-layer0-and-native-independent.lF4Pu4r6/MATCHED_SHADOW_NATIVE.json`。当前证据覆盖首层旁路。F65 批量 V4/V5 的 B1 保留失败回执。原生 FLA 与回归参考通过，错误编译前端下的 V3 原源码重编对照也失配。以 `bisheng -x asc -std=c++17 -O2 -fPIC --npu-arch=dav-2201` 逐字节复现已通过 V3 的设备对象，V6 按该路径构建，物理 2/3 的 B1 槽 0/1 均与 V3 verify 和全部 commit 逐位一致。B16 和 mixed 候选通过独立 FP64 与请求/槽隔离校验。对照误把 native FLA 的实际序列长度数组当成累加偏移。用原生 builder 后，B16/mixed/B32 批量 FLA 与逐请求 FLA 的输出及末态逐位一致，原生末态均过 FP64。原生 BF16 输出超出一 ULP 的点分别为 2/2/1，保留严格失败。V6 B32 的独立 FP64 输出最大绝对误差 1.668e-9、提交末态 1.117e-8，请求及兄弟槽隔离通过。B32 证据 `bole-v030-f65-v6-native-control-b32.physical-2.H2TRxgKU/COMPONENT_NPU.json`。首层实际写回 `yyp/ma/017a` 在两个 Qwen3.8 32K → 8 请求、四 rank 均通过独立判定，输出与原生对照逐个一致。该接入覆盖首层的第一步真实选中行。独立回执见 `qwen38-v030-bole-active-layer0-independent.uzLF6sDK/INDEPENDENT.json`。真实第二候选搜索 `yyp/ma/0194` 已完成 34 个 32K → 64 请求，独立核对 1,054 处原生同父候选，无第二候选命中。冻结正式输入保留。新增的多样诊断首例 `python-stable-groups` 在零基输出偏移 10 捕获根 28173、同父 [271, 11]，原生拒绝 271 并选中 11。HTTP、四 rank 的 raw argmax 和 token 独立关联。独立证据 `qwen38-v030-native-diverse-sibling-scout-independent.DQPTsatK/INDEPENDENT.json`。

Qwen3.8 v0.30.0 的全 64 层单步真分叉实跑 `yyp/ma/023d` 通过。每 rank 的 48 GDN、16 FA 和 208 个实写位置均过原数值与所有权判据。完整 32K → 8 响应与原生逐 token 一致。当前命中主候选。真实 FA K/V 是同一分配中的交错页，按地址区间确认不重叠。独立回执 `qwen38-v030-full-c1-primary-independent.betaVbAA/INDEPENDENT.json`，SHA `2ae38bf5d7cf20e3013fe97873bf58479cd1291c7eb7501769ee3be429b97a3c`。真实第二候选 V3.1 在 `yyp/ma/0272` 完成 64-token HTTP，FP16 原生 FA 计算桥保留 BF16 接口并通过原 64 层逐点门槛，四 rank 选中 [11,1697] 且实际 proposer 消费第二候选。保留整模失败。零基偏移 13 首次不同，原生 271、候选 430。独立失败回执 `v030-full-c1-secondary-negative-readback-v31.fVOl1Ser/NEGATIVE_INDEPENDENT.json`。同进程归因以 token 1697、绝对位置 32780 对齐。原生 430 和 271 同为 22.625，候选 271 为 22.500，实际 target scorer 拒绝已提议的 271。前 3 GDN 到首个 FA 的多数前向值逐位一致，微小状态残差经多层放大。原生/候选逐层证据见 `v030-alt-next-attribution-independent.29vQFdG5/INDEPENDENT.json`。V33 只换原生 GDN 前向与状态，分歧仍从同一位置出现。V34 原生双行 FA 在第 15 层 rank 0 的左行有 1 点超过两个原逐点门槛，停止于写回前。FP16 路径通过同样门槛。按行路由的后继保持全部原门槛，复验最终交付行。B32 短程原生 FIA 组件 `yyp/ma/028d` 在 BF16 与 FP16→BF16 路径均通过，批量与逐请求逐位一致。首个真实 C32 GDN 旁路 `yyp/ma/0296` 在原生 dummy 的调用关键字失配。V2 实机已通过启动和实际公共前缀探测，CPU bench 子进程误继承设备插件启用变量，尚未提交 C32 正式请求。V3 只在实际 server 子进程中启用插件，原生 MTP 完成全部 32 个 32K → 512。0.90 下 KV 接近满载，实际纯解码峰值 30 请求 / 60 token，162 步，未触发 V6。V4 的 0.95 注册 KV 约 12.78 GiB，dummy 通过，但首次真实 16K prefill 的 FIA/FLA 动态工作空间触发 OOM。下次保持冻结完整请求与正式两组同配置，把单次 prefill 切成原生 896-token 页对齐的 8,064，显存比例 0.94。

两次 32K → 8 的全层多步 V4.1 `yyp/ma/02e0` 已通过。每请求 3 个真实树步骤，四个 rank 共 24 个实际独立帧，选中缓存 208 个实写位置/帧。最后一枚走实际原生预算收尾，两个 HTTP 与对照 token ID 完全一致，进程已清理。独立回执 `v030-full-c1-v41-dual8-independent.T3qVfd4Z/INDEPENDENT.json`，SHA `da7900ed2f944b92e604e027f8d6dadff63eacdf5320c2a2806433b7df34b827`。长程用这两条冻结输入的原生 MTP1 对照。原生 2×160 实际完成并绑定独立输入与两条不同的完整序列，见 `v030-native-dual160-independent-and-fixture.foUrHOSs/FIXTURE.json`。V5 已接入该证据与单独退休请求。继续用原生 GDN prefill、MTP、调度及 `vllm bench serve` 建立 Qwen3.8 基线，定位论文机制的实际差量。[官方安装与兼容矩阵](https://docs.vllm.ai/projects/ascend/en/v0.30.0/getting_started/installation.html) · [Qwen3.8-27B 官方部署配方](https://docs.vllm.ai/projects/ascend/en/v0.30.0/tutorials/models/Qwen3.8-27B.html)

# 当前交接 · 2026-12-01

[DeltaLog 真机状态误差和 BOLE 四卡队列](../../workstreams/qwen36-damp-ascend-20261006/delta_resume_20261130T143218Z/HANDOFF_DUAL_NATIVE_STATE_RESULT_20261201.md)。窗口截止于 12 月 2 日 14:32:18 UTC。实时执行以主机窗口最新 EXECUTION 回执为准。

# Current dual-paper checkpoint — November 24, physical 4–7

Read the [current DeltaLog and BOLE handoff](../../workstreams/qwen36-damp-ascend-20261006/dual_resume_20261124T075410Z/HANDOFF.md) and its latest EXECUTION record by actual modification time. The approved window ends at 2026-11-26 07:54:10 UTC. MAIN may schedule physical 4–7 after fresh admission checks. Preserve physical 0–3 and external workloads.

## Previous windows

### November 4 checkpoint

Read the [current dual-paper handoff](../../workstreams/qwen36-damp-ascend-20261006/dual_resume_20261104T091749Z/HANDOFF.md) and its newest EXECUTION record by actual timestamp before dispatch. The frozen window ends 2026-11-05T09:17:49Z (1793870269). DEVICE_SCOPE_AUTHORIZATION_20261104_0_3.json supersedes only the original window's device scope: use physical0–3; preserve4–7 and vllm-au-test. Original timing and historical closures remain unchanged.

A real physical1 new/old/new single-frame BOLE comparison now reproduces zero numerical mismatches for the new f65 library twice and six mismatches for production8e7, with the same adapter. This is diagnostic attribution, not operator/model qualification or performance. Physical0 UDA ownership is still unproved; do not stop an unknown process or the protected container. DeltaLog's old CPU004 logical-close policy still binds the expired window; a current-window source successor is being prepared, with no close applied. Source bodies and RAW remain on chicaihong01.

---

# Maintainer Handoff

## BOLE numerical-failure checkpoint — 2026-10-29

Use the current [BOLE workstream handoff](../../workstreams/qwen36-damp-ascend-20261006/bole_resume_20261020T154710Z/HANDOFF.md)
and the latest append-only EXECUTION record by timestamp. The human window has
the fixed cutoff 2026-10-29T19:28:56Z (epoch1793302136); it does not reset the
original start1792828303 and grants no automatic extension.

Actual model_v6 (operation exec-00000000000007dd) exited3 after1015.185s.
Its built-in CPU25/25 and four-device canary passed; real TP4 dense loaded on
NPU4–7 and generated a numerical capture, then failed the independent GDN
math checks. Candidate BOLE, whole-model performance and task accuracy did
not pass or run to completion. Older V17/component results do not qualify
this source. No successful new technique is claimed.

The four owned workers and exact containers were freshly verified released
at18:49:43Z. That snapshot is not a 30-minute utilization measurement. The
next device step needs a reviewed single-case entry with the real captured
input, actual callee/library identity and independent reference. Source-only
preparation is not device readiness. Do not repeat the unchanged failed model.



## BOLE source-only handoff — 2026-10-26

Read the current [BOLE workstream handoff](../../workstreams/qwen36-damp-ascend-20261006/bole_resume_20261020T154710Z/HANDOFF.md) before dispatch. V17 short8 scope passed, but formal performance/accuracy are not accepted; V15 remains PARTIAL/NOT_READY: R4 import binding and R5's current-direct-controls registration are source-only passes, with no actual BOUND/guest. This checkpoint's explicit MAIN authority closes new model/NPU/pair admission. Use the linked evidence index and preserve the original start/cutoff.


## 0. Status

- Last updated: 2026-09-04.
- Repository: Model Tuning Lab, a Git-native Ascend NPU model-inference optimization workspace.
- Integrated maintainer model: `orient -> hypothesize -> baseline -> change -> verify -> measure -> decide` with pushed evidence and recovery checkpoints.
- Fresh clones route machine-bound work through
  `chicaihong01-host-maintenance`: resolve `chicaihong01/ma` through AWMCP,
  prove the direct target, then enter the canonical target-host repository.
- The repository-specific active worktree budget is eight.
- Active branch-local tuning workstreams (not integrated truth):
  - `work/exp-20260904-qwen35-dense-mtp-paper-to-ascend@07d723a`: dense-model Paper-to-Ascend, `planned / not-ready`, claims physical NPU0-3 and loopback port 8220.
  - `work/exp-20260904-qwen38-prefix-cache-general-eval-final@5d28f45`: fixed 2k40 Prefix Cache A/B, `started / not-ready`, claims physical NPU4-7 and loopback port 8210; Prefix Cache OFF baseline is complete and candidate is next.
- Superseded audit work: Dynamic MoE direct lowering is retained remotely at `work/exp-20260904-dynamic-moe-paper-to-ascend@55cc0a2`; its local worktree was reclaimed after the NPU lease was released. Do not merge that implementation into `main`.
- Runtime/process/device facts can change independently of Git; re-check all NPU, container, port, memory, and competing-process state before acting.
- Durable takeover guidance: `docs/LESSONS_LEARNED.md` and `docs/RUNBOOK.md`.
- Handoff/docs integration validation: Maintainer Skill Tree PASS (17 skills), full merge diff check PASS, workstream JSON parse checks PASS. `python -m pytest` was attempted but could not run because the host Python environment does not have the `pytest` module installed; no test PASS is claimed.

## 1. North Star

Make every Ascend inference optimization claim reproducible, auditable, rollback-safe, and resumable from Git alone. Preserve successful, rejected, inconclusive, and failed experiments while keeping failed active code out of the final safe tree.

```text
orient -> hypothesize -> baseline -> change -> verify -> measure -> decide
   ^                                                           |
   +---------------- Git evidence and next loop <---------------+
```

## 2. Current Focus

Maintain two isolated tracks without cross-contamination:

1. **Dense Paper-to-Ascend:** evaluate exact speculative decoding using the installed dense checkpoint's built-in Qwen3.5 MTP head. The primary variable is speculation OFF -> `qwen3_5_mtp` with three speculative tokens; baseline/candidate must run on physical NPU0-3 / port 8220 with exact-match correctness and repeated throughput/TPOT evidence.
2. **Prefix Cache A/B:** complete the frozen 2048-input/40-output protocol on physical NPU4-7 / port 8210. Prefix Cache OFF baseline is already recorded; next run is Prefix Cache ON followed by natural-prompt correctness and decision.

Keep the distinction between three kinds of knowledge explicit:

1. integrated repository truth;
2. branch-local active experiment state;
3. live host state that must be re-proven each session.

## 3. Recent Progress

- Integrated the Ascend maintainer skills, experiment schema, workstream policy, and commit-implies-push tuning flywheel.
- Diagnosed the host's low ordinary memory as a ~1.9 TiB 1 GiB HugeTLB reservation rather than ordinary process consumption; no risky hugepage release was performed.
- Migrated the personal repository to `/opt/host/vnf/austinov/model-tuning-lab` with integrity checks and rollback backup; the old `/cache/austinov/model-tuning-lab` path remains a compatibility symlink.
- Repaired Git HTTPS runtime/CA handling without disabling TLS verification.
- Prepared source workspaces for `vllm-ascend`, CANN `ops-transformer`, `cannbot-skills`, and `cann-recipes-infer` under `/home/mtuser/cch`.
- Verified the vLLM-Ascend container provides `torch_npu.profiler`, `msprof`, and `asys`, and that the vLLM-Ascend profiler source uses Level1 + PipeUtilization.
- In the active prefix-cache workstream, added the general-eval harness, froze model/eval-data identity, established an isolated 8200/NPU4-7 baseline, and proved the target worker processes on those physical devices.
- Added durable success/failure history and maintainer takeover procedures in `docs/LESSONS_LEARNED.md` and `docs/RUNBOOK.md`.
- Built a Paper-to-Ascend exemplar around Dynamic MoE and obtained a real negative result: the dynamic policy reduced token/expert pairs and accelerated expert GMM, but direct sort+cumsum+boolean compaction made whole-block latency much worse. The implementation was rejected, the paper/full-model conclusion remained inconclusive, and the workstream was superseded when the active installed target was confirmed to be dense.
- Selected a dense-compatible next paper direction: exact speculative decoding backed by the checkpoint's built-in MTP head, with immutable model/runtime identities and acceptance/abort thresholds recorded before baseline.

## 4. Current Action

Read both active branch-local handoffs before touching hardware. NPU0-3/8220 belongs to the Dense MTP experiment; NPU4-7/8210 belongs to the Prefix Cache experiment. Re-prove both leases and current processes before starting/stopping anything.

For the user's latest Paper-to-Ascend direction, continue the Dense MTP workstream from its `planned` checkpoint: live orientation, fresh baseline on NPU0-3, exact-match correctness gate, then candidate A/B. Do not mutate vLLM/vLLM-Ascend source unless profiling shows the built-in path is insufficient.

## 5. Next Actions

1. Dense MTP: read `.agents/workstreams/exp-20260904-qwen35-dense-mtp-paper-to-ascend/HANDOFF.md` and its experiment YAML, then re-prove NPU0-3/8220 isolation and run the declared fresh baseline before enabling speculation.
2. Dense MTP: compare speculation OFF vs `qwen3_5_mtp` with the exact frozen request protocol, three repetitions, greedy exact-match correctness, acceptance rate, throughput, TTFT/TPOT, and HBM evidence; checkpoint every stage.
3. Prefix Cache: read `.agents/workstreams/exp-20260904-qwen38-prefix-cache-general-eval-final/HANDOFF.md`; re-prove NPU4-7/8210 isolation, then run the three Prefix Cache ON repetitions against the already-recorded OFF baseline and perform natural-prompt correctness verification.
4. Keep the two tracks resource-isolated and never compare measurements across materially different model/runtime identities.
5. If either bounded method fails, preserve the negative result and profile the measured hot path before selecting another paper or changing low-level code.
6. Treat Qwen3-32B and HugeTLB release as separate future work: pass the Hugepage safety gate before any memory-pool change.
7. Reconcile global handoff/lessons only during serialized integration; branch-local progress remains branch-local truth until merged.

## 6. Validation Commands

```text
./scripts/validate-mst.sh
python -m pytest
git diff --check
```

For tuning evidence, also run the exact benchmark/profiling commands declared in the experiment record and verify the intended NPU processes.

## 7. Do Not Do

```text
- Do not use chat history as the only handoff state.
- Do not overwrite global HANDOFF just to announce unmerged branch progress.
- Do not ignore workstream claims or resource leases; NPU4-7 currently belongs to the active prefix-cache experiment until live state proves otherwise.
- Do not claim an improvement without an apples-to-apples repeated protocol and correctness evidence.
- Do not choose a paper by novelty alone. First prove that its required model mechanism exists in the installed checkpoint/runtime and that it addresses a measured bottleneck.
- Do not apply MoE-only optimizations to the current dense model just because the algorithm showed theoretical compute savings.
- Do not convert a rejected implementation into a rejected-paper claim; keep implementation, block-level, and full-model decision scopes explicit.
- Do not discard rejected, inconclusive, or failed experiments; recover active code in later checkpoints while preserving evidence.
- Do not merge failed active code into main.
- Do not release the 1 GiB HugeTLB pool merely because many pages look free; identify OVS/DPDK/VNF consumers and define rollback first.
- Do not assume a container is ready because it exists; prove listener and NPU workers in the same session.
- Do not disable TLS verification to repair Git.
- Do not commit credentials, SSH material, shell history, private certificates, datasets, model weights, checkpoints, or large generated profiler outputs.
- Do not commit or print the AWMCP verification value; obtain it through the
  approved runtime channel and pass it only in the connector `verify` field.
```

## 8. Recovery / Resume Commands

```text
git status --short --branch
git log -8 --decorate --oneline
git worktree list --porcelain
sed -n '1,260p' .agents/HANDOFF.md
sed -n '1,280p' docs/RUNBOOK.md
sed -n '1,320p' docs/LESSONS_LEARNED.md
./scripts/validate-mst.sh
python -m pytest
git diff --check
```

If a `work/*` branch is active, read its `.agents/workstreams/<task-id>/task.json` and branch-local `HANDOFF.md` before touching files or hardware resources.

Active worktrees at this handoff:

```text
/opt/host/vnf/austinov/worktrees/exp-20260904-qwen35-dense-mtp-paper-to-ascend
/opt/host/vnf/austinov/worktrees/exp-20260904-qwen38-prefix-cache-general-eval-final
```

Dynamic MoE is audit-only on its retained remote branch; recreate a worktree from that remote branch only if a future MoE target justifies reopening it.


## BOLE f65 registered wrapper one-frame closure, 2026-11-04

Branch-local evidence: .agents/workstreams/qwen36-damp-ascend-20261006/dual_resume_20261104T091749Z/HANDOFF.md. Physical1 f65 wrapper and saved-output FP64 readback passed original18 checks; this is one-frame qualification, not model, performance or task acceptance. Current physical0-3 authority/cutoff1793870269 preserves4-7/vllm-au-test; other isolated workstream records remain authoritative for their own scope.

## 2026-11-04 physical0–3 actual matrix192 / Delta precise close

Authoritative branch-local continuation: .agents/workstreams/qwen36-damp-ascend-20261006/dual_resume_20261104T091749Z/HANDOFF.md, latest physical1 matrix192/CPU004-close section. Physical4–7 preserved;0 driver reservation owner unknown. Matrix stale device label awaits explicit registered correction consumer. Delta176 files complete after final report collision; original capture005/nativebind pending. No model/performance/accuracy acceptance. Frozen Nov5 09:17:49Z cutoff unchanged.

## 2026-11-13 BOLE + DeltaLog manual 48-hour renewal

Latest user-approved window and next actions:
[renewal handoff](../../workstreams/qwen36-damp-ascend-20261006/dual_resume_20261113T032117Z/HANDOFF.md).
Cutoff2026-11-15T03:21:17.480Z; old windows and original start are immutable.
Prioritize independent physical1-3, preserve4-7 and all external workloads;
physical0/TP4 needs fresh admission. No new model/performance/accuracy PASS.
CANNBot routing and validation-cost lessons are linked from the tuning skill.


## 2026-12-04 Twig exact-resume evidence

在 yyp 物理 2–5 上复核 Qwen3.8-27B BF16、vLLM/Ascend 0.30.0、TP4，
冻结负载为 32K 输入、512 输出、并发 32。以下回执均相对于本轮执行根
`yyp-dynamic-48h-20261204T132413Z.qOJ3MWZz`。

- **真实连续四步和排空后复用。** 首段连续四个宽四接管步通过。后续四次
  四 rank 一致重入的 dynamic 序号为 699、702、706、709，实际各段长度
  为 [4, 1, 2, 1, 2]。原 FP64 覆盖 2,560 个 rank/层/请求记录，原生
  K2 排空和 34 条完整 SSE 通过。回执
  `twig-V9-eager-postdrain-workspace-reuse.wKINwov0/model-run/WORK_REUSE_CLOCK_JOIN_INDEPENDENT.json`
  （SHA-256 `3c83f294d81acbdce3c8df9a1b346ecb23b486697338b75d45bc534e04aeee84`）
  与同目录 `FOUR_ADJACENT_INDEPENDENT.json`
  （`167d5b519adf2b8fa505db6675010708fb527b0f63f5851e88a6764e4a949e03`）。
- **内部 FA 逻辑页跨越负例。** 独立分支只通过前三步，保留 768 个原
  FP64 记录和 34 条完整 SSE。第四步有两条自然跨页请求，逻辑页内偏移
  分别为 126 和 127，原恰好一条跨页请求的条件未满足，因此第四步未激活。
  回执 `twig-V9-fourth-internal-logical-FA-subpage.6nksc7Qp/model-run/FOURTH_SUBPAGE_INDEPENDENT.json`
  （`dcab500ae1371ee2266b8ab83bfa88b19a03759b52a9eefa9377255b5efb08f7`）。
- **原生宽二与宽四的首个可见分歧。** 请求 28 输出偏移 39 的同一根位置
  上，两路均使用原生递推。四个 rank 上记录的输入与 L0–L19 边界一致，
  第一个不同边界均为 L20 输出。只保留选中行的哈希。以独立逐位对照定位
  差异边界，后续还需同一输入形状和前态证据才能归因到某个算子。回执
  `dispatch-Twig-Q2-Q4-late-forward-boundary-pair.bywbGnfF/PAIR_INDEPENDENT.json`
  （`10d76bdd4ab8048f3ec432ddc801fd06d09cdb4a39595540d68a28aa546539e9`）。
- **固定 944 块 PIECEWISE 真实接管与原严格逐 token 验收。** 该轮完成两步
  宽四接管，四 rank 共 8 个图选中态通过当前原生和原 FP64 门槛，原生
  排空、分配器归一化、34 条完整 SSE 和零抢占均独立通过。原读回器从镜像
  Python 启动系统 Python 时继承运行时变量，子进程因找不到
  `encodings` 退出。用干净系统 Python 在新文件中重开相同原始记录后，
  分配器复核返回 0。整轮仍未达到原跨模式逐 token 条件。对基础 EAGER，
  32 条测量序列有 10 条完全相同，首个差异为请求 13 偏移 125。对同架构
  捕获选中态的 EAGER，32 条中有 16 条完全相同，首个差异为请求 12
  偏移 39。两组各自的两条热身序列均相同。旧否决与恢复后的真实否决
  均保留，同容量原生配对和正式吞吐验收待条件满足后执行。回执位于
  `twig-V9-piecewise-captured-selected-KV944-v2.XQ22c9db/model-run/`。
  原 `FIXED_KV944_INDEPENDENT.json`
  （`4f21a70d5bddb8cfc8166777455c109733a6ac8dc4b8224c6b86548081f0e8f2`），
  恢复 `KV944_V2_CLEAN_RECOVERY_V2_FIXED_KV944_INDEPENDENT.json`
  （`9e70695c58fa33b08b4b1e7bd32ebe7df2251d4d13dd0fe618bd7b7d921e75f4`）。
  恢复时原始整模传输回执逐字节重建，SHA-256
  `ac27aa8e1b2f2ae3f392f478f1a9ab6f4693f160fc5fc986c51beec104916742`。
  解释器因果对照及恢复清单在
  `v030-twig-KV944-v2-clean-reader-recovery.4ZoBWtT3/SHA256SUMS`
  （`992ea2eb9666131527b0c878ec24c4510b6d729758404f517b09d2f74c1c2e8e`）。


### 2026-12-05 投影归因与吞吐预算

- **原生 K1 与 Q3 的首个实际 B 投影分叉。** 两路各自与冻结同臂逐 token
  对照为 34/34。rank 2 的 L20 在请求 28 逻辑位置 32805 上读到相同的活体
  hidden、权重、QKV 与 A。Q3 的 M96 原始 B 与原生 K1 的 M64 结果分歧。
  用当前 Q3 的同一活体 hidden 与权重在独立 M64 scratch 重算，逐字节复现
  原生 K1 B，未改变原始 B。独立回执
  `queue-R28-passive-BA-released-Qwen-class-dual.P5cQTqkL/PAIR_INDEPENDENT.json`
  SHA-256 `3aa24e46261039f01d78786c008ae10f54dd4adbaa4984543ab62d386335d8da`。
  单行因果验证的首轮因系统 Python 的 site 启动过早导入 Torch，在模型启动前退出。
  原失败保留，延后导入的派生入口通过无设备系统启动和原安装 Worker 链验证。
- **单行干预与保留的严格否决。** 升到真实 Worker 后再加载 Torch，实机通过
  rank 2、L20 原生路径，只替换请求 28 的 packed B 行 86。来源为当前
  hidden 和权重的 M64 行 57。A、QKV、原始 B 和 95 个同批行保持逐位相同。
  该步 FP32 终态与 K1 逐位相同，原生准备状态也匹配真实已选槽。请求 28
  与原生的首个不同输出从偏移 39 延后到 145，其他 33 条与未干预 BOLE
  相同，完整匹配原生的仍为 22/34。后继保护帧从 4 枚接受变为 1 枚，
  原现场观察器按固定 4 枚接受条件否决。保留原否决
  `twig-r28-lazy-worker-single-b.TMXZkEsl/model-run/R28-SINGLE-B-INDEPENDENT.json`
  SHA-256 `6d6650529368111abff2a7b2546d0fb31e1db6b2bf316924f67994530595c250`，
  另存基于当前传输、真实接受数及状态的只读复核
  `v030-R28-single-B-preserved-veto-readback-CPU.so2tPxfI/INDEPENDENT.json`
  SHA-256 `90d423e93def6cca81ee27a4e7229e96e4e58fe5695af1144e63c31edd396cdc`。
- **Q2 真实 B64 续推及自有 AOT。** 四 rank 在原生发布后保留并退休了强引用。
  模型实际 B64、因果查询 32、mRoPE 位置 (3×64)，无 MM 输入。后继实际暖
  启动匹配原 Q2 的完整编译环境，独立复核主干和 MTP 草稿头的原有缓存命中，
  34 条同臂原始输出逐 token 一致。四 rank 观测到两个原生 PIECEWISE ACL
  已有图回放，FA 仅有 32 个长度 1 的实际写槽。私有地址下的 NONE 编译路径、
  私有页租约与第三个 token 仍分别待验证。回执
  `dispatch-BOLE-fixed-Q2-B64-MTP-provider-FA.h1yLGTun/INDEPENDENT.json`
  SHA-256 `0a703ca7bb93bf5b57c1098e083ccceaae10afdc631a5c56650ef3e585d4eb1d`，
  同目录 `WARM_AOT_INDEPENDENT.json`
  SHA-256 `61333f676467e34fed636f45f6ba12fb06c4d3328b60913d92917280dea6036b`。
- **保护帧读回合并负结果。** 四 rank 共 40 条实际回执均合并 17 次主机
  同步边界，原始 10 个保护事件与 34 条同臂原始输出保持一致，原 FP64、
  状态和分配器判定通过。受保护采样总耗时 10.288→10.732 s，整模吞吐
  108.380→107.533 tok/s。回执
  `twig-B32-protected-group-readback-fusion.5Kg3vwho/model-run/GROUP_READBACK_FUSION_INDEPENDENT.json`
  SHA-256 `cff24e7e11c744f3c67c528e724b9e545bf45e77d4953f131c6fc8d6853e4e5a`。
- **当前帧索引缓存只激活前向。** 40 条实际回执均为前向构建 3 次、复用
  45 次，采样结算的相关字段均为零。原分配器和数值读取通过，新增全路径
  安装判定保留否决。实际 `adjacent_four_scope` 已经渲染并包装活体结算
  函数，`full_metrics_runtime` 捕获的是当前函数，`inspect.unwrap` 指向
  更深处的旧实现。实际前向局部变体的整模诊断为 107.239 tok/s。回执
  `twig-B32-protected-index-cache.xyHaCs7a/model-run/CURRENT_SLOT_INDEX_CACHE_INDEPENDENT.json`
  SHA-256 `27ec3a9a13a88fb6bea3c0567d29216358610bfb3d7e25d471e18c0e28dec2ff`。
- **结算复用的实际性能负结果。** 接受数描述符复用与修正后的结算索引复用
  均覆盖 10 个保护事件，34 条原始同臂响应逐 token 一致，原 FP64/状态/分配器
  判定通过。相同原 BOLE 诊断吞吐为 108.380 tok/s，两项分别测得
  107.976 和 107.278 tok/s。回执
  `twig-B32-protected-accepted-descriptor.LnTAjVEr/model-run/ACCEPTED_DESCRIPTOR_REUSE_INDEPENDENT.json`
  SHA-256 `086e7ab75597c54e99d545dc13932fcc49e616b4170251e335aea3067cb1592f`，
  `twig-B32-protected-settlement-index-cache.5A2TWCob/model-run/SETTLEMENT_SLOT_INDEX_CACHE_INDEPENDENT.json`
  SHA-256 `5faace6d8b6e4fcc8539405e6f335d65f29d1b6d912b4df33b87e49ec3c91042`。
- **Q2 同一进程的实时编译入口与页资格。** 四个 rank 在序号 686 保留的
  当前引用上核对两个原生 B64 callable。BlockPool 有 23 个非活跃可驱逐
  前缀页，无无哈希页，未证明后续前缀使用不存在。未持有私有页、未驱逐
  前缀、未运行私有前向。回执
  `dispatch-BOLE-B64-live-provider-and-held-native-pages.eupWNzEV/INDEPENDENT.json`
  SHA-256 `4fab91c1d8d5853a093dc8dfa076a5824c114f235e8bd97db38968baf65cb899`。
- **原生 MTP1 FlashComm1。** 固定请求与混合阶段几何一致。吞吐
  126.071→129.692 tok/s，混合阶段 94.519→93.076 s。四 rank 运行角色
  与缓存布局检查通过，32 条测量序列仅 19 条逐 token 匹配关闭时的原生
  对照，2 条预热一致，保留严格否决。从独立原生公共优化取得的指标不计入
  BOLE。回执 `queue-native-MTP1-FlashComm1-enabled.HiNFYwxV/INDEPENDENT.json`
  SHA-256 `1c63b8625b393c58eda8a651e36dd70b2002bb979341bcec713848205e83f020`。
- **单缓冲区索引发布组件。** 物理 3 号卡上 B32 混合接受深度的原始
  FP32/BF16 发布字节与故障阻断通过。4 组配对的 NPU 事件中位数
  3.196→3.075 ms，主机墙时中位数 3.410→4.092 ms，Torch 峰值已分配
  显存下降 31,437,568 B。后续实验需改善主机提交路径后再验证整模。
  回执 `dispatch-BOLE-indexed-one-arena-component.CU3I3lJ0/INDEPENDENT.json`
  SHA-256 `fde9d6a5efa58512c431738ddd2203abbc630b729a07cee838505c867031ebfc`。
- **多坐标 L20 原生双路只读配对。** 冻结原生 K1 和原生 Q3 各有 34 条
  同臂原始输出一致。计划七个坐标中得到四个真实双路交点。R28 的隐藏状态、
  权重、QKV 和 A 相同。R13、R22、R23 在投影前的隐藏状态已不同，这三个
  坐标不符合活体同输入的 B 重算条件。回执
  `queue-R28-passive-BA-released-Qwen-class-dual.vGE8qAFv/PAIR_INDEPENDENT.json`
  SHA-256 `705516be122fb58d1472c2afe0566b2d3dc1a72fc49d925229a76561142faa83`。
- **单缓冲区组件计时复测。** 直接调用的早期原型在真实 Triton
  `src.attrs` 校验处拒绝，原失败保留。使用已合格的原始 JIT 路径重跑，
  预热时只记录编译签名和属性，计时前恢复原函数。字节与故障阻断均通过，
  发布校验返回中位耗时 3.135→3.025 ms，NPU 事件 3.139→3.037 ms，
  峰值已分配显存下降 31,437,568 B。事件结束等待约 0.640→1.955 ms，
  该等待位于同一答复的原发布校验之后。回执
  `dispatch-BOLE-indexed-original-jit-timing.j0LXXuYC/INDEPENDENT.json`
  SHA-256 `68b129143fcd0998695a38d870e1b2caea576e83e279c5a2142ee6e326d9678a`。
- **尾段索引打包的可迁移范围。** 原生 MTP1 四 rank 的三组 GDN 建造器
  已使用两列连续索引，原生路径直接展开。设备屏蔽的原始展开函数在
  496 种 B1–31 子组形状下核对索引顺序。该诊断收益依赖 BOLE 宽度三
  路径原本使用的额外一列，保持原生 MTP1 的既有行为。回执
  `v030-literal-MTP1-tail-pack-no-delta-CPU.T2VACMAr/INDEPENDENT.json`
  SHA-256 `4427fbd8f41b0bfa4b950cc2d40f27b44a60e7ac6f04d43ab5dce1d2118ba95c`。
- **B64 同一公开容量的实机旁路存储。** 四个 rank 的真实初始化均确认 MTP
  区域以同一相对区间处于普通共享缓存尾部。原只读判定误将 34 条响应的已签名
  列表读作整数计数，保留其否决。只读重开所有角色的 SSE 字节、原有判据
  和四份布局回执后通过。后继实际分配每 rank 增加 4,587,520 B，原公开
  938 页、普通视图和终态检查保持，五个尾页独立、未发布。私有前向与实际
  选槽待验证。布局重开
  `v030-B64-tail-census-current-34-wire-schema-CPU.dXUlTc92/INDEPENDENT.json`
  SHA-256 `9ab6d9822f57fbb5e3e32097c517bbbcee04f4af7e7e55d14115a4cf634f3a5e`，
  实际分配 `dispatch-BOLE-B64-warm-side-storage-only.yptNr5fU/INDEPENDENT.json`
  SHA-256 `13bcc850c5feff5d8875ef5e8864bd72810e3fb7b60f1b472394dc981827b751`。
- **单缓冲区索引发布整模冷跑。** 四 rank 各在同十个保护事件覆盖原 23 个
  成熟奇数层，FP64、原签章、FP32/BF16 读回、分配器和 34 条同臂响应通过。
  吞吐 108.380→103.222 tok/s，首个保护步采样 1.137→10.447 s，随后九步
  采样 9.150→9.245 s。首次保护步内实际生成三个新 Triton 设备内核和三个
  主机启动器，CCE 库此前已加载。保留首个事件与整模结果，热复测走同一已签名
  入口和已有同机编译产物。冷跑回执
  `twig-B32-one-arena-indexed-terminal.wpuzo8EL/model-run/INDEXED_TERMINAL_INDEPENDENT.json`
  SHA-256 `5a2dc52134c7688230fe8a3f47568e9b50c84beb6d63f67af8dc057cb1176565`。
- **单缓冲区索引发布整模自然热复测。** 同一签名推理入口复跑，保留首个
  完整保护事件。三个内核、三个分组元数据和三个启动器的哈希、大小与修改
  时间均保持，首个保护步采样 10.447→1.176 s。原数值、分配器、十个保护
  事件及 34 条同臂响应逐 token 一致。热跑吞吐 106.923 tok/s，低于同协议
  原 BOLE 108.380 tok/s 约 1.345%。回执
  `twig-B32-one-arena-indexed-warm-repeat.hUqpsLzM/model-run/INDEXED_TERMINAL_INDEPENDENT.json`
  SHA-256 `3a2ec8f8ce1a22d2bde4307001eb7110b989a82e0042d1e4810c06450dd76b5f`。
- **跨层接受态重构的实现断点。** 当前保护步实测仍包含 48 个逐层原生
  选中状态回放。论文使用同一接受路径描述在一次设备启动中提交多个 GDN
  层的因子化状态。SGLang 公开引用版本的对应入口从中间状态缓存中按最终
  接受索引散写。论文描述的作者集成与该引用版本各有具体源码或文献依据。
  现有回放和原 FP64/状态/FA/卷积验收保持，待用真实当前因子验证跨层候选。
  [Twig 第 IV-D 节](https://arxiv.org/html/2608.01651v2#S4.SS4)及
  [SGLang release/v0.5.12 状态写入](https://github.com/sgl-project/sglang/blob/release/v0.5.12/python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py)。
- **整模关键路径的 15% 吞吐预算。** 固定 32 个测量请求各 512 token。历史
  原生锚点实测 129.959 s，尾段窄递推候选 148.507 s。该候选的混合阶段
  97.535 s，满批纯解码 25.138 s，缩批尾段 18.202 s。原生对应阶段用时
  94.519 s、10.923 s、16.828 s。保持其他阶段固定，假设候选的满批纯解码
  耗时为零，仍比 15% 对应的整模时间多 10.361 s。该预算用于选实验，
  正式配对仍为 0/3。回执
  `v030-best-BOLE-observed-15-percent-phase-bound-CPU.hhD4FW33/INDEPENDENT.json`
  SHA-256 `32a168c630e2ee6faffae2d8be016f039c6355ccf82c8d59ba5008defaf5513a`。

- **两层接受态重构实机组件。** 物理 3 号 Ascend 910B4，重开原 TP4 作业
  rank 0 的 B8 实际 L2/L16 因子和选择记录，八行均接受四步。保留逐步
  运算顺序的合并 CCE 一次启动。与两次原 CCE 启动相比，七组顺序交替
  计时的设备中位数 47.488→40.259 μs，减少 15.224%，主机中位数
  49.325→42.074 μs。16 个状态均达到原位判据，15 行可选候选，原 L2
  一行仍走原生回退。直接重排论文收缩式的 64 个归档样本均过原 FP64
  阈值，逐位原生 FP32 匹配为 0/64。该实机结果覆盖单卡两层私有组件，
  待真实 B32 L2/L4 与原发布帧连接。独立回执
  `v030-two-layer-selected-exact-B8-component-readback-CPU.F7DzaHei/INDEPENDENT.json`
  SHA-256 `feae8053760f5ae94b3728e73b52b687f9f6d69ba8b314b92cd648a302c57f52`。
- **B64 当前同所有者的完整输入及页租约。** 四个 rank 在序号 686 保留
  同一真实第二步 B64 子图的完整输入。主机租约绑定未公开的五个旁路页。
  原生返回与引用释放通过。四个 rank 均在写入位置与注意力读取长度的
  相等式处拒绝私有准备。原生 proposer 依据实际写入位置、块表构造槽位，
  FIA 读取自身的序列长度来源。需要在同一真实所有者下分别证明两个字段
  的来源、原读取范围和所有权。保留该否决，未执行私有前向、第三列或
  私有发布。回执
  `dispatch-BOLE-B64-private-second-shadow-current-preparation.JmMzQjOD/INDEPENDENT.json`
  SHA-256 `8791ae2b8794febd5402e22892833567404cfe3900192f03a09092e4705051d0`。

- **草稿效率与纯解码吞吐预算。** 固定端点计数显示，原生 MTP1 接受
  8,102/8,220 个草稿（98.564%），既有 BOLE 接受 8,630/9,585 个。
  按框架定义，计入基础输出后每次带草稿验证的平均产出 1.986→2.121。
  两臂均实际输出 16,384 token。该组原生墙时 129.959 s，纯解码
  27.751 s。在其余墙时固定的情景中，全部纯解码时间减半给出
  116.084 s 和 11.953% 的吞吐变化，距离 15% 对应墙时仍差 3.076 s。
  计算用于确定接管和单步成本预算。原生及候选的正式配对另行验收。
  回执 `v030-frozen-acceptance-and-pure-speed-ceiling-CPU.WShAobiw/INDEPENDENT.json`
  SHA-256 `465aa7ecee4c8b1b31caf140505d5497266a2d34202753ea4fe6fdf97fa9f741`。

- **B64 写入坐标与 FIA 读取坐标分别校验。** 同一活体作业序号 686 的
  32 行中，31 行未拒绝草稿，1 行拒绝一个。GPU 写入位置与已纠正的
  设备长度对应。FIA 继续使用原读取长度，并独立检查访问搜索范围中的
  128-token 块和 896-token 公开页归属。四个 rank 各保留了 64 行模型
  输入，实机通过 32 槽准备和原发布引用释放。最小实测可用显存
  652,771,328 B，每 rank 已知快照与元数据 722,824 B。
  非捕获峰值显存证明缺失，保留执行否决。原同臂 34 条输出逐 token
  一致，跨模式严格否决保留。回执
  `dispatch-BOLE-B64-private-second-split-sequence-coordinates.MOjbutWF/INDEPENDENT.json`
  SHA-256 `a8b875662036fef4b89d2dec4d3d39858b7479ebb679a7806d860b1cb3fe2ebc`。

- **B32 实际接受态两层合并旁路。** Qwen3.8-27B、TP4 的首个实际受保护
  BS32 步四个 rank 各以同一原采样描述核对 L2/L4，各层 32 行均接受四步。
  256 个选中 FP32 状态与原生重放逐位一致，有限值和原发布状态校验保持。
  每 rank 48 MiB 私有输出，量到合并设备事件 0.308–0.337 ms。原 BOLE
  的 34 条响应逐 token 一致，跨模式严格否决保留。候选未写回公开状态，
  原生重放移除次数为 0。整模诊断 109.084 tok/s。可在原路径保留首轮
  递推的两层终态，与现有第二轮重放同帧核对后，再考虑实际移除。
  回执 `twig-B32-two-mature-accepted-factor-pair.VRHPorn8/model-run/ACCEPTED_FACTOR_PAIR_INDEPENDENT.json`
  SHA-256 `14796e2189d283bda26b1157aea942a08de36c6f1d56cc4a772c8349b9dac91d`。
- **DeltaLog 原 ABI 复核。** vLLM-Ascend 0.30 的 GDN 激活在归一化和
  投影前写入 BF16，递推缓存单独传递。已有物理 3 单卡的 FP32 状态优化
  保持 160 步逐位一致，写回从 560 降到 210。原 B1 的 1,536 个值均已
  是相对参考的最近 BF16，最低误差 0.0030743712 仍超过 0.00303。
  现有 ABI 的状态优化无法改变这一输出下界。保留原 B1 和 N16 阴性。
  回执 `v030-deltalog-same-ABI-output-floor-selected-state-CPU.wfkGmhE7/INDEPENDENT.json`
  SHA-256 `488fa1204e13d7e0e95cd710f605c4e37e745de9d6f4135c6638e5e11199c8e0`。

- **B64 FIA 单卡显存组件。** 物理 3 号卡上用同一 B64/32 个有效查询的
  受控输入，对照已发布的直接调用与显式工作区调用，BF16 输出逐位一致。
  CANN 返回最大工作区有效载荷 222,543,872 B。查询阶段的 PyTorch
  增量预留峰值 224,395,264 B，直接调用 81,788,928 B。显式工作区
  已分配后，执行阶段的 PyTorch 增量预留峰值为 0。该组件独立计量
  FIA，整模还需编译图、CANN 非分配器内存及 HCCL 证据。
  回执 `queue-BOLE-B64-FIA-workspace-physical3.awd3VuUW/INDEPENDENT.json`
  SHA-256 `355aa845bc9bcf35ad2d1692690ba9eacdaca8407633265d8a77d28907533b2d`。
- **原生 MTP1 的 6400-token 公共调度诊断。** 真实 PIECEWISE 启动
  在 KV 分配前被旧 4096 配置检查拒绝。rank 0 同时记录 13.71 GiB
  可用 KV，按四舍五入上界 13.715 GiB 和实际每页 15,597,568 B，
  至多 944 页，低于原 949 页余量门槛。未取得 6400 整模速度。
  第一错误回执
  `native-MTP1-6400-stock-PIECEWISE-KV938.oZ2N22Mi/model-run/FIXED-KV938-PREALLOC.json`
  SHA-256 `cf2cfd41e6b76bc4e73f3a02ada08b724c422db43c22fb2fe9f30ff297995a00`。
  核对自有进程组及启动标识后结束该失败启动，MAIN 退出 3 并释放物理卡。

- **B32 两层首遍状态保留的实机局部正证与容量否决。** 首个保护步四 rank
  共 256 个宽四逐位状态一致。八个 rank/层设备事件中，原第二遍递推加
  选取中位 0.86921 ms，首遍状态选取中位 0.17629 ms。原第二遍均实际
  执行。诊断的私有 228,065,344 B 缓冲留下额外已预留内存，rank 0
  下一次只余 143,872,000 B，低于原续步 159,383,552 B 约束。
  第二步和之后新提议均被拒绝，原生排空完成。原 BOLE 仅 25/34 原始
  序列一致，整模验收不通过。下一项用单个 24 MiB 临时缓冲验证第四步
  终态，保留原续步约束。局部同帧回执
  `v030-B32-L2-L4-first-native-effective-stage-frame-and-capacity-CPU.Emz5nZOl/INDEPENDENT.json`
  SHA-256 `03c87468dc6b3ba7445b9559408b490fd6b0fa586f6c87e9e23709cda542a585`。
- **B64 完成四 rank 的本机真实前态封存。** 同一实际代际得到完整 B64
  输入、FIA 使用的元数据、原始 MTP 缓存前态以及原操作后的选中结果。
  原 BOLE 34 条输出逐条一致。数据仅保存在目标机本次所有者目录。
  独立通过本 4-rank 采集与引用校验，未用其执行私有回放或评定整模
  峰值。回执
  `dispatch-BOLE-B64-private-second-local-prestate.HRH2Jrr2/CAPTURE_INDEPENDENT.json`
  SHA-256 `d14fd9d3dbe40ab18e1cfad7d88d946c02d389a54ef0c63259c35889536c1dbc`。
- **原生 MTP1 的 4864-token 公共调度诊断。** 真实初始容量四 rank 均
  测得 950 页，通过原 949 页余量并分配固定 938 页，PIECEWISE 就绪及
  四项准备请求通过。实测 cohort 在原 4096 配置比较处拒绝，32 项已
  收到、0 项进入原队列，未获得性能结果。必要的诊断接入需用同一签名
  标量核对 live cohort 守卫，保留原加队列顺序、模型、容量及数值门槛。
  失败所有者 `native-MTP1-4864-stock-PIECEWISE-KV938.WRTrkVNu`。

- **4864-token 原生公共调度的实机完整对照。** 校验同一签名标量在原
  AsyncLLM 入队之前被实际采用。32 项测量各输出 512 token，出现 86 个
  真实 mixed 步超过 4096 context token。对照测量的实际 context 总量
  均为 532,480。mixed 计时 94.519→91.518 s，步数 147→118。
  相比封存的原生 4096 对照，吞吐 126.071→129.877 tok/s（+3.019%），
  TTFT −2.380%、TPOT −1.135%、E2E −1.674%。与该对照只有 19/32
  测量序列加 2/2 预热序列逐 token 一致，保留否决。原附加配置的完整
  字典比较也记录否决，实机字典中包括编译器注入的原生编译配置。以上
  为公共调度诊断。首个比较器的隔离 Python 参数隐藏了其同目录导入，
  使用原脚本模式只读恢复了同一实际作业，未重新上卡。
  回执 `v030-native-4864-live-cohort-corrected-reader-CPU.1Gjb9Hf1/BUDGET_PAIR_INDEPENDENT.json`
  SHA-256 `8fc59d8e62618bae8db557f93779f517f5244617caf52ba778ad6392c5e6b62f`。
- **B32 第四步终态独立缓冲的局部正证与续接否决。** 两个实际观测帧
  覆盖全四及混合接受，504 个有效深度四的 FP32 状态逐位一致，ACL
  临时页由原设备 fence 后归还。诊断持有每组原生选中 Torch 张量直至
  全部层结束，改变原分配器生命周期。rank 0 下次接管少 10,680,536 B，
  只运行 3/10 个保护步、原 BOLE 仅 22/34 条一致。改版在组内比对，
  参照张量沿原组边界释放。保持原容量闸门及独立逐位验收。
  回执 `v030-twig-terminal4-isolated-lifetime-veto-CPU.R86e5JTd/INDEPENDENT.json`
  SHA-256 `5a18cff9e2ef9e35e7b727afdab83b81f4a6b356bd2b657a5167affaa353ed6d`。

- **B32 第四步终态组内旁路完整通过。** 新所有者在原分组发布前核对
  当前原生等价的 FP32 视图，无跨组 Torch 状态引用。实际 TP4 保持 10 个
  保护步、5 次原生排空、原有写回及 34 条同臂响应逐 token 一致。两帧
  分别验证全四接受和混合接受。跨模式逐 token 否决仍保留。本轮移除原生
  重放次数为 0。后续只对确证全 32 行均接受四步的帧试用设备内终态写回，
  任一短接受整帧沿用原生重放。回执
  `twig-B32-L2-L4-terminal4-group-lifetime-shadow.OYQTUZB5/model-run/TERMINAL4_GROUP_LIFETIME_INDEPENDENT.json`
  SHA-256 `2d6b95cb3bf1cbf263867cb6a7dd8a1187ffe075a4ba3b3f8c00e45aad8307c4`。

- **B32 实际跳过两层原生重放。** 在全 32 行均接受四步的首个保护帧，
  四个 rank 的 L2/L4 均直接使用第一次原生递推的第四步设备终态。
  实际省掉 8 次采样后原生递推，目标数据没有往返 CPU。真实第一轮
  递推和选中状态签章、原 FP32/BF16 分组写回与读回验证保持，混合
  帧按原生重放。10 个保护步、5 次排空和 34 条同臂响应均通过。
  每 rank 的设备拷贝及原签章检查墙时 1.714–1.831 ms，主机保留阶段
  调用 2.463–2.724 ms。整模诊断 107.793 tok/s，仍低于原 BOLE
  108.380 tok/s。现有跨原生 MTP1 的严格否决保留。下一项先消除
  新增设备拷贝开销并保留原判据，之后计量实际接管收益。
  回执 `twig-B32-L2-L4-width4-device-elision.UWBVakMw/model-run/TERMINAL4_DEVICE_ELISION_INDEPENDENT.json`
  SHA-256 `443efddea4de2a40c735ed20983dc6a6287cc2cabf77fed914b8875d256f5b7a`。
- **Q4 单个 N128 前缀的真实现有图资格。** 四个 rank 在同一保护帧
  核对一个已捕获的原生段、五项 token 或权重地址及视图、L0 首个
  GDN 的四项实际入口张量。48 层原保护回调及 34 条同臂输出保持。
  只读核对通过。仍需独立验证当前图回放、首个原回调消费以及全组
  结果。地址回执
  `twig-Q4-released-prefix-ACL-positional-bind.f7DBf7Dw/model-run/PREFIX_POINTER_INDEPENDENT.json`
  SHA-256 `e27de86327502af53e1b9d4877b8d71d867f96ac754f2f2f92cc92d8476dfee5`。

- **B32 四步终态零拷贝单卡正证。** 在物理 3 号卡，两块 24 MiB ACL
  状态的借用视图与原 CCE 输出缓冲持有相同的真实 NCHW 格式和连续
  布局。整数视图地址保持，由 ACL 所有者在原设备同步后统一释放。
  原分组 FP32/BF16 写回读回逐位一致，检查 12,582,912 个 FP32 元素。
  同卡原拷贝与借用视图保留相同检查，组件耗时中位数
  0.855925→0.363295 ms（−57.555%）。真机整模接入和吞吐增益待验。
  回执 `twig-width4-raw-view-layout.physical-3.4L9Mcpct/INDEPENDENT.json`
  SHA-256 `611804feb7d8021af6f75d21e228e6f99eac56c9f69edbd480396819ba678a8c`。
- **B64 恢复原逻辑映射与私有重映射的同所有者对照。** 四个 rank 使用
  真实前态和同一原生 AOT 键，分别还原原逻辑位置/6566 tiles 与旁路
  位置/6601 tiles。每个 rank 的实际 8,192 个 K 与 8,192 个 V
  BF16 元素在两臂均与原生写入逐位一致。两臂隐态分别有
  87,067/163,840 与 87,530/163,840 元素不同，保留严格否决。
  整体差异在原逻辑映射上也存在。隔离实测的分配器增量与物理快照
  按原报告保留，执行精度和整模峰值仍待证明。
  回执 `v030-B64-address-map-pair-corrected-reader-CPU.QkAUm6zj/DETACHED_ADDRESS_MAP_PAIR_INDEPENDENT.json`
  SHA-256 `7b10480044e80242929917270d30be9cf35f1ac0f4c0df1e1bc89ef67194c5f9`。
- **Q4 单段 P0 实际试验阻断。** 修复宿主隔离模式的同目录导入后，四个
  rank 确认当前 65 个预热编译分区。在本次同进程中未通过一个完整
  相符捕获项的独立闸门，未调用实际图回放。保留原始前向、10 个保护步、
  状态判定及跨原生模式读回。回执
  `twig-Q4-single-released-P0-host-bound-replay.PXSN7lEq/model-run/ACTIVE_PREFIX_INDEPENDENT.json`
  SHA-256 `978f808bdbcc219d3a95f43f1423533e8e300d2fb9e5de0c0a7303aee60dfc19`。

- **B32 两层零拷贝整模接入通过。** 首个全四保护帧四 rank 实际省掉
  8 次原生采样后递推和 201,326,592 B 设备内拷贝，使用已有 ACL
  状态的组内非持有视图。实际 FP32/BF16 发布读回、原 10 个保护步、
  5 次原生排空、短接受原生回退及原 BOLE 34 条响应逐 token 一致。
  现有原生 MTP1 跨模式否决保留。借用视图及原签章检查墙时
  1.854–2.037 ms/rank，原拷贝路径诊断为 1.714–1.831 ms/rank。
  整模诊断 106.884 tok/s，未得到吞吐提升。计划分别计量原采样前
  签章检查和原采样内等待，避免将组件配对收益用于整模结论。
  回执 `twig-B32-L2-L4-width4-qualified-raw-view.zTvX8efS/model-run/TERMINAL4_DEVICE_ELISION_INDEPENDENT.json`
  SHA-256 `7fa35d8975b1bdd610f225954940890eae658858145504150abfd6fb8c7133b2`。

- **复用采样前状态读回的整模结果。** 全四帧四个 rank 各省去一次真实
  采样中状态读回。每 rank 的采样检查局部 1.854–2.037 ms 降为
  0.415–0.494 ms，准备迁移至前向增加 1.737–1.915 ms，原采样前
  合并读回 0.700–0.756 ms。只增加 136 B 整数元数据。原 10 个保护
  步、34 条同臂响应和实际状态均通过，跨原生模式逐 token 否决保留。
  整模诊断 106.967 tok/s。范围保持有限，现有局部计时不支持扩大。
  回执 `twig-B32-L2-L4-borrowed-forward-seed-status.1XvLjSfR/model-run/TERMINAL4_DEVICE_ELISION_INDEPENDENT.json`
  SHA-256 `ba74b140c84e78e61a3b38b1bc794316b1033854b87046f227dfb16a82951d76`。
- **Q4 的首个 N128 分区在真实 TP4 中实际回放。** 修复前的实机注册
  表回读确认原返回为七项 list，保留原 Tensor 存储别名及标量契约。
  四 rank 实际仅回放第一段，外层仍为 NONE。原 L0 GDN 消费相同已捕获
  的四个地址，其余 64 段、原回调、状态门槛和 34 条同臂响应通过。
  相比历史相同编译控制的诊断，首个保护步 1740.58→1661.39 ms，
  前向至采样 470.780→467.477 ms。整模单次诊断 105.845 tok/s，
  跨原生模式逐 token 否决保留。首段实际回放与全链加速分别评估。
  回放回执 `twig-Q4-single-released-P0-seven-list-ABI.0GgO3tVW/model-run/ACTIVE_PREFIX_INDEPENDENT.json`
  SHA-256 `76a6db7db699d52bb9d8d7262d4ef2fd19609fe860077e12fa84e577cbeeb511`。

- **直读比较的单卡精确收益不足以扩大。** 物理 3 实测直接读取原
  FP32 和 BF16 缓冲，逐位覆盖 12,582,912 个 int32 和 983,040 个
  int16，保留原始 scatter、签章和最终读回边界，负例通过。完整组
  中位数由 1.751905 ms 降到 1.671985 ms，下降 4.562%。按最新实际
  10 个保护步假设全部 23 个成熟组复制这项收益，整轮只省约 18.4 ms。
  当前原生普通解码不经过该发布组。停止扩大这项单点修改。
  回执 `twig-B32-direct-mature-check.physical-3.GyfFMRlo/INDEPENDENT.json`
  SHA-256 `16fa3219a2dca03a9e7d970967e22f351047687a2e67d2d108534d0e59c75437`。
- **Q4 的第二个编译分区完成实际注册与地址核对。** 首段仍在四个 rank
  实际回放。原 L0 GDN 执行后，第二段在原 PIECEWISE 注册入口发现
  同一图、池、描述及 list ABI。第二段按原编译执行，两次原 TP HCCL
  保留，原 L1 消费同四个地址。原 BOLE 34 条同臂响应通过。
  跨原生 raw 门槛仍否决。第二段实际回放留待四 rank 在 HCCL 前共同
  准入的下一次验证。
  回执 `twig-Q4-original-P2-passive-with-active-P0.RZOjpOJY/model-run/P2_AFTER_ACTIVE_P0_INDEPENDENT.json`
  SHA-256 `866ff170b48e34d1adba6329d443ec8d6aee4ee9e8632f25fbc510ba3f5dee7a`。

- **Q4 的两段实际回放保持原 BOLE 同臂。** P0 与 P2 在原外层
  NONE 下分别在四个 rank 执行。P2 两次 TP 集合通信由同一准入决策
  覆盖，原 L1 消费图输出地址。原状态和 34 条同臂响应通过。
  首保护步前向在相邻被动 P2 对照中为 529.318→461.332 ms，在较早
  只回放 P0 的整模中为 467.477→461.332 ms。整模单次 108.264 tok/s，
  TTFT 53.396 s、TPOT 171.006 ms、E2E 140.780 s。跨原生仍为正式
  请求 20/32 和预热 2/2 逐 token 一致，保留否决。
  回执 `twig-Q4-released-P0-P2-local-two-segment.nFI4SS6i/model-run/ACTIVE_P2_AFTER_P0_INDEPENDENT.json`
  SHA-256 `2133bc9d4473943107d66965a08921d74c6b211b0d19d651def4ebf8f0c6afd0`。
- **B64 首个 FIA 边界已实际收窄。** 四个 rank 唯一的实际调用指令
  分别记录原 Q 和实际 BF16 返回，34 条原输出完整保留。物理 3 对
  真实 rank1 使用同一实际 Q 和可读 KV 内容，在两种顺序比较 6566
  原块、6601 原块、6601 迁移块三组。全部逐位等于原返回，范围是原
  默认 FIA 与这个观测形状。独立三组对照 SHA-256
  `159d8628147ba0d8b1ccd8b7b7e8e0d563ef1bd1c8f43cad9e5f52c2afefeee7`，
  四卡原边界 SHA-256
  `4f39ef4e238444228cc333f759d019df9f7edf910ec61c3c294a5eab4a6ac990`。
  下一步核对真实私有整模第一个层内分歧发生在 Q 还是 FIA 调用后。
- **公共原生 Q/K 归一化组件实际通过。** 物理 3 的四种实际输入尺寸
  全部 Q/K/V 逐位通过，去掉两个输入复制后该组件中位数
  0.437–0.442→0.305–0.309 ms。覆盖原生 K2 的候选属于公共优化。
  整模效果待测，保持与 BOLE 接管增量分开。
  回执 `qwen38-ordinary-Q2-flat-qk-norm.physical-3.PC76aqAo/INDEPENDENT.json`
  SHA-256 `51d4146f77176ba0e3b0e08eba75936039daf2056861975df20d8c7387156dac`。

- **公共原生 Q/K 归一化的四卡同窗口对照。** Qwen3.8 27B 按
  32K/512/BS32 实测， 34 条输出逐 token 一致，所有服务端迭代几何相同。
  128.5585 对 127.4535 tok/s（+0.867%），TTFT −0.023%，
  TPOT −1.034%，E2E −0.594%。同栈历史对照的 +1.973% 记录为诊断。
  该项与 BOLE 接管净收益分开。
  同窗口回执 SHA-256 `a0ade5b4de255dde05e0c98448c89df206de1a1d70c8f89699f779fe1434a146`。
- **混合预填充的 V-only 单卡停止扩大。** 物理 3 的真实数值和
  原 Stable-ABI 通过，整层中位数 1.553055→1.57352 ms。
  独立回执 SHA-256 `835c1ae3fa6b1aa35cdf9cb5d3f05b5524da8cb0021b9aa87510dac23131110c`。
- **B64 私有回放逐位否决仍有效。** 独立四卡原块和迁移块均完成。
  两组的真实第一个有效 Q 与原 FIA 返回逐位等于服务内原生见证，
  保留原 K、V 写入证明。两个整模末隐藏仍分别有 87,621 和 86,943
  个 BF16 字不同。该结果排除所见 FIA 边界，下一处核对实际编译
  拼接点的门控、FIA 目标视图及残差。原比特门槛保持。
  回执 SHA-256 `3a4fe20758fdc011278a6d39cdad1e27581c453df1acb1312df21173d1b618ed`。

- **公共混合预填充 Q/K 继续在组件阶段关闭。** 物理 3 的真实
  T3584 组件逐位通过，典型和敏感输入的每层配对中位节省分别为
  0.075205 和 0.073495 ms。现有实际几何全覆盖的条件整轮节省约
  0.42 s。所用 910B4 配置为 20 个 Cube 核组，发布版 H/O 重叠
  在此几何要求至少 24 个，记录为未准入。
  组件回执 SHA-256 `e16ca54deb098dad64073f4179bf1d5a15d7e3dc5cb401027d04756c144f3934`。
- **B64 首个 FA 后的拼接输入逐位相同。** 四个 rank 按实际解释器
  CALL 210 记录 32 行注意力目标、门控和残差，已定义的门控和残差
  填充也一致。未定义的注意力填充留空，末隐藏逐位否决保留。
  回执 SHA-256 `d5011f0b5e2642823ef11842abb4746c3213367a346b3593c0e666ea3ccd4eaf`。
- **B32 实验启动加速通过。** 原启动器签章漏记 Torch 为原生子进程
  补设的默认缓存路径，真机 rc3 后按发布源码修复。新入口在四个 rank
  实际加载了八个签名 AOT 文件，保留原 34 条同臂输出和 10 个保护步。
  同配置历史对照 EngineCore 初始化 81.88→57.97 s，编译子阶段
  53.74→35.88 s，MAIN 准入至首个预热请求 199.782→182.003 s。
  这些数据用于缩短后续实验启动。独立读回根据发布版阶段路径复核，
  保留旧读取器否决。回执 SHA-256
  `b32b0001da72e6a45b0a012160e180573df93a3a36c63ff2d93610dbbc76a273`。

- **原生 MTP1 混合设备时间线通过。** 两种实际 3584 上下文形状分别
  与 B16、B24 解码混合，取得八份 CANN 9.2.1 设备跟踪。同配置无
  profiling 原生对照的正式 32 路和预热 2 路全部逐 token 一致。
  按 rank 的形状区间并集，设备跨度约 649–671 ms，GEMM 252–259 ms，
  HCCL 148–171 ms，FIA 77–84 ms，GDN 52–54 ms，未占用约 19–21 ms。
  算子家族可能重叠。采集开销和 CPU 离线导出都保留独立记录。
  回执 SHA-256 `9b04ce87567bf30d4d2a72cfb0021587be7ad1a9432103ab1ef5ac0cdfa199b2`。

- **纯解码按实际接受 token 查读。** 原 BOLE 10 个受保护 Q4 步
  输出 1,269 个实际接受 token，前向至采样 3.010 ms/token，
  采样与回放 8.107 ms/token，结算 0.058 ms/token。本地引擎
  合计 11.188 ms/token。相同 TP4、KV938 和负载的原生满批 Q2
  有 108 步，按逐步接受量可证边界为 1.554–3.109 ms/token。
  保留原 20/32 和 2/2 的跨模式逐 token 否决。独立回执 SHA-256
  `3b4a8420fadc8b62d702f16fa3a9143f9c6aaee1f33f8fc8f20199ba3c5cb498`。

- **发布版 BF16 MatmulAllReduce 四卡组件按原门槛否决。** 同一
  TP HCCL 组，实际 L20 的权重 K 分片，输入使用两种真实几何的生成
  向量与强抵消样例。相对原生 GEMM 后原地 HCCL，M3616/3632
  注意力输出投影设备每次节省 0.167–0.169 ms，MLP 下投影
  0.574–0.576 ms。普通投影每 rank 有约 615–654 万个 BF16 字
  不一致，强抵消样例 769–990 万个不一致，停止默认融合整模接入。
  独立回执 SHA-256 `fffdd697c067ad94c52126c5511e8b521ba033057389b0c2ac4559f501d49821`。
- **保护步采样回放重复的证据边界。** 当前每 rank 每保护步确有
  1,329,152 B 的额外 Q/K/V/g/β 读回和 10 次复制调用。真实历史
  242.65–248.44 ms 的外围时间同时包含更大的终态读回，无法用于
  单独计价。保留现有验收，暂无整模收益依据。
  回执 SHA-256 `749d86497b92682fa02e5807d104be4b0fde2a03593a014005303bd47efe4d9c`。

- **B64 最终 MTP 编译分段的真实隔离模式对照。** 四卡使用同一
  已加载分段、五组实际 BF16 权重、32 行真实有效操作数和单独清零
  的诊断填充。在同一 Worker 完成 CAPTURE、PIECEWISE_REPLAY 和
  NONE。只读主机快照保留回放结果，额外执行未触及服务缓存。
  每 rank 的 163,840 个 BF16 中 83,496 个不同，首个差异为
  row0 word2，最大绝对差 0.5。原始 34 路输出保留。这支持隔离
  形状下的模式差异，现有严格原生整模验收保持。
  回执 SHA-256 `33697a20ef9cc20505b92eddcfd1ea03371ca02b620b0647c4b8b240563f34a5`。

- **原生入口与 gate/up 整模布局回执。** B64 自然入口在同一相位
  四 rank 的图地址、实际私有存储槽位/跨度和资源检查通过，原有
  34 条同臂响应保留。私有前向仍需真实调用前准入及工作区界限。
  回执 SHA-256 `2071cdfb59819f3520d908d9c72454d4d30d099379b779dc17d137f6408bb8de`。
  gate/up 布局单卡两种形状逐位通过，真实每次约省 0.208 ms；
  TP4 只变更真实注册类的 64 层 gate/up 权重，256 份实际权重
  全检、KV938、原生 34 路和全部批次几何通过。相较历史原生的
  吞吐增幅 1.269%；相较较近同配置原生对照 127.454→127.671 tok/s
  （+0.171%），TTFT −1.501%、TPOT +0.262%、E2E −0.506%。
  实测混合阶段约省 1.249 s，纯解码差异抵消了大部分整轮收益。
  较近对照独立 SHA-256 `dd2aeec22c7d338faa3e5fe8c6d8ac1382ba91077966f8f326fdea4bc79c3d14`。
  单卡报告 SHA-256 `dc65a11f32551deb49e819a028f0e59cb9ae29d293a678b3d74ce60e0a563f7c`。
  首次整模因上游基类匹配不等于发布版实际注册子类而退出，关闭时
  仅停止了经 PID、启动标识和会话确认的本作业进程组。

- **原生公共 Q/K 与 gate/up 同时启用的四卡结果。** 同一较近原生
  对照，TP4 KV938 在固定 32K/512/BS32 下全部 34 条响应逐 token
  一致，实际迭代几何相同。吞吐 127.4535→129.7553 tok/s（+1.8059%），
  TTFT −1.7708%，TPOT −1.8294%，E2E −1.8039%。该组合用相同冻结
  栈和对照单独测量，供后续 BOLE/原生公平配对时共同使用。
  独立回执 SHA-256 `735073d77b33d535babcd24170f90434addd7f53b3183581dd39f81bb1569c95`。
- **FIA 当前形状的工作区查询组件通过。** 物理 3 的真实 rank1
  私有图块，用推理镜像内 CANN 9.2.1 在设备工作区分配前查询出
  79,692,800 B。查询前后无观察到的设备或 Torch 增量，显式执行
  的 49,152 个 BF16 字全部与原生一致。执行时没有新的 Torch
  分配峰值，驱动前后快照仍见约 27.3 MB 的额外变化。
  该数据用于当前形状的准入资源计算，四卡现场工作区上界另证。
  独立回执 SHA-256 `d6e2f1a91df7384c4964653f32c28217b0c6194d5f941940c3e0fc266e17b048`。

- **B64 四卡当前帧工作区查询通过。** 在原生 [0] 之后、内联 FIA
  之前，四个 rank 各查询得到 79,692,800 B。当前投影图块与原调用
  后的实际槽位证明一致，原有 34 条同臂响应保留。查询未分配注意力
  工作区，原输出未使用候选分数。独立回执 SHA-256
  `30dd2a82f196fea6e1272e9bfeea2b63fb960d62a303beca1aa17358a04d25f8`。
- **上游 RecoverSSM 的复用范围。** 发布后合入的 Ascend 验证
  算子在目标 910B4 工具链离线编译通过。默认的 align BV32 和 none
  BV64 提交配置超过片上容量，align BV8 能编译但会将该批量的程序
  数从 1,536 增至 6,144。原算子用已舍入 BF16 β，上游验证器用
  FP32 sigmoid，不能沿用原逐位门槛。未切换运行版本。
  独立回执 SHA-256 `034f09c7207a957f1e5cb5bf6584de0c9bef691b84f183d6db2b733991453582`。
  [官方算子](https://github.com/vllm-project/vllm-ascend/pull/21568)。
  [官方框架](https://github.com/vllm-project/vllm-ascend/pull/22045)。
- 真实 KV938 的逻辑 Mamba 块为 896 token，32 次生成期边界触达均
  由现有原生 width2/3 路径处理。当前 320 个 BOLE Q4 行未触达。
  若延迟提交，上一轮待恢复状态需在原生缓存对齐拷贝、混合预填充
  和槽位复用之前恢复。独立回执 SHA-256
  `9c199d85821114066492f4488b169388868efcbcf3906efcf617f4a3492f27b5`。
  [上游前缀缓存提案](https://github.com/vllm-project/vllm/issues/71747)。

- **BOLE 四卡同帧 FIA 对照通过。** 原生第二次前向的第一部分已
  完成原写入，候选通过实际 CANN 9.2.1 显式工作区在独立相邻页中
  计算。每 rank 的 49,152 条 BF16 逐位通过，后续原生图仍使用原
  输出，原有 34 路同臂响应有效。原先两次尝试分别由可选调度记录和
  一、二次共享图体的调用来源误判拒绝，现有通过回执已固定真实调用
  点和四 rank 资源、输入及输出。下一步验证在这个调用点只执行候选
  评分并保留原 K/V 写入流程。
  独立回执 SHA-256 `5e9de5d2147aa2a54a35df0e8b3935ca48316cc14a6155d869d3a0fde9f442b6`。

- **BOLE 四卡真实替换单次 FIA 得分。** 原生第二次前向的选中调用
  每 rank 实际执行一次显式工作区 FIA，默认得分调用计数是零。普通
  首次前向、原生 K/V 写入和后续图的目的缓冲区均按实际入口核对。
  全部 49,152 个 BF16 字每 rank 逐位通过，同模式原生的 34 路
  各 512 token 与当前整模输出完全一致。实际显式得分 3.48–3.74 ms，
  私有图块搬运 3.41–3.64 ms，含同帧验收诊断在每 rank 49.68–54.68 ms。
  当前证明限定在该次得分，跨原生模式的严格结论仍未通过。
  独立回执 SHA-256 `bd465edc0bd683bfed2b07998dd3060aee2defd5fea2a4dfda2bfb8b9c3580d1`。

- **FIA 热态配对和 Q4 草稿图的实际范围。** 单卡原投影下 16 组
  AB/BA 校验全部逐位相同，显式工作区算子的热态设备耗时成对中位数
  只少 0.00717 ms。查询及报告另计。四卡序号 725 的原生实时评分
  耗时为 1.370–1.386 ms。相同运行中的序号 689，目标前向为
  EAGER，三次草稿实际调用 PIECEWISE N128，原生 FIA 的有效行数
  分别为 128、32、32。后两次确有 96 行填充。现有 N32 入口仍需
  验证生命周期、逐 rank 参数和输出缓冲区。该运行的 34 路同模式
  原始输出完整，跨模式严格判据仍未通过。
  热态配对、四卡草稿和原生评分回执的 SHA-256 依次为
  `77526d8fcd254f944765573f2f67baffa71a751088cfe0ac6982422c12bac380`、
  `65044c822828292ab6c432d054b1c6077d35836c68dea596fe2ecf8e45b9ec47`、
  `6617058c4f9694bd082d287caa310ea2705533c71416d1f8f44a650e82eb13ca`。

- **混合投影的高覆盖筛选。** 物理 3 对五种实际 BF16 投影权重
  及消去构造比较 ND 与 NZ。代表形状及消去构造逐位通过，只有 FA
  QKV 在两个代表形状均呈稳定双顺序提速。把符合条件的变化按各
  实测形状频次相加，约为每混合步 2.26–2.65 ms 的组件估算。
  独立回执 SHA-256 `801b7d52e1e725404695e0913f876ccaf9f74a588c45b6662c2698d1bd95c03a`。
- **两段行并行投影的归约拒绝。** 实际四卡 M3616 本地拆分和原生
  投影比较，每 rank 的 18,513,920 个 BF16 字全相同。在相同归约
  输入下，原生全形状重复归约有 3,090,600 个差异字，分段串行归约
  与首次原生有 6,342,886 个差异字，四 rank 结果一致。异步和性能
  环节均未执行。初次组件漏接了服务 Worker 的 HCCL 组选项。
  按实际 Worker 选项复测，原生全量归约同地址同步重复仍有
  2,608,118 个差异字，不同地址重复有 3,092,384 个差异字，归约
  前逐位一致。真实两类混合批次的八份设备时间线也确认是非图回放
  HCCL。组件使用真实权重和构造激活，真实服务未保存该归约的原始
  操作数和结果。关闭该组合。两次独立回执 SHA-256 为
  `b29ac0b8a33e0cb21ce4200e86c143fbbbd5cf4819e7df2fa5fcd793d0260f0b`、
  `4f98ff2ee988a8a47403fa069a3bd8f20dc4547fa0555182df8a410dca85b563`。
  时间线核对为 `20644eb6073498ef6911466184940bf9e9cf2ccdfd7dff41dfc5e10087005365`。
- **DeltaLog 接入覆盖核对。** 冻结原生和当前 BOLE 两臂各有
  147 个混合步骤，均含 Q2 解码，两臂各自唯一的纯 Q1/B1 位于结尾。
  当前选择性刷写没有连续命中范围。把原生 FP32 选槽转置并入读写，
  在真实 48 层设备时间线外推的理想上限约为每轮 0.196 秒。
  保留原 N16 和 BF16 输出判据。
  独立回执 SHA-256 `0d7abf388691f8f922295406cc853ad90cd70178c26bb1d4d21aa286d422c937`。

- **共享注意力前缀的真实页。** 四 rank 的原生 Q2 草稿中，每个
  请求的前 126 个物理页相同，对应 16,128 个位置，且分成五段
  连续页；尾段互不复用。当前 FIA 的共享前缀 ABI 排斥分页组合。
  CPU 反例表明已舍入的两段 BF16 输出和 LSE 不能恢复原单次
  BF16 计算结果。没有为该组合提交设备工作。
  独立回执 SHA-256 `099c4f411cb0278a960e7777e2178ecfe33acf082aab478b771f271ff43efecd`。
  [官方接口](https://gitcode.com/cann/ops-transformer/blob/master/attention/fused_infer_attention_score/docs/aclnnFusedInferAttentionScoreV4.md)。

- **两帧 Q4 分段设备时钟。** 初版观测器在真机误判 AOT 的直接
  调用者，三段全部拒绝。屏蔽设备回归重放已签名的两层真实包装，
  修复后四 rank 的 689/690 均取得实际三次草稿时钟，保留原
  34 路同臂原始输出。后两次完整草稿合计 6.010–6.654 ms，两次
  前后图段合计 2.085–3.839 ms。N32 前段输入地址可对应，但其
  输出与当前 N128 输出重叠。尾段地址不对应，整段都缺少可复核的
  捕获标量或类型输入。已有图没有可安全直接复用的接入口。
  独立回执 SHA-256 `beaaf5408f431b843313898b87a0ff2246a772accb606606640f3aaf58ba655a`。

- **真实混合 FIA 的分段判否。** rank 1 的 L23 在原生调用保留
  3,584 预填充 token、16 路 Q2 解码和原分页 KV 的一次真实打分。
  34 路同模式输出及原数值检查通过。单卡回放的原生单次 FIA 对
  5,554,176 个 BF16 字全部逐位重现。发布版分段 TND 在同一输入
  上的预填充逐位相同，解码 49,152 个 BF16 字中有 1,269 个
  差异。因此未进计时。所有输入原始数据仍在目标机。
  原帧、单卡回执 SHA-256 分别为
  `8ea3c32b1b16ae8921a31242e4106ce3559c0c0406d92d7593b66cbde347cdb8`、
  `ddb391b5fd356249c2339e422eba02add7bbb8c08e6114cd5ae45024fd8e2553`。

- **同帧零拷贝单查询 IFA。** 在真实交错 KV 上按双倍页号
  保持原页地址。CANN V4 工作区查询通过，请求 23,213,056 B。
  原生整帧同样逐位重现。连续 BSH 视图的单查询解码与原生解码
  比较，同样的 49,152 个 BF16 字中有 327 个差异。未执行混合
  候选或计时。独立回执 SHA-256
  `76cf9e1add8c377bfa2c8bd46baeb14ad441287df7b50f7337246a7bafc8a64a`。

- **BOLE 原生递推记录与选择重放。** CANN 9.2.1 编译的 A2
  候选以真实 L0、rank 0、B32/Q4 数据通过独立单卡验证。首轮
  直接提交返回非有限值。同一共享库排空主机队列后，两个提交
  入口均完整写回，BF16 196,608 字与留存原生逐位一致。
  实测重新取当前流句柄后，接受深度 1–4 的每组 6,291,456 个
  FP32 字与原生逐位一致，独立 FP64 原门槛及未选状态通过。
  六轮中位设备耗时 0.83952→0.38283 ms，配对下降中位
  54.89%。含提交及完成等待的主机中位耗时 1.658→2.532 ms。
  当前只覆盖单次算子，待接入原生任务队列和验证真实服务状态。
  独立回执 SHA-256 `d72ded691b34f85259a151f539385d585123ecdfc2cdb97e65063f6abc6317cf`，
  同共享库写入复核 SHA-256 `7bdace79c6c72a319242a1a09b3879e47e58667e4cdf93efd5b4b51f1bc35689`。

- **BOLE 递推队列提交通过组件复核。** 同一 A2 内核接入
  TorchNPU 队列。使用实际 B32/Q4 真帧，六个选择用例保持全部
  BF16 和原生 FP32 逐位、原 FP64 判定和 129 个输入状态槽。
  前置异步填充与提交之间没有同步，输出和记录正确。
  六轮原生→候选的设备耗时中位数为 0.82709→0.40363 ms，
  含主机完成为 0.905945→0.517265 ms，主机提交为
  0.516430→0.128220 ms。保持相同队列，只等待计时终止事件。
  当前没有注册到服务或更改生产状态槽。
  独立回执 SHA-256 `d22f11e09e01e50891e022335a73ad1201bb74557ca6d9ce2473453b7fc4150e`。

- **BOLE 真实四 rank L0 选态影子验证。** 首个获准 B32/Q4
  的 worker 序号为 693。候选队列读取原有 33 槽私有初态，
  四 rank 的整批 BF16 输出全部逐位相同。每 rank 的一条真实
  请求通过四个 FP32 检查点和原生采样发布状态对照。原生混合
  路径和发布流程维持，34 路同模式输出通过。整批选中状态的
  下一项验证使用设备比较和紧凑计数，当前未测整模性能。
  独立回执 SHA-256 `f4fe768bfa87fd8a083d5ee5253b0271f95f83855b3ce20940a4d364c90bad57`。

- **BOLE 真实四 rank 全部选中状态对照。** 设备比较器的
  单卡对照真实检出注入的 3 个位差异及 1 个原生参考侧 NaN。
  随后在实际模型首个获准 B32/Q4 上，四个 rank 各比较
  6,291,456 个选中 FP32 字及 384 个计数记录，全部逐位相同。
  现有 BF16 结果、数值判据、原生写回和 34 路同模式输出均通过。
  本轮为只读影子对照。实机全批回执 SHA-256
  `98f4420e1575ca3796768a103afbb464648d4cd4e70d404a1240682f9db15923`，
  设备反例回执 SHA-256
  `b89f48b0347fa2bee319720d688f8683c6c9c30f8df493848c73cd0e97cdbdf3`。


- **2026-12-06 首次真实 L0 BF16 前向接管。** 首个获准 B32/Q4
  为 worker 序号 693。四 rank 逐位核对当帧候选和 CCE 的 BF16 输出，
  通过原路由的集体投票后，真实已安装 GDN 消费候选张量。各 rank 的
  32 路选态对照、原发布字节、原 FP64/状态/分配器判据和 34 路同 BOLE
  流均通过。现有 CCE 见证、原生采样回放和提交均在本轮执行。
  真机独立回执 `twig-native-tape-active-L0-delivery.BARKHpkg/model-run/NATIVE_TAPE_L0_FORWARD_DELIVERY_INDEPENDENT.json`
  SHA-256 `cedc3f05d2e3f7d62555ebcda3826ab36e4511af2547f98327a5ef40969d148f`。
  原生 MTP1 跨模式严格回执仍为 3。仅验证单层单帧路径，性能未获正式配对。


- **两张卡并行通过独立组件复核。** 物理 4 的同输入一遍前向
  逐位匹配现有 CCE 的 BF16/Y/U/P，以及全部四个深度的原生 FP32，
  原逐行 FP64 阈值和无效索引反例均通过。回执 SHA-256
  `00f728cac3d599050aacd8c537e90c3094299988b63384e2c7766c9060b3b342`。
  物理 3 的选态写回在原有 25,165,824 B 私有缓冲区上操作，精确匹配
  6,291,456 个 FP32 字。旧入口误用了对照器的输出文件名门槛，修复后
  原生与候选的两个独立反例均被检出，成功调用的设备端点与 Torch 峰值
  未观测到额外分配。热设备中位 0.41776 ms。回执 SHA-256
  `9a3f91b27975d3debdb4310ad9c500c298e17c9958e2b16855b17c50264a8fc3`。

- **现有捕获前向对照。** 物理 2 上用真实 L0 输入和原捕获类配对六轮，
  每次 BF16/Y/U/P 均逐位相同。现有 CCE 图与一遍队列候选的设备中位
  0.17496→0.32886 ms，候选六轮均较慢，配对中位 +83.68%。
  同步完成时钟的各臂中位为 2.55047→0.37952 ms，但候选只在两个
  配对较快，配对中位 +33.34%。前向替换保留为窄范围正确性验证。
  实际吞吐需要计入相同选态消费和回放。独立回执 SHA-256
  `dc3b1980cecde2d36149a90da2db20fed3351289d064d2b30ee5cd084852729c`。


- **复用已捕获的 CCE 续写因子。** 物理 5 的正例使用同一真实 L0
  B32/Q4 初态，两臂都执行原 CCE 前向。对照臂另外生成 tape，
  候选臂直接读取该 CCE 的 FP32 U 与原 g，按原选态回放相同的
  48 元素 Exp 取逐步因子。U、BF16、选态 FP32 及原数值门槛通过，
  两路独立原生参考的反例也被检出。复用原载体，设备中位
  0.77286→0.54954 ms，六轮均较快，配对中位 −28.86%。
  同步完成时钟只赢三轮，配对中位 +20.06%。当前仅为组件，整模
  仍需真实选中状态发布。独立回执
  `queue-BOLE-L0-original-UG-selected-writer.durlgvp5/INDEPENDENT.json`
  SHA-256 `a8a1f655c449e4172905d3990c20deaace62e9f42bf25a6de599d2fd2499480d`。


- **四 rank 真机 L0 选态发布。** 在 worker 序号 693，四 rank 各比较
  6,291,456 个选中 FP32，复用原载体进入原表决和提交。原本地
  放行数为 32、31、30、32，真实交集 29 路由载体发布，3 路沿用
  原生状态。各 rank 当前预热及写入的设备端点与 Torch 峰值无增长。
  原 FP64、状态发布和 34 路同 BOLE 流通过。初读证将全班次通过误作
  条件，保留其否决；复读在原逐 rank 掩码下独立重验载体和最终状态。
  复读 SHA-256 `b84098194fe96b6bbdde482b72d463cc1c252f0f2700a28a6eab8d5ceb5a13b5`。
  相同实际首帧位置、草稿、全部接受深度和投票的独立阶段比较，四 rank
  的选态组装 78.7962–84.0482→21.1685–22.3048 ms，约降 73%。
  为两个独立 owner 的同位置阶段诊断。阶段回执 SHA-256
  `aca5fc4977e53390fe94aaea3a73a73818379e463065369b34acc257df83b068`。
  与原生 MTP1 的严格逐 token 结论仍保留原否决。


- **四 rank 直接消费原 CCE U/g。** 同一首个 B32/Q4 L0 序号 693，
  四 rank 各比较 6,291,456 个选中 FP32，29 路经原共同表决随原提交
  发布，3 路按原规则用原生状态。观察确认未提交第二次前向、未分配
  tape。原数值、状态与 34 路同 BOLE 流通过，原跨 MTP1 逐 token
  否决保留。首帧组装 21.08–25.01 ms，现有 tape 版 21.17–22.30 ms，
  各为单帧诊断。独立回执
  `twig-native-live-L0-selected-original-UG.9HybucRX/model-run/NATIVE_UG_L0_CARRIER_INDEPENDENT.json`
  SHA-256 `428e3becbc6493d3dcdab034f6d49b31f9052a5a5ff2db42299b2f188547f280`。

- **原生混合布局的实际绑定否决。** 同一 TP4 负载的原生长程及 34 路
  逐 token 通过，混合布局观察文件没有产生。实际发布 Worker 会把
  Ascend donor 的方法绑定到另一个 Qwen GDN 模型类，原观察器在绑定后
  只改了 donor。原否决 SHA-256
  `d14fabc167620fd1f85df7fdc65a67ec172652923156af5a35c4ad1c2c326006`。
  同轮已验证 108 个纯 BS32、T64 的原生 Q2 步。后继在实际
  Worker 模型对象和真实 context 中同时验明混合观察与 Q2 捕获；
  Q2 专用 CCE 及队列在设备屏蔽的精确镜像中已完成编译和加载，
  待真实 stock Q2 输入及状态验算。制品清单 SHA-256
  `5bbeff3d4d1b4adfea74599637f8610faedb3b3832aa317790ccaee87702f180`。


- **原生混合 GDN 真实布局和成对合并。** 修正版从实际 Qwen 模型
  L0 收到 147 个 `NONE` 混合步，均为 spec 行在前的连续布局。
  测量窗另有 29 个 `PIECEWISE` 边界记录，留在原路径。真实代表形状
  T3584+B16、T3584+B24 的 5,554,176 和 5,578,752 个 BF16 字
  逐位通过。各七轮 AB/BA 中位分别 0.45430→0.09940 ms 和
  0.44992→0.09458 ms，原生长程及 34 路输出通过。回执
  `native-K1-mixed-and-pure-Q2-C32.ZfGjjTW2/model-run/MIXED_GDN_CENSUS_INDEPENDENT.json`
  SHA-256 `b80994af8098f5c51ca01007e09cd99cc5c2b1b6bdcd09b6cada1c1d9763665a`。
  同轮纯 Q2 四 rank 确实到达目标调用，但原始张量 ABI 检查拒绝，
  未写 RAW。独立否决 SHA-256
  `afe8a47570950ed27579f1b9ecbf9d51a8070a0f3d3cb1ca443f5727d416527e`。

- **连续首帧通过与续帧准入回退。** 帧 693 的实际四 rank 选态及
  原发布通过，原有暂存区已释放。帧 694 在候选检查前沿用原生路径。
  四 rank 实际续帧可用显存为 334,352,384、396,324,864、
  398,659,584、396,812,288 B，原续帧门槛为 159,383,552 B。
  原扩展错读首帧凭据。保留双帧否决 SHA-256
  `bde94682fb7fe69d2fb6b15fdf05c296145f24fe69728d23c89e35c254e52125`。
  修正版验证当前帧类型、原续帧预留、真实前态和两次暂存区边界，
  CPU 真实回执回归 SHA-256
  `7e07143a16aef9e34ea628a12755540989af38bd1a42937043f6d6eefe22f7dc`。


- **原门槛下的连续两帧真机发布。** 匹配原续帧准备回执后，实际
  693、694 两帧均由四 rank 的原 CCE U/g 选态。每帧每 rank
  比较 6,291,456 个 FP32 字，每帧原共同 29 路发布、3 路回退。
  独立读证验证 694 从 693 真实已提交字节取状态、首帧暂存区已释放，
  沿用同进程同流的第一次预热。现有 FP64、状态和 34 路同 BOLE 流
  通过。原跨原生 MTP1 的逐 token 否决仍为 3。回执
  `twig-native-live-L0-selected-original-UG-two-adjacent-memory-role.PR8bDzzL/model-run/NATIVE_UG2_L0_CARRIER_INDEPENDENT.json`
  SHA-256 `7264bad6d4fd8a1e9550c887f68609486f9e8658b0e66e970968e12b3f529d2f`。

- **原生纯 Q2 长度向量修复。** 原递推接收 33 项 `[0]+[2]*32`，
  对应卷积位置仍为累计的 `[0,2,…,64]`。按发布 builder 与 CCE
  逐行解析修正真实钩子及专用组件，保留先前真机 ABI 否决。
  Q2 成功捕获仍需同负载实际四 rank、原 34 路与两深度原 FP64。
  对齐模式下如第一深度触及缓存跨块，原路径可能要求两个深度。
  与当前接受数结合，由原调度的槽表与对齐状态区分普通和此边界。


- **原生同宽 Q2 真帧和单卡递推。** 在真实原生 MTP1 PIECEWISE
  中，四 rank 关联到同一个 B32/T64 原生 L0，rank 0 保留真实私有
  原始状态，两深度通过原 FP64；原生 34 路逐 token 一致。
  取证 SHA-256 `155ea0120e3e99bb10ab282c3e84c91153080ccc0180624172ffdc8d2343197c`。
  物理 5 的相同真帧重现 98,304 个 BF16 字和每深度 6,291,456 个
  FP32 字。候选两深度均逐位一致，原 FP64 及无效最后槽位拒绝通过。
  六轮前向设备中位 0.23928→0.16553 ms，配对 −30.77%，同步完成
  0.29795→0.21278 ms，配对 −27.91%。计时范围为前向算子，候选
  状态回放和种子准备将独立测量。回执 SHA-256
  `ec795a42b9f04dc05ea555b6d218aec4d843b5b16b91d1bdbd8abad0e3f52fe5`。
  最初隔离入口用 `-I` 忽略精确镜像内的插件路径，未发设备计算。
  修复后在无设备镜像先核对实际加载的原生函数身份。

- **四 rank 真实混合 GDN 直接写入。** 一个 B16 实际混合步对原 48
  层输出逐位核对，四 rank 每卡完整通过。后继符合条件的五次 L0
  按原 ABI 将连续结果直接写入，四 rank 原单臂 34 路、状态与
  KV938 均通过。混合原生第一真帧有刻意同步对照，整模正式计时仍
  使用独立运行。独立回执 SHA-256
  `2a69859dddc7d71dfc3c8c8235c88dd6b92910f63fbbdcb1e878ddce320b828b`。

- **AddRmsNorm 备选止于组件。** 物理 4 用真实权重和两种目标形状，
  原消费的两个 BF16 输出在正例与消去误差敏感控制上均逐位一致。
  配对设备节省约 0.026 ms/次，低于目标阶段折算的 0.05315 ms/次，
  主机同步完成有波动。保留回执 SHA-256
  `8a37dd58ceea2fc67fb18d846e7b1c5ca5f6bbbbcf0dbfe21337f1973b1ca4b5`。


- **原生 Q2 状态槽只读前向真机对照。** 物理 3 使用真实 938 槽
  布局、229,376 步长和 5,120 存储偏移。紧凑种子、直接读取
  同样的原槽以及原生前向在同一真实队列重放。BF16、两深度状态、
  原独立 FP64 和整片原种子存储完整性都通过。设备中位分别为
  原生 0.23561、紧凑 0.15528、原槽只读 0.16075 ms，计时为
  前向范围，没有算入种子聚集和写回。直接读取的版本省去
  30,277,632 B 紧凑种子缓冲区。旧共享行状态回执实机少报，
  复测的原 BF16 和 tape 逐位通过；每设备 lane 用独立对齐回执后
  40/40 通过。原调度外层误沿初版物理 owner 标签，保留其 rc74，
  同次实机 owner=0 的独立读取通过。回执 SHA-256
  `224075b235adfc78fa157c1ed73d6c0f75bd520cf3ae214b2581c0ee4ce846fc`。


- **公共原生混合 GDN 首轮整模配对。** 同原生 MTP1 0.30.0、
  Qwen3.8-27B BF16、TP4、32K/512/BS32，无 profiling，同 409
  个实际调度形状及原 34 路逐 token。四 rank 各在 147 个混合步
  实际替代 48 层的输出合并。吞吐 127.6214→128.4804 tok/s
  （+0.673%），TTFT 52.6767→51.3412 s，TPOT
  132.92237→132.91844 ms，E2E 120.6003→119.2628 s。
  混合阶段 94.55947→92.04699 s，纯解码 26.17588→27.88614 s。
  本项公共原生优化的单轮回执 SHA-256
  `3da109012b21601c202066fe045b44dc10f623ea890655ffb72e58660a0d8438`。

- **原生同宽 Q2 四 rank 真正影子及写回总成本。** 实际模型首个
  B32/T64 原生 Q2 的 L0，四 rank 各 98,304 个 BF16 字和两深度
  各 6,291,456 个 FP32 字与同帧原生逐位一致。rank 0 当前真帧
  原 FP64、原生 34 路、状态与 KV938 全通过。原生仍全权发布。
  回执 SHA-256 `3e9c32282426d13345a0bd5dd64f176af8b7637a956999fdf95cf677b8587654`。
  物理 3 对同一真实归档验证全一、全二、交错接受深度和错误归属拒绝，
  原候选未写的槽、预留和填充完整。全二时原生写两深度 0.30277 ms，
  直接读取原槽加一次全批选态写回为 0.25000 ms，设备配对中位
  −16.739%，同步完成配对 −17.744%，六轮均胜。紧凑种子版本
  为 0.23999 ms，配对 −21.045%。计时为独立算子前向加写回，
  整模、采样、取证及可能的种子聚集在此之外。实际回执 SHA-256
  `fd3872c3631d249fa71dfcac8f82b7f29ac57d582ebc3707958fda8eedfa2071`。


- **公共原生混合 GDN 反序与纯解码分相。** 第二轮改用候选在前、原生在后，
  四 rank 和 34 路长程逐 token 均通过。吞吐 128.6151→128.9719 tok/s
  （+0.277%），TTFT 52.4764→51.2988 s，TPOT
  131.92860→132.31127 ms，E2E 119.8921→118.9100 s。混合阶段
  94.24928→91.90403 s，纯解码 25.59963→27.41746 s。两轮混合
  均缩短约 2.35–2.51 s，纯解码均增加约 1.71–1.82 s。完整
  B32/64 纯解码在两轮各 108 步，步中位分别增加约 6.80 和 5.25 ms。
  该纯路径缺少非 spec 输出，在实际发布点之前排除 broad 混合合并函数。
  先保留关联，后续需要独立控制才可给纯解码变化归因。反序回执
  SHA-256 `7cfad4eff4719f7979ff59bfcf1a68b148b75d19103515623d5f325e99ca8485`。

- **BOLE 同宽 Q2 首次活跃接管真实 L0 BF16。** 实际模型首个原生
  B32/T64 Q2 的 L0 在四 rank 逐位比对全 BF16 和两个 FP32 深度，
  当帧投票一致后，真实发布 `_forward_core` 保留原目的张量，
  读取候选专属源张量。原生继续写两深度，当前 rank 0 原 FP64、
  原生 34 路长程、KV938 通过。MAIN 与独立读取均 rc0。
  样本仍含同帧原生递推与影子比对，后续需在真实采样后、原 align 前
  发布已接受状态，再扩大接管范围。真机回执 SHA-256
  `80a27e7263e425903025fd5f60055a633e6095f05e4e5c0cd6e260e757a5aee9`。


- **三项公共原生优化同一真图测量。** Qwen3.8-27B BF16、TP4、
  32K/512/BS32、KV938、vLLM-Ascend 0.30.0 原生 MTP1。将
  混合 GDN 写入、纯 Q/K 视图和 gate/up NZ 用同一函数体与真实模型
  注册绑定。无 profiling，保留原 34 路逐 token 和相同 409 形状，
  四 rank 的三项路径在原调用处观察到。吞吐 128.6151→132.8733 tok/s
  （+3.311%），TTFT 52.4764→50.2320 s（−4.277%），TPOT
  131.9286→128.3589 ms（−2.706%），E2E 119.8921→115.8236 s
  （−3.393%）。混合 94.24928→89.93114 s，纯解码
  25.59963→25.91849 s。与历史同几何 Q/K+NZ 而言，混合 −2.87613 s，
  纯解码 −0.12628 s。该历史对照不能给单项因果归因。
  联合原生实际回执 SHA-256
  `f89dd0463a41747745ac38e800d30109fa2d26d92929eb277f74a30b666cb8dd`，
  分相读回 `9a3b2a6cfb6d145849c7cddd30e904a8631391da40c80550e43289d9c50f9ef9`。
  保留原生 MTP1 的协议比较，并用同一公共组合给 BOLE 单独的增量读数。


- **原生同宽 Q2 四 rank 角色参考及缓存生命周期拒绝。** 实际 owner
  退出 0，独立数值参考取到 4×32 个角色的归一化 Q/K/V、g、beta、
  FP32 种子、BF16 输出和两个原生 FP32 终态指纹。原 rank 0 FP64
  与原 34 路逐 token 通过。原生采样至 align 之前的确认覆盖四 rank，
  当前和前一步的接受都是 31 条深度 2 和 1 条深度 1，两个可能接受
  深度均无 align checkpoint、copy 或 reset。草稿阶段的全视图范围
  检查拒绝，独立退出 3，原生参考保留。真机回执 SHA-256
  `ae314df99a3901e3b01e4aed81d7b1e1f5b5ed49edf82b88dd6a74453dec3f7f`。
  实际日志选用 LBNHC。已发布 `v1/core/kv_cache_utils.py` 和
  `v1/kv_cache_interface.py` 规定不同组以同地址解释预留容量，
  `kv_cache_coordinator.py` 各组共用一个 BlockPool，同一物理块
  ID 仅有一组当期所有权。下次真机需读取组实际表的有效前缀及原
  MTP forward 使用的元数据，处理内核子块/物理页映射，证明当前读写
  物理页与候选 64 个当期原生页分离。原生命周期拒绝保留。


- **原生 MTP 的实际页和另两层 GDN 表项。** 四 rank 当帧观察到
  MTP 0 的真实 626 个读页、32 个写页和 64 个实际 token，128 内核块
  每 7 个映射到 896 的物理块。MTP、全注意力的有效范围与 L0 不交。
  只剩 L1 组 2 的 213 个预留前缀页与 L2 组 3 的 214 页，各与 L0
  状态的 64 页有 8 交集。原前向实际使用 `mamba_get_block_table_tensor`
  形成各层 `spec_state_indices_tensor`，需要同帧实际 L1/L2 provider
  的 64 槽及原接受深度，才能区分历史表项与当前碰撞。
  取证各 rank 的原生输入/输出、两个状态深度、当前 rank 0 FP64、34
  路完整输出仍通过。owner 0，独立生命周期 3，原拒绝
  SHA-256 `5a372a344875b7c8b5b6cf65d84956bd2c4004edbff1cf9cf7f2b48dfbd0c66f`。

- **宽路首个 L0 真原生两个相邻 M64 epoch。** 原生 PIECEWISE
  runtime 序号 4/5，rank 2 L0，32 个请求两轮均接受 2，32 行物理
  请求次序一致，原生同槽及原 34 路逐 token 通过。实取两份
  `[64,5120]` 隐状态、`[64,4096]` QKVZ、`[64,24]` BA，
  留在目标机。独立回执
  `40996b30f4e12e770e0e8f92ec768338a72874e65243b982c8c10683271a2c6e`。
  后续用真实同模块的两个连续 M64 视图做一次偏移重放，再验证宽
  前向的合法行序、状态和真实草稿。当前采样没有宽路输出发布或性能计时。

- **DeltaLog 自然双 token 组件，真实数值通过而性能回退。** 同一
  B32/T64 原生真实输入，旧逐步拆分的 BF16 最优误差 0.0031583
  已超过 0.00303，保留旧失败。自然 Q2 联合原指标 0.002980034713，
  两深度 FP32 7.30735e−8 与 1.09388e−7，保持原 7.92e−7，
  候选以行递推导出 BF16 Y 和 0.375 MiB 两步增量，公共状态未写。
  六对设备中位 0.24555→0.33883 ms，配对增 35.978%，0/6 更快，
  Host 配对增 40.285%。暂不放大该算子。真实物理 3 和独立回执
  SHA-256 `1c512d82a0f20c49713e83b4eab86dc807f3ffafc4aff4777b610ce23c2c2762`。
  真机首次导入因 exact-image Python `-I` 忽略启动器提供的
  路径而失败，重试只换 `-B`，不改 DSO 或冻结输入和门槛。


- **原生同宽 Q2 三层生命周期真机确权。** 实际原生 L0 前取得同一
  ForwardContext 中 L1/L2 的原 `spec_state_indices_tensor`，
  两层后续原生 provider 各按原参数执行一次，真实扁平 64 槽和前一步
  接受深度在四 rank 与前置表一致。L1、L2 的历史表分别仍有 8 交集，
  真实当前各 0。原 MTP 真实页、原采样至 align 之前的全 32 项、
  当前 rank 0 的 FP64、四 rank 当前六输入和两深度、原 34 路逐位
  符合。owner 及独立均 0，独立真机回执 SHA-256
  `3b45ec96ef42da8ea1e63a38d21573715641bb5e67ec41cb0d8443793c95d652`。
  此回执可给首次候选真 L0 替换提供依据，仍需新 owner 核当帧范围、
  真候选前向、实际采样选态与下一帧原生读回。

- **官方原生异步 MTP1 独立真机诊断。** 同 4096、KV938、PIECEWISE、
  Qwen3.8-27B BF16 TP4 32K/512/BS32。在实际 Popen 只改异步标志，
  真实四 rank 原 worker 和原 align、34 个 HTTP 均完整。相比历史
  冻结同步，吞吐 126.0706→130.2993 tok/s（+3.354%），TTFT、
  TPOT、E2E −3.077%、−3.962%、−3.579%。但其中 4 个正式请求的
  token 序列偏离，两预热完全匹配，跨臂独立验收 3，继续使用同步
  原生比较。异步回执 SHA-256
  `e69a868cd8f21c1d537ead7aeef288189f0ac211236f042569313ab8ea797046`。


- **BOLE 同宽 Q2 首次候选 owner 的原生回退。** 真机只在同组
  worker 长历史表看到候选状态槽重复，四 rank 以
  `both writable slots are absent from all other current request tables`
  退出资格，原生全程继续。刻意没有候选发射或选态写回。owner 0、
  原生 34 独立 0，严格候选回执仍拒绝。真实原生回退汇总
  `5523c5e7b340b585c36e32f15c85b34f17f3f94bd72c6949d28b50db36876129`。
  原 Mamba manager 将释放的 master 历史列替换为空，普通 cached
  request worker 只附加新块，旧 worker 表可存在历史标识。后继
  按原 32 请求在实际 provider 消费的两个槽和 master 物理写权判定。
  保留完整旧表和重复计数，冻结首帧两种接受深度的 align 范围。

- **DeltaLog 双 token 批量归约真机通过。** 同一真实物理 3、相同原
  B32/T64 输入，唯一算术微调是按同一组顺序把独立行的 Add 和归约
  合为 V64 repeat。原 BF16 和两深度 FP32 门槛、原/旧/新逐位和
  cap7 非空/拒绝场景均通过。
  六对设备 stock 0.24403→0.15396 ms，配对 −36.675%，6/6；
  旧 candidate 0.33735→0.15396 ms，配对 −54.751%，6/6。
  Host stock 0.29947→0.33072 ms，配对 +14.285%，3/6，保持真实
  同步端负值。两版本实际复用同一 Torch FIFO，三轮新版 host−device
  约 51–57 µs，另三轮 285–385 µs，未定位到具体时刻。下一测把
  原生发布与候选前向加紧凑选态追加配对，另外记录实际 submit、event
  与 wait。真机 SHA-256
  `564edacaa3d91bd82f50dfad4df9886a971aa46f931945d7d93e5a82fd69f94b`。


- **BOLE 当前主调度器证据的实际 Ascend ABI。** 当前页修订首次
  真机查到了原生 scheduler 64 槽帧，但将实际 Ascend coordinator
  的类源与上游文件指纹比较，四 rank 退出资格。原 owner 0，原生
  34 独立 0，候选 3，回执
  `f2d217a0205a1547d1dcfd0983e1b6a5b4597d53bead1c14fcb8059460111941`。
  下一版分别核实际 Ascend 类和已安装 upstream 基类/工厂，
  使用原生同一个 BlockPool。设备隐藏的实际 BalanceScheduler
  与原真 32 角色尺寸重放通过后才上卡。原两个候选 VETO 保留。

- **宽路径的原生数值阻塞。** 实际 rank2 L0 相邻纯 B32 Q2，
  E1 实际 seed 和 E0 深度 2 逐位一致，四个 FP32 深度均通过。
  196,608 个原生 BF16 值中两处极小相消低位越过冻结邻值范围，
  深度 2 偏离最近可表示值 2 个 BF16 邻步，深度 4 偏离 7 个。
  真实原归约复算、独立 80/120 精度均复核。第二处还有时间递推的
  FP32 累积误差，单改末端 dot 无法通过。保留双门槛，当前组没有
  调度四节点比较。实际失败回执
  `c71aaa136323b44047d415d998bc8e73fff0838ae6cdb326aed1c504b4e33030`，
  精确独立复算整包
  `dca6c907fd22f772098688fe175f19f7a00bc9e0d0251ea45ca41e2a740d0adb`。

- **DeltaLog 前向加实际选态追加的组件正收益。** 已从真帧原采样绑定
  32 个角色的 63 个接受 token，原生同形前向及两深度写回对照。物理 3
  的 12 对静态 FIFO 版设备中位 0.32256→0.17130 ms，配对
  −50.451%，12/12，主机中位 0.407505→0.24897 ms，配对 −37.594%，
  9/12。原生与紧凑候选的原 BF16 和两深度 FP32 门槛通过，私有
  选中重建 FP64 比例 8.418e−8 通过，但原生逐位不同
  2,643,094/6,291,456。当前回放合并了多个衰减，下一轮将保留每步
  原 FP32 衰减并按原递推顺序复放。计时含选态追加，实际 sampler、
  metadata 建造和重建审计在钟外。实际组件证据
  `c93835e3b59dbf41c8e18f08106ff0bc52e5a58b0eb38ac6ce2deafc8085b9b2`。


- **BOLE 首次真实跳过原生并完成选态。** Qwen3.8-27B BF16 TP4，
  32K/512/BS32 的首个实际 B32/T64 原生同宽 Q2，只改 L0。
  原 master 64 个可写当前页、实际 L1/L2 和 MTP 页范围、原采样
  stream 与 align 时序均匹配。四 rank 各原生递推调用 0、候选
  FP32 写回 1，31 条接受 2，1 条接受 1，所选深度逐位与原生一致，
  其他归属页字节不变。下一自然 Q2 的原生实际入种子全匹配，另留四
  rank 下一原生两深度与输入签证。原 34 路和原 FP64；owner、原读、
  候选独立均 0。选态后各 rank 实际空闲 708.94–774.15 MB，观察到
  的额外峰值 3.94–5.08 MB，原 517,009,408 B 底线与
  37,184,128 B 私有预算保持。该诊断包含每 rank 约 1.835 s 前向
  审计，后续需单独验证连续接管和去同步快路。真机独立
  `a970ac537ba5b9961e890d8833d10404bd446ff61fda11ca666448a527169d34`。
  紧前 owner 的同样真 candidate 输出到原采样后，选态函数局部名遮蔽
  模块并在写前停，真实部分回执 `62526bd887ff3803721da297022ba4899a68b3a5746e3d6a445a5cd387caefbc`。
  后继只重命名局部范围并加真调用前的 CPU 绑定回归。

- **DeltaLog 逐 token 选态重放恢复原生 FP32。** 仍用同一真实接纳
  帧，按原顺序用原 FP32 gate 逐 token 衰减，再做原累加。
  现有日志保留槽提供每 token gate，同原生比较的 6,291,456 个选中
  FP32 字为 0 差；旧重放同帧仍 2,643,094 差。独立物理 3 的单独
  重建设备配对 0.09696→0.09203 ms（−5.053%），同步 Host 配对
  +586.442%，保留真实负值。这次未把新重放接回后续真实模型前向，
  新旧前向加追加以及跨步状态仍需配对。独立 SHA-256
  `4b496ffdbe103de99d57811b83b0a2c3e2a998e1a6c4931a0a5b18a600fabeb1`。


- **两线共用同一真实原生 A、B。** 在一个真实 TP4 原生 owner 取两
  次相邻 B32/T64 Q2。原始 SSE 148/149，A/B 各 31 条接受 2、
  一条接受 1。四 rank 的 A 选态与 B 真实原生 seed 一致，
  B 的六输入、BF16 和两种 FP32、真 L1/L2+MTP+align 与原
  34 全部通过。rank0 B 原门槛 98,304 BF16 和 12,582,912 FP32
  均零超界。独立回执
  `abffc93efddc6472374d1c92688ea76ea0ca1e6a9490981c52d9279ab9bcd604`。
  DeltaLog 用同一目标机私有数据复核原选态与自己的冻结数值后生成
  `a548471d0c8207e4cb9d622d4ec5cd32d9ee054ba483a61a15560a562ea0cdd1`，
  无须再开独立原生模型抓 B。

- **DeltaLog 从已提交的非空日志消费下一真实 B。** 物理 3，
  compact A 的 6,291,456 个选中状态字与原生一致，B 先在片上
  逐 token 恢复、继续两个 token，98,304 BF16 和两个深度各
  6,291,456 FP32 全逐位，原 BF16 比值 0.002793024 和 FP32
  8.04465e−8/1.21005e−7 均通过。原生 B 前向含两个稠密写，
  fused B 输出 BF16 与增量。设备 0.30801→0.18385 ms
  （配对 −39.560%），host 0.394405→0.297205 ms
  （−26.430%），提交配对 −74.387%，等待 +53.320%。
  B 的日志追加、模型实际采样和整模时间尚未包含。下一步接入
  真模型验证 B 输出与回写、第三实际 C 的种子和原 34。独立
  `421858f9aa026bd5b3eaf42a4194475731e0b31c5f9c08c25beac23fede876ef`。


- **BOLE 两次实际连续接管。** 真机原 `_model_forward` 694、695
  四 rank 均交付候选 BF16 并实际写回选态，696 的真实原生种子逐位一致。
  原始 34 路和已冻结的首帧独立 FP64 均通过。回执
  `5ab56fb0a203339df8f3ce6dbd9b7e97ee6782f271139678c81cc574c8851271`。

- **BOLE 首个真机 Q2 同形配对。** 同一冻结角色、原 34 路和真实 TP4，
  关闭大张量取证。原生 recurrence 设备 0.445–0.501 ms，候选前向加
  选态写回 0.407–0.521 ms，四 rank 两快两慢。原生准入 1726–1730 ms，
  候选准入 1764–1765 ms，候选两次主机投票合计 2.96–25.15 ms。
  缓存全量区间枚举是已定位的实验接入成本。现仅证明一次真实 L0 的
  分量、输出和计时。同形独立回执
  `f0affe7590862ab934d457cff14cce807ac8380c403e555a82d54a316a9238dc`。

- **16 个原生 Q2 窗口的独立边界。** 原 34 路完整，最长已验证连续段
  694–700 共七步，采集达到上限后还有同形真步。689、693 各有一个
  原生 BF16 值超原 FP64 邻距，FP32 全过，保留否决。另采到的 729
  在原生 checkpoint 边界同样未取得数值授权。本次没有八连续步可用
  依据，既有两步接管保留。回执
  `df37470fde19c7ef30c99e47e4ea8432071a6e5166f82d6f90cb41cd4340f2ed`。


- **DeltaLog 真整模首次选态写回。** 原生 A 实际采样后建立私有日志，
  B 在四 rank 跳过原 FLA recurrence 并交付融合 BF16，原 GPU
  sampler 通过原选态 writer 消费 DeltaLog 因子，原生 C 逐位读取
  同一 FP32 种子。B/C 为实际 695/696，原 34 路和原 FP64 标准
  均保留通过。A 有重复的私有因子生成，B 有同帧只读审计。本回执
  用于正确性，SHA-256
  `8c1a0a4896f2352a6fbf5173b33537f82f4c595469cbd56c3c9c6825c3788200`。

- **BOLE 准入压缩后保留首个整模分歧。** 四 rank 的 L0 真实候选
  准入从约 1764 ms 至 77.85–78.52 ms。候选接管时 request-22
  已计算至输入后第 86 个逻辑位置。原测量 32 路有 31 路逐位相同，
  两个 warmup 相同。request-22 最早差异位于第 490 个输出，
  紧邻该事件 A/B 均是原生纯解码
  B11 尾部。该候选的跨臂独立验收明确否决，SHA-256
  `e0ff7148400ab31513593e24fa396060bb8a6ffc4f7078ee445a833bb90884f9`。
  本轮独立结果保留，排队用同一准入及原生 recurrence 做对照。
  现有无批量取证的计时未给出当前候选选态至下一真帧种子的逐位证据。


- **V64 直接读原生 Q2 bank 加原始选态写回。** 物理 3 对同一真
  A/B 使用原生双写、原直接读加选态、V64 直接读加同一选态三臂。
  两帧 BF16、选态 FP32 和完整中间记录逐位相同，原 FP64 及受
  保护缓存区通过。六组设备配对中，V64 含写回相对原生 A −38.160%、
  B −53.110%，两帧均六次更快。同步主机总耗时 A −44.100%、
  B −2.822%。相对旧直接读加选态，设备 A −17.777%、B −15.440%，
  主机总耗时 A −18.243%、B +8.830%。单卡复用了原接受向量。
  此为算子分量，独立回执
  `a27af18bca39687483fade6815d6267eb32b6e669b765a073b4870faad23e043`。

- **窄收原生续帧和 checkpoint。** 694–717 的真实 24 个普通窗
  和另一个 checkpoint 通过原 34 路输出。原数值门槛在 701、
  705、709、713 和 checkpoint 729 保留五处否决。最长数值合格
  连续段为 694–700。729 的 request-00 在四 rank 跑了原生对齐，
  候选写入为零。回执
  `b75ba2c5d12f17c06d83fdb2863b430062dc5ee97a9f6b4b1518d624abc0b440`。
  同 affine 接入和原生 recurrence 的独立控制原 34 路一致，
  `eb19a56acff3561e852301da9c289a1f789a1e6022c1f7cbe66a20f7298dc7b5`。
  现有 affine 候选的真实长程否决继续保留。


- **官方原生 FULL 混合图诊断。** 同一同步 MTP1 和 KV938，四
  rank 在纯 T64/B32 实际命中已捕图，T3616 混合仍走原生 NONE。
  原始 34 路输出，逐 rank L0 初态 6,291,456 及两深度状态
  12,582,912 FP32 核对通过。吞吐 126.0706→128.9102 tok/s
  （+2.252%），TTFT +0.154%，TPOT −2.086%，E2E −1.117%。
  原同形归档对照和新鲜诊断一次配对，含少量只读图和状态取证，
  未用设备 profiling。回执
  `e4e32f9c0dc55a1c0f1744531a66e98ce09d95a05f9abf5a4a227a69ec8274aa`。

- **BOLE 四卡 L0 实际连续七步、原生一步、再三步。** 真实当前
  forward 703–709 替代原递推及选态，710 原生前向、采样与对齐，
  711–713 恢复接管，714 确认上一步种子。四 rank 选态、紧邻读取
  与原数值门槛一致。原 BF16 否决对应的原生桥接门槛保留，34 路
  整模输出同原生。正证覆盖十个 active 步与中间一次原生实际步。
  回执 `9e576d456a98ad12f0db089fd9fd7f84b6a89e91903e2451732cc609c7c18938`。

- **BOLE 的 V64 整模接入保留长程否决。** 四 rank 两个实际
  生产步骤和选态写回完成。两步四 rank 共 256 个下一真帧种子
  摘要及接受深度与原通过的接管一致。原生比较仍在 request-22
  第 490 个输出分歧，与 affine 接入的首个分歧位置相同。V64
  严格回执 `df0de477db58f6428fd9f9346ceaef4a436d70b790f190c6c15c7f2c2fd580fc`，
  局部独立回执
  `c5b01add3aa33e7074840f761c2cb9d36524f23f45648ce9668f2db04cc3a60b`。


- **官方原生 FULL 清洁臂。** 去掉状态 D2H 和分段观察后，
  32K/512 BS32 四卡原生 MTP1 原 34 路输出一致。归档同形
  原生 PIECEWISE 126.0706→130.4698 tok/s（+3.489%）。
  TTFT −0.304%，TPOT −3.415%，E2E −2.069%。纯 B32 诊断
  阶段 10.923→10.020s，纯尾 16.828→13.547s，混合
  94.519→94.224s。独立回执
  `0cb51942564b56426d0372f1c35d8f35f866f24c82001986651aa0e06da3e679`。
  此为一次公共配置对照，数值引用先前同配置实际 FULL 抽查。

- **Affine 早帧接续当前实际诊断。** 当次 R22 输入后 +86 的
  候选输出、真实采样后的选态和紧邻原生种子通过原独立证据。
  完整原 34 路在该次带只读同步的诊断通过，旧轻测量臂的第
  490 个输出分歧仍保留。回执
  `a2e8556841256bdf7fd6ef0133624146a65fbb1bc530ffe309bd2f9b66195c7c`。

- **机器内双组选态顺序验证。** 物理 3 的真实 A/B 上各有两个
  一次性 L0 bank 和同一原接受向量。一次尾队列等待相对其中每组
  单独主机等待，设备总耗时 A −33.346%、B −32.820%，主机
  完成 A −29.867%、B −31.172%，各 6/6。第一组一位错误或
  上组代次错误时，第二组 40 路全拒绝且全 bank 无写。实际 L4
  scope 待真层采集。独立回执
  `2fece038663456284ef353cc7cbf72d24f61e9187ca83a68af29ad6fa98012d1`。


- **真实自适应 L0 的物理区间位图。** 同一模型和当前原始页、原
  采样与写回。真机 7 步、1 步原生、再 3 步保持原 FP64、四
  rank 后继与 34 路输出。原资格校验的 80 次位图路径均有真实
  时钟。接管前审计和准备跨 rank/frame 中位数从 1837.395ms 降为
  78.979ms。旧审计整模 168.813s、97.0541 tok/s，位图新审计
  131.009s、125.0606 tok/s，冻结 PIECEWISE 原生 129.959s、
  126.0706 tok/s。当前路径仍含逐帧完整取证。数值回执
  `7a1665793066e985fa99dce94609b0aef30d2232621dedf6b5cf52b44d134bd0`，
  时钟回执
  `8fa33aea29800a6f47ff7303eaa59cd47b69829aee815ef5c011e75d8fb45420`。

- **R22 晚界观测旧入口失败。** 原生/V64 两臂完成实际模型和
  原 34 路自臂证据。旧观测把当前计划宽度加入准备输出前缀，
  在真混合预填充就产生八条观测拒绝。新入口以实际输出前缀
  488 和严格 B11/T22 才开启，保留原始失败和此前尾部第 490
  token 的跨臂否决。旧真实读证
  `c153a8501fa78f1dc3f46d9025bf7957e1b67da3bdc44c2d942e8bd467ee52a1`。


- **R22 更正后真晚界配对。** 原生/V64 四 rank 各记录这次
  Engine 894、B11/T22、SSE 输出 [488,490) 的实际原采样。
  相同 prefix 488，rank0 target/bonus 的原隐藏状态、原 logits、
  处理后的 target logits 与实际输出均逐位一致，原 34 路均
  通过。当前 bonus top2 margin 0.125，target 1.75。之前
  V64/affine 的历史 raw 否决另留，当前配对未复现差异。真
  机独立回执
  `1e5cd91845818f9a41db2e77a0c7be9bd61c683edb7f701d9634232b1d6619c9`。

- **真 L4 原生两帧与候选范围拒绝。** 实际原生 L0+A/B 的
  原 34 路通过，L4 A 写回至 B 的四 rank 128 个角色状态摘要
  与 rank0 6,291,456 个 FP32 字一致。L4 A 数值通过，
  B 的 98,304 个 BF16 输出中，一个深度 1 近零值越原门槛，
  两帧 FP32 两深度均通过。现有数值和布局保留否决，真机
  回执 `a561971f8e81a351948d0723f463f7b5f0b3398656282f5a21f4832ff711cc31`，
  独立真原始数据复算
  `ba34c7e1e8d75548f9ac85a7489c76e4066d62237c991a2f610c01ce915cedad`。
  实际 L0/L4 同 backing、原格式2相邻两个938行视图，步距
  229376 FP32，偏移 5120/215159808。另验证了两层状态和
  卷积的各写域不相交，此范围证据用于后续已过数值的实际帧。


- **官方 FULL 与混合 GDN、GateUp NZ 的公共组合。** 同一实际
  32K/512 BS32，同步 MTP1，四 rank 真实 FULL 图、实际
  256 个 GateUp NZ 权重和每 rank 147×48 个混合调用，原 34
  路逐位通过。纯解码图走发行 Q/K。整模 120.924s、135.4899
  tok/s。相对冻结原生 PIECEWISE，吞吐 +7.471%，TTFT −4.483%，
  TPOT −6.705%，E2E −5.744%。相对先前清洁原生 FULL，吞吐
  +3.848%，实际混合 94.224→89.964s。当前无独立 FP64 状态
  D2H，采用同配置 FULL 原生真机先证。单次共同配置诊断，
  排除 profiling 和论文净性能计数。回执
  `232c5b18a0f96508c79f5a484f51bab2284079861f197b06388c50e32597299c`。


- **BOLE 当前写入范围替代两次保护区取证。** 真件十步维持
  7 步、原生一步、再 3 步，40 个 rank/frame 按已签原 CCE
  写入范围和当帧真实所有权验收，保留当帧输入/输出、选态和下一
  原始状态、原 FP64 及 34 路。保护段中位 1.444ms。整模
  129.961s、126.0689 tok/s，冻结 PIECEWISE 原生 129.959s、
  126.0706 tok/s。仍是带状态审计的诊断。独立回执
  `de5f23e257c9aecd708be6659da9bbcc4abab54afa25f8f28ea19bc1a43f5f5d`。

- **真 L0/L4 同 backing 的两个原生 Q2 正帧。** 原生 698→699
  两帧 FP64、四 rank 实际种子和 34 路通过，缺少第三真后继，
  原 triplet 门槛不授权，回执
  `05d009737b4c0db6b51354fdd3f4f64d1e4932146bc9dbebab52258778a414eb`。
  按这两真帧完成单卡可丢双层组件，A→B 两层各 6,291,456
  FP32 和 B 两深度逐位，Conv 保持，两个负例均禁止第二层实写。
  单尾相对双等待设备 A −37.051%、B −31.296%，均 6/6；
  主机完成 A −40.504%、B +93.481%，对应 4/6 和 2/6。
  局部独立回执
  `13d74b674e828b1e6ac27fdde87e700f9033243f10d9223448fa0afc47aa6e29`。

- **同公共配置的原生选择性 P64。** 保持 FULL+broad mixed+NZ，
  两真 B32/T64 的目标模型与草稿各走 P64，下一帧均恢复 FULL，
  绕行范围外的目标/混合行为原样。真实四 rank 全部观察和原 34
  路独立通过。带两次定向观察的单诊断 134.2110 tok/s，相对先前
  不切换的135.4899 tok/s为 −0.944%。本轮无 BOLE，正式同路
  净与部署净需各配原生。回执
  `42e3ac85eab1df06be93fabefe9127b6d232c095cadbc0113977545d9ba0bc6f`。

- **真实原生 Q3 后缩窄到 Q2 的否决。** 713 接纳3的31路和
  接纳2的1路均匹配各自原始前缀；714真实32路均接纳3并匹配。
  第一次回到 Q2 的715全32路出现首个差异，±2位重对齐无完整
  匹配。真实现行 A2 recurrence 在 acceptedTokenNum 超过 seqLen
  时提前返回。715 的真实 rank local 接纳值、槽位及写回待独立
  修复臂验算。初次整模否决
  `56fe34ffa0c27d55ab7149a3e001ce3d4b7ef7a807d27915a08964d16d3ce7d8`，
  真实前缀/同页源数据分析
  `daca281006151bd53ec0078f47572f82b021e9e90540d3e45276a5078a95573c`。

- **L0/L4 四 rank 真正两步与原生 C。** 发行 MTP1 整模本轮实际收集
  两层 A/B 的两深度 FP32，四 rank 逐位通过，C 原生递推实际读入两层
  已选状态，34 路完整输出一致。回执
  `6cc24374cfc29f11657b9e9990d3c89a435469cde76f5e62ffb0d959913730f9`。
  此据用于授权两层候选的参考来源，候选提交和自然接续仍由新 owner 验收。

- **公共高速路由 BOLE 显存准入。** 三个同标记 P64 和其后 FULL 的
  原生对照通过原 34 路，回执
  `fc6a58a7b6a8ecc8a3aa42c16afde63fc0cbdc1f87dca5205329e5db61f0fa7e`。
  BOLE 臂四 rank 均在首帧原始显存闸门回退。原门槛为 issue 处
  517009408 B 基础余量加 37184128 B 私有容量，合计 554193536 B。
  现有回执仅提供该帧物理余量上界。这个 owner 的 BOLE 正帧数为 0，
  性能净值留待候选实际接管的同路由配对，当前失败回执
  `90f37add6d3d49158d501f346432bc61ea75fbff1ee871eec2d24264c1718d21`。
  同 KV938 的窄图配置先走原生，记录当前 recurrence 的真实余量、
  分配、保留、不可释放切分，核目标和草稿图及 raw34。

- **Q3→Q2 绑定身份定位。** 本轮四 rank Worker 注册和真实调度
  master 到达，逐帧修复回执缺失，独立仍否决
  `ce46c9bf366cdbc0c72ed06eb16f80e32b4cc37e866368dc38866155c27a0b49`。
  实际编译 Runner 的私有 globals 装有单独载入的递推调整模块。常规
  import 的同路径类与该对象身份不同。下一次真实调度前从安装后的
  调用链验证工厂、实例和原前处理的实际经过路径，保留原门槛。

- **同 P64 原生显存诊断。** 保持 KV938，将发布图缩为 [32,64]，
  原生完整 34 路通过，L0 准入实际最小余量不足 108905088 B，
  独立回执
  `c30c860fdf38d30589df7e50668a666b2db20c10120d2313947de2c1393e98a1`。
  在第一个标记的纯解码 L0 只调用一次发行 TorchNPU 空闲缓存释放，
  四 rank 各回收 509607936 B，调用耗时 32.384–35.325 ms，
  全部三个标记和四 rank 最小余量高出原 554193536 B 门槛
  249601408 B，原 34 路通过。单次控制 133.7485 tok/s。后续
  BOLE 对照保留同一个释放时点并计入墙钟。原生独立回执
  `5a809ca00c369fe41c6d12fac5982116f80c7fb3decc2eacf0cf9070934568de`。

- **真实 Q3→Q2 修复执行与终局。** 四 rank 各 32 路源状态逐位吻合，
  真实 48 层已在原前处理边界复制并读回，四 rank 预提交与实际读证闭合。
  完整输出仅 29/34 路一致，独立保持否决
  `bb3abe84b7bae5d8f0d2af1333bd6b1f4b6d8c5262e1a3449012796413b7e079`。
  后续宽度优化等漂移定位与重新通过原门槛。

- **BOLE 首次交付后的显存上限。** 同配置首个标记内的缓存释放使
  当前设备的物理余量达标，候选首帧 BF16 在模型中消费。原采样之后
  的 selected 写前内存投票未通过，所有 rank 在原对齐前停止，
  本轮零选态写回和完整整模净性能。owner
  `BOLE-K1-FULL-P64-once-release-idle-cache-L0-C32.X1HwYzaA`，
  退出码 3。旧回执未持久化各 rank 该阶段的上限分量。
  已在原生 FULL tick695 提前释放，再用原生 tick698–700 重测：
  raw34 通过，三个检查点的实际最小余量高出原准入线
  249572736 B，原 L0 issue 至草稿结束的 reserved 增量为 0，
  物理变化最大约 6 MiB。早释放同配置原生诊断 134.5702 tok/s。
  回执 `00ce10f60af35ec56a059bd90edd25e6956558c63485fddf8a42fb6a26ef3fbd`。
  下一 BOLE 保持相同位置及原上限，持久写前的 actual guard 数值。

- **双层 BOLE 真机首次前向。** 原生采样 API 之前，L0 BF16 已消费，
  L4 的 typed live 范围检查否决，全部 rank fail-stop，零 canonical
  selected 写，完整输出未闭合。独立回执
  `e8856c6f764e0c6ad1feaf20103b8593b2f12ef2534693de54aa1622dd0305a7`。
  现有旧 L0 范围证据只授权其原 offset 与物理活跃范围。L4 下轮
  记录具体冲突归属及活跃字节范围。

- **DeltaLog B 一次生成完整状态带。** 单卡原真 A→B，104448
  个 U/gamma 字和 6291456 个选中 FP32 字与原生逐位，原回退通过。
  B 生产器设备中位 0.314720→0.160230 ms，主机完成
  0.371020→0.215625 ms，回执
  `d0d0e7aeeb386b62f9dabf589f943ce45addce4f4192b468972ce3863579641d`。
  首次组件因把 ACL 指针当 PyTorch 逻辑流 ID 被拒，回执
  `6a364cbaca6d64adb8faf62cc4726ff49a7ea5183644ac58412031ba1050b01f`。
  四卡实际 A 原生、B 单融合完整带、C 原生独立通过。真实 B 四 rank
  前向与原采样一致，前向阶段已移除旧 B 重复生产和 U 拷贝，选态逐位，
  C 实际读原 FP32，原 FP64 及 34 路完整输出均通过。A 保留私有因子
  计算。诊断回执
  `c1fa8cffb49ca451385c9b3f548c429b7e6b312d869d9cd883a0680eb9835134`。

- **提前释放的同配置 BOLE 真机配对。** 同一 FULL tick695 释放，候选
  在既有 P64 上连续实际完成两步 L0 BF16 和选态，后继原生实际消费，
  34 路逐位及原数值通过。四 rank 选态前的保守内存上界最大 4194304 B，
  原 37184128 B 上限和物理底线保留。单轮诊断，同路原生 134.57025
  tok/s，候选 134.07052 tok/s，差 −0.3713%，TTFT +0.1196%，
  TPOT +0.7033%，E2E +0.4486%。实际候选两个保护区读取的中位
  分别为 26.504、26.371 ms，候选预交付中位 105.492 ms，
  producer event/lane 时段 0.390 ms。回执
  `9ef73f278e33f078b446cc6825d85c40ea4c1f18c80f6b398347a6ec163a010d`。
  后续同路由只使用已独立通过的写入范围证明替代相应保护区重复读取，
  当前真机状态校验和原采样继续参与独立判定。

- **公共混合 GateUp NZ 预取组件。** 保持实际 ND2/NZ29 及原 BF16
  逐位输出，在 3616/3632 两个代表形状、两种顺序下，8 MiB 的完整
  设备时间节省均为负（−0.02476 至 −0.04982 ms）。原筛选门槛
  每层 0.11 ms，独立拒绝升到 TP4，回执
  `10c6aa859d41462c1f00a256b9716be494a41e3d909a9c2916f874d2b64c382c`。
  使用四个实际权重、合成激活及不含集合通信的单卡组件。首轮少了发行
  worker 的内部格式开关而未到计时，回执 `9c8933bf…`。

- **BOLE 真实两层连续两步首过。** `49QdU3ZF` 四 rank 实际完成
  L0/L4 两层接管与原采样的选态写回，后继原生实际消费，两层 FP32
  逐位、原 FP64 和 34 路完整输出均通过。C 保持真实原生。复核
  在同一已释放 owner 先补原生/ordered 标准读证，再依据实际写入方
  的 `original_same_group_current_owners` 字段映射生成新独立判定。
  错误的旧回执 `da689fbc…`（缺原生独立回执）和
  `89a72fe4…`（字段名）保留。最终同 owner 独立通过
  `9e334724db2bd92571ed90f4bc5c27bc5145e7a15c43957551f60cc0bde66010`。
  此次使用原 PIECEWISE 诊断 owner，原始性能配对采用相同实际路由后计算。

- **同路由保护范围验证与局部读取开销。** BOLE 的两步四 rank
  共八个实测写入范围证明全部通过，原 C/FP64/34 又通过。两处
  保护区实测中位 18.577/0.775 ms（原读 26.504/26.371 ms）
  同路原生 134.57025 tok/s，候选 133.53060 tok/s
  （−0.7726%），TTFT +0.4564%，TPOT +1.0286%，E2E +0.7789%，
  单轮诊断 `7b1d562eca629f03ca2cc1588bc1356d04ad74082c026260d65661f066bb1cc4`。
  按每个真实阶段记录等待、实际 NPU 读写和全模型时间，
  有助于判断哪里能在扩域后摊销。

- **BOLE 真实状态读回单卡配对。** 借现有 FIFO 用单块 24 MiB
  锁页 CPU 区域并一次完成事件，复核真实 A/B 当前所有
  6291456 个 FP32 字、原逐行 SHA 和完整源存储。额外计时设备
  工作区为零，两种形状顺序的配对总耗时均省 2.512–4.059 ms。
  独立回执
  `5a803d887ad51225794ce73e906f2853f956539fb443b6707107baa760c55677`。
  后续真实 worker 同流复用按阶段独立回读验收。

- **七步 BOLE 入口的原生对照。** 八个实际 P64、紧随的第九个
  FULL 含原请求同坐标，原 34 路通过，始终保留同 HBM 门槛。
  真机最小余量高出原准入线 252464512 B，原生同路诊断
  135.02437 tok/s。回执
  `43471a62470248ee01f8fb3c551a7ad90a12283e117888ab3c81c0753e5a5ea4`。
  前七个必须是当前实际候选续段，第八个是原生桥，最后一个走原生 FULL。

- **DeltaLog 两个实际替代前向。** V64 A 一次生成实际 BF16 和
  供原选态写回、时序日志共用的状态带，B 用该日志一次计算并产生
  原状态带，真实 C 从原生读取。两步后续状态、34 路与原 FP64
  全四通过。回执
  `1e34ef149d7fe34c73b9ee312b3cdb0ee61d1c3461cc3626895f6e9379139080`。
  首次新 A 回执将 completion tail 当成总区间，首帧原 validator
  已保留 actual veto。修复仅改总区间起点，保留原数值与选态门槛。

- **BOLE 真实两处 FIFO。** 两步四卡实际 16 组回读、原 FP64、
  选中状态、原生 C 和 34 路均通过。单轮同路原生 134.57025 tok/s，
  候选 134.27889 tok/s（−0.2165%），TTFT +0.0290%，
  TPOT +0.5122%，E2E +0.3013%。实际读回中位的 selected
  总耗时 24.517 ms，标记 1.549 ms、事件 2.909 ms、
  SHA 20.051 ms。next 总耗时 25.030 ms，标记 2.087 ms、
  事件 2.160 ms、SHA 20.081 ms。线上阶段合计高于已存旧读回。
  保留语义，下一试验核逐行 SHA 的 CPU 并行是否有收益。双读证
  `d0f2682f7465f7aa78f6dbd5c37d11a58b8fff9da144abf239ee0ca24f03c5f5`，
  整模同路诊断
  `a076d091dc6dc3e10ec64a1002385206e0c403bea5e3aaab2244b244968b8a52`。

- **逐行 SHA 并行 CPU 读证。** 真 A/B FP32 原 32 行和原摘要
  在原镜像、设备隐藏下完全相同。4 线程按帧及双顺序单进程
  配对省 9.131–12.889 ms。整模仍须量同 rank 线程池及四
  rank 并发的真实等待、资源和 34 路。
  CPU 回执 `bce1cf25fcf7e6d7a6ab3567ecb440f6b4f58aa4b6fdfead4df7e14a7d83d905`。

- **同 EARLY 路由七步 BOLE 续段。** 四 rank 的 28 个真实
  写入范围和选态、第八步真实原生桥、第九步原 FULL 返回，原 FP64
  与 34 路通过，独立真机回执
  `a761dec0de5738990e117612062b7af7c5421ee700e9ddc64ca2f88e07f428ec`。
  同路原生 135.02437 tok/s，候选 132.69926 tok/s（−1.7220%）。
  TTFT +0.3409%、TPOT +2.8270%、E2E +1.7408%。不同真实部位中位：
  输入和种子摘要 21.139 ms、BF16 与原种子核验 18.984 ms、
  选中状态摘要 17.675 ms、整体预交付 81.918 ms。
  选态设备与完成事件 0.166 ms，范围检查 1.105/0.753 ms。
  按作用域定位每步开销，显存、实时归属和原数值门槛保持。

- **整模两处 FIFO 的四线程逐行摘要。** 同一 owner 两步×四 rank
  共 16 个只读、原顺序摘要及 34 路输出独立通过。实际对应阶段
  中位 selected 24.787→9.678 ms，next 26.216→10.951 ms，
  摘要中位 20.051→6.996 ms 与 20.081→6.673 ms。
  候选 134.31732 tok/s，同路原生 134.57025 tok/s（−0.1880%）。
  TTFT +0.1057%，TPOT +0.3878%，E2E +0.2647%。保持同锁页
  内存、原状态和显存门槛，当前仍为两步诊断。
  独立回执 `c46abdeae6957e0f9cb6244f918bb8b796d9101b9fa672c7e1a7ea3ca172352d`。
  实际 owner `nVKrOdwS` 退出0。原独立脚本漏传已签串行参考的
  positional 参数，首个终态 `8c91c63a…` 保留。同 owner 重新
  调用已通过的原控制判据及原独立逻辑，现场入口与串行参考哈希
  核实后传入该参数，新报告独立落盘。

- **连续七步同回调 seed 复用。** 六个相邻边界共 24 个实际 rank
  通过现场复用。每份同一 FP32 看见值分别匹配上一步真实选态
  和下一步原输入，保留渲染后的 original NEXT，生产后继续核
  种子。七帧同 route、原生桥、第九立即 FULL、34 路和原 FP64
  通过。相邻帧种子取证中位 21.139→3.503 ms，预交付
  81.913→65.150 ms。单轮诊断与同配置原生 135.02437 tok/s
  相比为 132.63906 tok/s（−1.7666%），TTFT +0.4360%，
  TPOT +2.8562%，E2E +1.7988%。回执
  `def865b82116f3331958894d52ca2cb0236b2546b71772ff76a0b34ea61e4174`。

- **EARLY 八标记中的双层原生真材料。** 原生 owner `k4rjeaTk`
  的第 5、6 标记为真原生 L0/L4，两深度、输入和真实选态与
  各四 rank 归档吻合，下一原生 C 与 34 路通过，真实 HBM 门槛
  保留。原读证使用了一个不匹配的图字段，历史终态
  `cbca1ed0551bb330a79fbd8550d550d248c6277c7c15d022cad583c0b43d95a7`。
  同 owner 按真实 target 字段 `role` 复核得到
  `43be99dc2a8b8a8d806df90b856c11544e6d30c4758d6fc95135943bf6d5386e`。
  同配置无 probe 的 native8 owner 保留为性能对照。

- **连续七步原始状态使用 FIFO 和四线程 SHA。** 原 FP64、四卡
  状态、56 个实际读回和 34 路输出通过，包含原生桥和第九步立即
  FULL。原现场选态及下一步入态校验中位分别为 17.675→9.184 ms
  和 19.818→10.668 ms。相同 EARLY 八窗口原生性能对照为
  135.02437 tok/s，候选 133.74377 tok/s（−0.9484%），
  TTFT +0.1857%、TPOT +1.8175%、E2E +1.1046%。这是单轮诊断，
  不计入正式三轮。回执
  `5bacb5396a86e9d2300940207b647bfcaa0e3bbd1e51ab3daf7a9a9c818f6444`。

- **DeltaLog 三步直接接管。** 真机 TP4 的原有 A 使用一次
  V64，B、C 使用同一按时间追加的真实 136-lane tape。B 的
  原递推生产和全局采样在各自真实流，追加时由全局采样流等待该
  B 生产事件，核定原 lane、独占槽位和产物存活。第一原生 D 的
  输入、BF16 输出和两个 FP32 终态均与原生一致，保留 FP64 判据，
  34 路全通过。旧单流检查导致的真实失败已保留，回执分别为
  `bfe618c1`（旧）和
  `b6ffccd8f9e859d0a83896f328b1a1323951bc2734812f256a46f19cb21af060`（通过）。
  该范围的数值通过仅覆盖当前 A/B/C 和后继原生 D。

- **同配置 BOLE 七步热路径的两个真机诊断。** 原递推种子所在范围
  已证明与当前锁定 CCE 写区不相交。在 28 个真实 rank/帧上，生产后
  直接读取未变种子的原检查改为当前依赖、种子存续与写区证明，中位
  2.385 ms，无新设备分配。原 FP64、选态、下一原生读取和 34 路
  通过。整模 133.75582 tok/s（−0.9395%），TTFT +0.1712%、
  TPOT +1.7422%、E2E +1.0558%，回执
  `781b9eee285c2153eb5bef7ae1f85c4d33105eaf9e2568662cb008875abc8868`。
  另一个实际合并版把 FIFO 四线程摘要与同回调 seed 复用合并，
  56 次 FIFO 与 24 次同回调匹配及原验收均通过。整模
  133.68215 tok/s（−0.9941%），TTFT +0.0911%、TPOT +1.7734%、
  E2E +1.0384%。原生均为 135.02437 tok/s。回执
  `2f01995dc12450596bc736cf7ebc8d8d577137d88a7419a9ca663779700c2aef`。
  两项均为单轮诊断，图和请求条件相同。

- **固定原生 EARLY8 的真实吞吐预算。** 该轮计时阶段原生 MTP1
  共接受 8,102/8,220 个草稿（98.5645%），测量范围有 16,384 个
  输出。121.3411 s 中混合 89.8756 s、纯 B32 10.0818 s、
  其他纯解码 13.5941 s、纯预填充 3.6306 s。去除全部纯 B32
  迭代且其余不变时整模上限为 +9.0615%。目标 +15% 对应
  155.2780 tok/s，需要减少 15.8271 s。在每步成本相同的预算中，
  若全纯解码每步平均产出 3 或 4 个 token，混合阶段仍分别需省
  7.8219 s 或 3.9042 s。真实计数与假设预算分别在回执
  `7f1f4024431325e6a56c0b4a2b61a9b94d4fad3ec9a3c1cbe5158bdfc21dfbc5`。
  当前 FULL 重放直接执行已捕获操作并返回缓存输出，主机侧
  递推 monkeypatch 不会在每次重放调用，需另证图内设备路径。

- **同 EARLY8 路由双层 BOLE 真机诊断。** L0/L4 在第 5、6 标记
  真实替代原递推；第 7 为原生 C，第 9 回 FULL。两层状态、原 FP64、
  四 rank 和 34 路逐 token 通过。原生 135.02437 tok/s，候选
  119.27318 tok/s（−11.6654%），TTFT +0.4871%、TPOT +24.2177%、
  E2E +13.8500%。原生与候选实际 409 步同几何，第 697/698 步
  合计多耗时 15.07916 s，整轮多 16.02428 s。每 rank 的选态传输
  加设备完成只有 3.099–3.599 ms。主要耗时已在本机原 draft 回执
  落盘前，现有时钟无法单独计价所有权检查、归档校验或 rank 等待。
  真机验收和同几何时间回执分别为
  `5604e02aafdd79de6ab0ede3c67b8b22b7ea3058f3cbb2a6804b2e24f6e28fb6`、
  `20d86336eb9431f8400c0d98424229b0202846626635d92c3c815b4817cac479`。

- **DeltaLog A→B 保留真实写回的同 owner 复核。** `W882K6yY`
  的 128 个 A 选中槽都被 B 的真实采样写回覆盖。A→B 原调度间无
  已选页发布、释放或复用，四 rank 的实际 Ascend 预对齐均未复制，
  原完整 ABCD、FP64 和 RAW34 通过。原 reader 将 `sched_step_seq`
  当成全局迭代，实际安装仅在延迟释放模式且非空步推进，现 owner
  两值均为 0。原调度每次返回、原更新对象的同一性、跨物理 worker
  的真序号和时间窗口共同验证相邻性，在不重跑的原 owner 复核。
  首次与修正后的回执分别为
  `3db95ff294d811dfd269c18a8bfbce80b5f936f08f4c59fcb44dce2ed203a1c7` 和
  `230c188689af7e5f2ae323cf94154a196aee77c07c23bb20a68032222cf6ab17`。
  A 保留原有写回，待实际试验延后写回及原生回退。

- **FULL64 捕获前置真机否决。** `X5bZk5qC` 的四卡原生图捕获
  在实际 L0 递推入口身份联合检查拒绝，HTTP 计时尚未开始。所有权链
  确认后仅清理本作业，原启动栈和退出回执保留。SIGTERM 后残留同
  启动标识的 API 主进程，再结束该进程组。回执
  `676765b8bcaa1490457f991d60999a3cf69fda4a1c7d460f5ddf1431eb5ea88d`、
  `8e517db8f82feb2fa43a638e2d6206969b46cfdeff0ef1991fb0b58057e068bb`。
  继续核对当前实际闭包的源文件和调用对象，未通过的绑定在分配和
  捕获之前按原生继续。

- **BOLE 双层布局位图通过实机等价。** 第一接管步四 rank、两层、
  递推前和 draft 现场 16 次新旧返回完全一致。第二步 16 次直接
  使用快路径。旧版每次重叠查询中位约 1.70 s，第二步实际快查约
  4.77 ms。旧双层第二步 7.67172 s，快查同一步 0.79088 s。
  当前整模因为第一步包含旧路径回读，仍为单轮诊断
  125.08673 tok/s 对 135.02437 tok/s（−7.3599%），
  TTFT +0.4601%、TPOT +14.1390%、E2E +8.1628%。原 FP64、
  四 rank 状态、原生 C/FULL 和 RAW34 通过。回执
  `3cb60a922c6000336c0ef52d09ae9a07b6a390b30e4ac74e8d312b13ad2fa255`。

- **DeltaLog ABCD 位图精确核查。** 真机 A/B/C 各在两处使用快查，
  四 rank 共 24 次均原布局类型和当前页表匹配，无退回。与相同
  角色旧 owner 的预交付中位相比，A 1871.142→157.018 ms、
  B 1808.657→85.873 ms、C 1804.075→78.481 ms。仍有原写回、
  A→B 无页释放或原生预复制、原生 D、FP64 和 RAW34 的独立证明。
  跨 owner 的阶段诊断，未测延后写回及整模正式净收益。回执
  `5e3c304e0c6003ee5acb2bafa9d357218325bde5b83e7607a37a5eb11f62f5ca`。

- **官方 NPUGRAPH_EX 公共栈真机否决。** 四 rank 确认厂商后端实际
  选择，GDN 的 UNIFORM_BATCH 使请求 FULL 降为 FULL_DECODE_ONLY。
  大混合实际没有 FULL 图。实际 FULL 与当前原生状态通过，34 路
  HTTP 闭合，但测量请求逐 token 仅 28/32，热身 2/2。相对冻结
  原生 PIECEWISE 126.07061 tok/s，实测 116.66373（−7.4616%）；
  混合 94.51949→101.11027 s。保持同模型和负载，无 BOLE
  净因果结论。否决回执
  `14d9008cd7df117fde37a17c685d2debab349d2682d2679bacc7d52ac23a9a6d`。

- **BOLE EARLY8 双层两步均走位图快路径。** 四 rank 两层两步共
  32 个真实快查回执，原生 C/FULL、原 FP64/状态/RAW34 均通过。
  同形状步 697/698 耗时分别从初版双层 7.64491/7.67172 s 降到
  0.69487/0.76650 s。相对同配置原生 135.02437 tok/s，
  候选为 133.20314 tok/s（−1.3488%），TTFT +0.0473%、
  TPOT +2.3672%、E2E +1.3537%。此结果不含首帧双重旧区间查询，
  仍为两步诊断。回执
  `8c0b11764e33c0d27689d42e584cd1f7cd8022eb9bb6992caab6b43f2a8e4ad6`。

- **DeltaLog A 的真 tape 归档与独立 CPU 双深度。** 原写回和原
  ABCD 34 路在真机通过。首次定为融合乘加，4 rank 的原位级门槛
  否决。用同一目标机 A 的真 seed/K/U/gamma，将缩放、U×K 和
  加法各按 FP32，独立 NumPy 在四 rank 256/256 双深度、128/128
  实际选态逐位通过，rank0 最大绝对差 0。首个融合回执和同源
  独立非融合回执分别为
  `490d59cc7a290a15b7a539506f664f1b04a8dc0e5d56143d557fda41576d418f`、
  `a4bec4b8585f4ee8d3579e8e5c6e343b171ade9bc9b3ab366ee8d96ae572b91f`。
  数据和读证留在目标机。未测延后写回及吞吐收益。

- **FULL64 捕获通过但首请求资源否决。** 修复采用真实 GDN
  词法绑定和底层 FLA 后，四 rank 的只读 tap 均捕获成功。
  对照的整个图捕获 0.34 GiB，试验 0.79 GiB。rank0 编译后
  物理余量从 980,353,024 降为 490,053,632 B，首个原生
  采样调用收到 aclnnReduceSum 207001 和 driver OOM，无有效
  HTTP 结果，清理完成。带大量 Torch 临时的图内探针不续跑。
  启动否决原回执 SHA
  `7f4b600b41fe1a0707b0c0b3fe6e1b2dbcf5107ecdbcc295a49db235e8399349`。
  另外物理 3 单行直接 CCE 图组件首次在原位级门槛拒绝，尚未
  归因算术或图内顺序，保留回执
  `d6a1d28b9b697a92c09fcae4edda1a822ec5125ef53e1d2100c855433b845911`。

- **FULL64 预分配的原生私有采样真机通过。** 同原生图的 4 rank
  每 rank 实际峰值增加约 2.38 MB，reserved 与 reserved peak
  增量为 0。原生满批图的一行实际 BF16、两个 FP32 深度、
  原 FP64、原生 draft 与 34 路逐 token 均通过。禁止采样时
  实测私有结果不变。V3 的实际图和原输出通过，但记录变量错误
  将设备戳写入应记录主机时钟和张量摘要的字段，保留否决
  `5e5296cb6e0514d24fa5a625baa86ea5e1cef24df9f64bf82220fbca58f91012`。
  同算子、资源和数值门槛下，新 V4 真机所有字段及独立门槛
  均通过，回执
  `bf01b1b35edb7a7c20a0b7293076a4c72ebb7863f23f6242e2f3cc711a385c55`。
  当前只读采样无候选发布。

- **单行 CCE 同输入三路实机诊断。** 发布版同输入 B1 和归档
  B32 的原结果一致。急切 CCE 和纯 CCE 捕获重放各两行的 BF16、
  两个 FP32 深度和原 FP64 通过。Torch 生产、CCE、Torch 消费
  混合图中的第一行失败，最终操作数与设备结果消费核查均通过，
  现有回执将问题限定在混合图交接或可见性。物理 3 回执
  `c06d8400ad8730327ece861e236e7d11c6d8aa7debf117f48762f7bf607994a2`。

- **BOLE 选态设备与主机真机同一。** 同一实际流和事件之后，
  两步两层四 rank 共 16 个选态事件的设备逐字验证与原主机
  SHA 完全同一；原 Conv、填充、未选中态和 34 路门槛保留。
  对齐前原阶段每 rank 中位 567.807 ms，队列及设备尾部各为
  0.876/4.672 ms。同层原选态回读约 21 ms，保护扫描前、后
  约 32/31 ms，源输入整文件摘要约 39 ms。不同 rank 等待
  与原检查有重叠。观测回执
  `1d3f58b4425c5bb8f12e1a3836aa4f8f4bad736fa38c5442f57d90cfb18fda40`。
  同一真实 owner 已生成四 rank K1 私有芯片编译缓存，原 34 路
  验收通过。采集回执
  `e116061fe274f7582e0fc7cff2c7d6f71be34708e5fa15e5f7ba3e7c2d7505b4`，
  暖启动收益待独立测量。

- **BOLE 纯 CCE 整模 FULL64 影子真机通过。** 单卡原生图
  纯 CCE 前置、正向、两个深度和消费保持与真输入逐位一致，
  实际撤销、陈旧租约和一 bit 差异检测通过，回执
  `5c5cb753a85a8ac186436add6f22c823237c6495b8e49364fd50b32e8e66276b`。
  同封存实现上到真实 Qwen3.8-27B TP4，四 rank 各一行 L0/Q2，
  候选 BF16 和两个 FP32 终态逐位一致，原 FP64、显存、真实
  撤销及 34 路保持。原独立脚本在读原生标记前没有恢复已签真
  机组件引用，保留其否决 `1ea98f00…`。同一物理 owner 先恢复
  引用，再运行原独立读证并以新路径落盘，真结果
  `3c201ab2841f959dd34576d6071d75beeb4fc8a8e9142b340f5747cb834d170a`。
  原生承担全部发布，暂无 BOLE 净吞吐对照。

- **BOLE 选态重复主机读回省略真机通过。** 两步两层四 rank 的
  16 次实际校验使用同一采样结果与原设备逐字核对；完整
  Conv、padding、未选中态原 SHA、原 FP64、C 和 RAW34 保留。
  整模 132.98003 tok/s 对同配置原生 135.02437 tok/s（−1.5141%）。
  相同旧快路径一次为 133.20314 tok/s。现实现附带的额外前查
  /尾查中位 15.549/1.983 ms，本次无整模提速。回执
  `c59742eb2bb308b9d7427aa11682662a0d3c2e57568f3f06438dc009c0675bd8`。

- **DeltaLog 私有 A、原生 B/C/D 界面真机通过。** S3X 首版因
  写回前综合门槛未过中止，未写入规范状态。R2 从当前真 V64
  tape 取 gamma，并用原 SIMD 算术在既有私有区重建。四 rank
  的逐行数值、原银行字节、HBM、lane 均通过后，实际只写入
  32 个选中槽；原采样状态与全部4个 ACK 在原生 abort/update
  前成立。原生 B/C/D 状态、原 FP64、34 路全过。通过回执
  `76d4af7c77b79690082bc60b53f1c8b8882d144e2851b0b85cb5e7dbc6c7fb96`。
  写回仍在 worker 返回前，未测跨进程延后写回、设备流量或正式净收益。

- **BOLE 预分配主机选态池真机通过，整模较慢。** 提前准备的
  四 rank 缓冲在首次 warmup 前封存，16 次实际使用、撤销、
  原保护字节及 34 路输出独立通过。回执
  `653fdb0b4367dd905f26abd7fab49c7fe13a2d0c5b4d1b49e3f5cd88f07d5dcd`。
  同配置原生 135.02437 tok/s，预分配候选 132.47121 tok/s
  （−1.8909%）；TTFT、TPOT、E2E 分别增加 0.3115%、
  3.3600%、2.0282%。与未经预分配的 132.98003 tok/s 相比，
  端到端增加 473.238 ms，候选实际接管的两步合计增加
  500.100 ms。三次可核对的 409 个实际迭代逐个形状相同，
  分段回执 `beec892a0270303e41e376e1013d33a53b08e19ea58ea29c26fa45e15c099163`。
  新 host 读证两层中位用时由 90.171 降到 9.911 ms；
  另一 rank 的前后保护扫描仍是实际尾部，等待与扫描重叠。
  保留该版本作正确性证据，同配置净优势待新接管路径。

- **DeltaLog R3 跨 worker 私有态真机通过。** 原采样返回后，
  四 rank 的选中态仍在私有区。实际对齐参数证明 32 行均在
  原对齐核读取状态指针前返回。原引擎在 abort/update 前依次
  收齐四 rank 准备、写回应答，B/C/D、原两级 FP32、FP64 和
  34 路逐 token 通过。最初队列包装检查了 P64 标记，跳过
  完整 reader。保留原物理 owner 和单独的跨 worker 回执
  `1e7824a9bdec76134aa03372910c7da7ac203543388ca1e153031dbe387c5b7e`，
  再按该阶实际 Q2 入口复核同一 owner，完整回执
  `d1ac6594240c2af0d9e244c51702a1252b5e1b96168e4afa87d38ec071df27b0`。
  R3 仍写回 A，实际 A→B 无写回和流量待证。

- **BOLE 真实 B32 归档的单卡 FULL64 只读图通过。** 同一
  真输入的两次 B32 图重放，两级 FP32、BF16 和 FP64 均通过。
  两级任一位变化、真实撤销、旧代和重复槽均被检测。私有
  实际请求 30,896,160 B，规范状态候选发布数为 0。回执
  `523b6465dcdd5794d76e8baa9a7ff694b80bf85d1684b01b5b6078c7d6c8770b`。
  下一阶段在同配置整模四 rank 验证 B32 当前真实指针、
  预约图池和原链。

- **BOLE 保护字节结构证明真机通过。** 在实时存储映射和末端
  写入证明通过的两步两层四 rank 中，实际省略前、后各 16
  组保护扫描。仍检查当前选态、FP64、显存、原生状态和 34
  路。吞吐由选态版的 132.98003 到 133.48861 tok/s
  （+0.3824%），对同配置原生 135.02437 tok/s 仍为
  −1.1374%；TTFT、TPOT、E2E 对原生仍分别增加 0.1060%、
  1.9565%、1.1480%。回执
  `cbd5731cc23fe9daafb429537297835b0f59434206cc62f4baf4fe8034a8bbbc`。

- **真实归档 A→B 禁用 A 规范态物理写回的单卡组件通过。**
  下一步从已经算出选中态的私有 A 读取，规范 A 槽故意填为
  无效值。已释放 B BF16、两级 FP32 和完整 tape 逐位相同，
  原 FP64 数值门槛通过。B 候选只写原 B 已选中目标，其他
  字节保持，陈旧归属和地址别名拒绝。正式用户请求、实际
  A→B 流量和非空 A 日志组合尚待验证。回执
  `f28d7ce19fbba3c394f77481b67156e0dda14e948c7389c9f5d349f3263b071d`。

- **BOLE 与 DeltaLog 共享私有缓冲的两个真机组件通过。** 同一
  已签原生 L0 rank0 真 A148 和连续 B149，32 行选中槽与
  B 输入槽逐项相同。归属和同源记录
  `6e87f20ef5a721f28c6ccf69d1de8904a333926da885adcccb5f2b7166e216f9`。
  已展开的 A 使用同一 33 槽带填充的私有分配，A 未写原状态
  槽，B 只写选中目标。FP64、两级 FP32 和完整 B tape
  均过；回执 `607bccdb639e56571dd66143a3b6866c50ed018c75558faf11e50db43599d0ac`。
  非空 A 日志组件保持 A 初态，只追加实际采样接收的记录，B
  前向与 B 写回各重放一次。原输出、两级状态、FP64 和 B
  独占写入通过；回执
  `7a562a01ab8214730c2e80e36504ea51f749590787083c904d74c227d84f98b3`。
  两份均是物理 3 的真实归档组件，组合在实时 TP4 上的状态
  生命周期以及吞吐待证。

- **BOLE 两帧 B32 整模只读候选保留原数值门槛否决。** 同一
  真实四 rank 两帧中，候选 BF16、两级 FP32 与原生逐位
  一致，原 34 路完成，显存余量通过。Rank 1 第一帧第 12
  行 BF16 有 1 元素超出原 FP64 门槛，原生同值；两级 FP32
  和另一帧通过。读证外层信息合并了资源和数值条件，实际
  BF16 归因须查看 rank 原始字段。原否决回执
  `3a37f9cdcbc0ef10d2c924547793d0380d9f4fbf02dea7e0f6df369d82729802`。

- **同配置 BOLE 试验图的私有暖缓存可用。** TP4 实际重新
  加载四份原 AOT 图后，原 34 路全过。引擎初始化
  67.15→46.77 秒，原编译钟 56.66→36.90 秒。此处仅计
  启动，回执
  `e7de6bd4113ba543f931b56488242260c2e168235128c286b0cd0944167e1169`。

- **同一真 A→B 三臂单卡设备事件配对。** 六种顺序各两次，
  原数值门槛和前、后精确检查通过。原设备记录
  `327a9b3a7151ccddc5b29fff267118b3973cd63193d97737a5bb02c0f8ab41be`。
  原生两级状态写入均位于前向内，原统一事件表在 B 末尾还有
  空段。该空段曾把原生中位拉到 0.55179 ms。按各臂最后
  一个真实设备算子重新读证，原生 0.48147 ms，私有已展开
  A 复用 0.40158 ms（降低 16.5929%，12/12 更快），非空
  A 两个消费者各重放 0.50700 ms（增加 5.3025%，2/12
  更快）。配对中位相对变化为 −16.0888% 与 +6.0279%。
  独立读证 `bb9597aa0d8321bd201d0e9cb0f1899409aefffc26ccda78dbf45f1bb06e5984`。
  推进私有已选态复用至真正运行时，按冻结整模协议再验。

- **全 B32 原数值否决已精确复采。** 8 份原输入/产物摘要均
  完全一致。rank 1 第一帧第 12 行、token 0、head 6、
  element 17，原生与候选的 BF16 均距 FP64 最近 BF16 值
  2 ULP，越过原 1 ULP 门槛。回执
  `6a74e1f8765f7a787650f36a5347de73c52662a10d3af1fceca0abfff6244f6b`。
  已通过的早期单行独立方案因此单列，其范围事先固定，
  不使用本轮失败后的行选择。

- **先固定的单行 BOLE BF16 实际由整模原消费者读取。**
  四 rank 的第 0 行进入真正 FULL64 L0 的 core_attn_out
  赋值。每 rank 其余 31 行由原生提供，四 rank 撤销均用
  原生整批，原 FP64 及 34 路通过，候选不写规范状态。回执
  `3d897c63067b99715c6fd2cff0acecbba9f60f9340cac059767957c88754d296`。

- **整模实时 BOLE 私有 A 到 DeltaLog B 只读交接通过。**
  四卡 TP4 真 PIECEWISE 运行的 rank0 L0，32 个已物化
  A→B 状态的 6,291,456 个 FP32 元素与真实 B 原生种子
  逐位一致。B 的 98,304 个 BF16 元素和实际 tape 全匹配。
  两个不同接受类别的行取两级终态，共 786,432 个 FP32
  元素逐位一致，原 FP64 和 34 路通过，模型发布仍全部由
  原生负责。首次运行 A 回执参数重名，保留其真实 B 未启用
  回执 `c9e6b3a533028c9bd37a23dea89e7e088f08685449e9a3658b4725527b3aae24`。
  复测按相同资源和数值门槛通过，独立回执
  `652b468d8f48ad292a9b704590b632372f52008d619c31799775ebfb4674f0af`。

- **共享私有缓冲的真整模 B 已扩展两深度全 32 行。** 同一
  rank0/L0 的真实 A→B，B 的整个 98,304 个 BF16 输出
  及 12,582,912 个 FP32 终态元素逐位一致，原 native
  A、B FP64 和 34 路通过，四 rank 其余原行为相同。
  同一个 786,432 B 终态 scratch 复用 64 次，私有缓冲
  总请求 33,428,212 B，末尾设备余量 707,850,240 B，
  实际 reserved 峰值增量为 0。回执
  `9160661d4896530e754c61d3e3b1a4c6de498315a6490b5b2cb8a01fe820e11b`。
  当前原生仍发布与写回。下一主线在原生 Conv 写入边界和
  每步四 rank 一致选择通过后实际省一次 A 原状态写回。

- **组合开始在整模四 rank 真正省掉 A 规范态写回。** 同一
  已签 Qwen3.8-27B PIECEWISE 队列的 L0 相邻 A→B，四
  rank 实际使用 BOLE 的私有种子拷贝和已选 A 状态。原生
  B Conv 只变更授权的 32 个首槽区间。A 规范写入为 0，
  B 每 rank 一个写入者实际写 32 个选中目标。B BF16、
  每 rank 32×2 个 FP32 深度摘要、原 FP64、原生 C/D 和
  34 路逐 token 全通过。实际最大私有 27,951,104 B，
  最低设备空闲 686,399,488 B。主独立回执
  `f40dfb6a0ca73558aa72f9cbd48d9977a4fedf647bc260c69b77c2e9a8cc350f`。
  同次旧 A 回写单检仍记退出 3，该读证只适用于先 A 写回
  的 R3。当前路径保留实际独立写回顺序、原两级数值和
  端到端完整输出，暂未归因整模耗时和 HBM 实际流量。

- **同一配置原生与严格组合的整模诊断。** 新鲜原生
  127.19997 tok/s，严格组合 125.46079 tok/s（−1.3673%）；
  TTFT −0.0238%，TPOT +2.0897%，E2E +1.1694%。相同输入、
  模型权重、未启用 profiling 以及 PIECEWISE 真实整模证据
  `a540cd1e848b2fec1e9c9b85f3d1828cfa824a0e0d28ce358aa3ecb29eecfe98`。
  严格组合只改变 L0 一对相邻解码步，整模记录含验证开销。

- **减少 B 诊断的 R6 保留实时输出否决。** 真 owner 与
  单臂完整 34 流读证经过，但 R6 与新旧两个同配置原生
  对照都只有 31/32 测量流精确。第 22 号请求从第 490
  个输出 token 首次不同，两条 warmup 完全一致。409
  个实际迭代的请求数及 token 数形状相同，当前原因待定位。
  原否决 `e5b90554f8d898688cfa6cf30b0cb7471f32bbbc5cc76c73640f4b369f6f3634`，
  同配置对照差异 `388bd3949542a98b796124b14f11243887f66a8340147b49a9cf552d25e54f29`。
  严格版和两原生对照仍逐 token 通过，轻量版性能无验收归因。

- **紧邻第二对 C→D 暂缓接管。** 真值归档的 C→D→E
  四 rank 共 128 角色槽和原选中态均精确。实际 E689 的
  rank0/L0 有 1 个原生 BF16 值偏离最近 FP64 舍入值 10
  个可表示步，原门槛允许 1 步，两档 FP32 仍通过。E690
  已通过但不是实际紧邻后继，不可代替 E689。只读复核
  `fc9f01a7c46740e17fd9672511f0d94a8545443222824ed96219cc1c98113f52`。

- **本轮窗口结束，独占 2–5 卡已经释放。** 严格版末次复跑
  启动前只按人类时钟估算了测量余量。实际单调钟和入口
  的 180 秒清理预留只给该 owner 约 115 秒，实例启动
  期被超时保护停止，退出 137。未生成另一份整模配对。
  核对原启动身份后结束其遗留进程，实际四张卡当前无作业；
  释放复核 `72cc52f4ffa58b86e003e048e377ec508dac8d06e8a3b1c260b2e27362046bf4`。
  第一份严格版结果和原生对照仍有效。R6 晚期分歧读证
  `1c3511553a740ba4cc35c59c7d8311309a02820e911d274c746395bc5e82c842`：
  A/B 及紧接的原生 C/D 可重查，但分歧位置当前缺 logits、
  草稿、采样和缓存状态。

- **新 48 小时窗口沿用物理 2–5 卡。** 客户端 UTC
  2026-12-06 13:29:03 至 2026-12-08 13:29:03，目标
  单调截止 5793608 秒。原始租约和源码生存，活跃租约
  摘要 `a6a4f39918fe1c109676fefd3a97a6c47fd043ff19ae9d46a74902e64371d1c4`。
  每次上卡继续验证现有四卡锁、同 boot、进程及清理预算。
  续跑严格 R5 实际再次通过 A 无原状态写回、B 选中写回、
  原数值门槛及后续 C/D 的 34 路逐 token 对照。历史独立
  reader 固定旧租约导致首次真机读证退出 2，原否决保留。
  同一物理作业只按新 lease 身份重读，原全部其他谓词保持。
  严格 R5 独立通过回执
  `bb84cc67280638dd51b4d566f967843a967b6b08405a345be7055b02400f20e2`。

- **新窗口同配置整模诊断。** 原生 127.73248 tok/s，
  严格组合 125.91096 tok/s（−1.4260%）。严格组合相对
  TTFT −0.0105%、TPOT +2.6617%、E2E +1.4960%。同原
  模型、栈、输入、原生 MTP1 PIECEWISE 配置以及 34 路
  逐 token 对照。仅 L0 的一对解码步实际接管且仍包含独立
  校验开销。配对证据
  `f5a66684fcb55adfa3b495ffc14d9d089e1b2eaf766df9a8d242a1e2f26281a7`。

- **新窗口推进范围。** 第 490 个 token 分歧安排同一位置的
  R6 与严格版实机观察；按真实采样状态、cache 读回和输出
  链路判断，保持既有全量验收。连续接管先按原 FP32、
  BF16 和 FP64 资格测试新的 695/696，697/698 留原生核对。
  E689 原数值否决仍有效。原始整模诊断不作为三轮正式对比。

- **695/696 真机影子通过并进入实际写回。** 同一台 yyp 的原生 A/B、
  C/D 窗口通过原 FP32、BF16 和 FP64 判定。B 的两层候选状态
  均覆盖 32 路并与原生逐字一致。所有 34 个请求的输出一致。
  影子读证 `c4f14e3c5f23175a2c4e482218ca2b31311588084faa31fbd8ad2b4dc8553f5d`。
  实际严格写回的同一 MAIN 作业
  `BOLE-DeltaLog-Q2-live-late-695-696-strict-C32.KPiEjz5n` 已开始，
  终态与独立写回证明待取。

- **第 490 个 token 的有观察配对通过。** 首个观察器在原生
  SchedulerOutput 的 `kv_cache_block_copies=None` 处失败。
  使用实际发布版构造器覆盖 None、空列表和非空列表后，
  对照严格 R5 和轻量 R6 各通过真实 34 路。R22 的零基
  488/489 同前缀、调度形状、草稿、全四秩 L0 关键张量和
  rank 0 采样前 LM head/logits 按字节一致。配对回执
  `ed6df6101fb946704938f7bda6e49392a4d2a008d86b525d6ef7664937251f72`。
  观察路径包含设备读回和同步，原 R6 晚期否决保留。
  同源 R6 无观察队列 `queue-R22-unobserved-exact-r6.LXik6N2w`
  已接在当前严格写回作业后，定位结论以其实际回执接续。

- **695/696 真机严格写回通过。** 首轮启用态 worker 引用了旧
  686 原生凭据并在启动处拒绝。修复版按实际 696 影子证明
  绑定候选输入，保留原算子、阈值及独立读回。实际 A 无
  原状态写入、B 选中写回，697/698 原生接续，34 个请求
  逐 token 对齐。独立报告
  `56336aa643a9a98e2ebc9aeed08f79137f72b3719f4e210f26e735601b189bd3`。
  同引擎双段队列 `queue-BOLE-DeltaLog-Q2-two-disjoint-held-pairs.HKknItz7`
  已接到严格同边界候选结束后。

- **R6 两次无观察真机通过，保留历史晚分歧。** 两次 34 路
  逐 token 和 409 步同几何，32K/512/BS32 诊断吞吐分别
  126.74038 与 126.49993 tok/s，较原生 −0.7767%、−0.9650%。
  相应 TTFT +0.1574%、+0.2114%，TPOT +1.7658%、+1.9107%，
  E2E +1.0641%、+1.1693%。回执
  `f60a4aa66b8e249fc4934831f3c2be6295c3e788b371afa8fa75ec51fd118019`。
  历史原分歧复核 `60d76073c0288a95b8026ab4f062ac76a23900341269593c2943214c20d9686d`，
  三次均在 892 步缩减同一请求，894 步发出包含第 490 个 token
  的记录，首次不同的采样宽度晚于该 token。当前证据无法归因为
  请求离开或观察器。原整模失败仍需可复现的因果解释。

- **测量与下一段资源。** 当前 128.26808 秒的原生诊断含混合
  94.36312 秒和纯解码 26.31034 秒。若保持混合成本，+15%
  整模吞吐需要纯解码至多 9.57972 秒。混合调度范围预算回执
  `52cfcc8a521d0a47dd7720e288c5c8dba8fc495e6179ffe0e3ecdc8d690a0564`。
  B696→C697 单卡在私有 HBM 上限拒绝
  `c9b7e8d85cce1aebf8dcb270f593d4b1017826316d6e523ab26a7fa22dc3d360`。
  原上限保持，使用逐行连续播种及完整存储读回避免试验额外
  的跨行非连续临时张量。第三单卡队列接在双段实机后。

- **同引擎双段真机通过。** 首轮第 2 段因运行域仍与早段
  全局常量比较而走原生。逐段绑定其已签角色，原 device、
  capture、FIFO 三类条件保持。修复版两对独立 A/B 均通过
  四秩写回与 C/D 原生验证，中间原生间隔保持，34 路逐 token
  对齐。回执
  `437db80d5927aa7322ba1eb8684678cc466436543c4f338174bdff4ab0e3b435`。
  同 409 步几何诊断 124.98158 tok/s（较原生 −2.1536%），
  TTFT +0.1340%、TPOT +4.1448%、E2E +2.3951%，回执
  `57ea8d3218d6ff743f996436951a9d2aff5b188d007c174fee44d3448de18964`。

- **单卡连续 B696→C697 在原 HBM 上限内通过。** 同一私有
  arena 中的各算子操作数保持真实不重叠的地址范围。原两条
  时间步 BF16 和两个 FP32 深度均通过，6,291,456 个选中 B
  状态字与 C 原生种子完全相同。私有峰值 35,651,584 B，
  原上限 37,184,128 B。独立回执
  `32abff342f014b5ac924657f4f07e0becc81c6d43b219973c292ebd10e7a3b0b`。
  扩展至实际四卡连续 695–698 的无写回影子仍单独验证。

- **同边界与基准。** 减少重复读取的严格 R5 同几何、原数值与
  34 路通过，实测 A+B 从 1,503.7 到 1,361.83 毫秒，整模
  诊断 125.80944 tok/s。三臂读证
  `3c6174f5cebe38649dfd1f21abd0755a5fe09de8960d510282604110437bd928`。
  禁止逐步观察的原生长程对照在保留完整真实四 rank、PIECEWISE
  和 KV938 启动证明后通过原始 34 路，
  `dfbe6502093a838440ea35e4232d73cdb48df33825a171cbbf93798712987ab6`。
  首版旧日志判定将 metrics=True 写死。修复读取实际新协议的
  metrics=False，严格保留其他原启动条件。此原生对照只用于长程资格。

- **实际连续四帧及恢复。** 695–698 同一 L0 私有链在四
  rank 上接管，前三帧无候选 canonical 写回，末帧仅发布
  128 个已选槽。原始 699/700 和 34 路输出独立一致。
  回执 `2ed65a5b2473125baa6b1990cc31669491cd260c898f35bb17362c5db4a8a5a5`。
  同 409 步几何诊断 124.85733 tok/s（−2.2509%），TTFT
  +0.0043%、TPOT +4.8158%、E2E +2.7168%，
  `0f16db29987e6dc50b4cd9b050bf28a75fdae3f774b56cfeb013cb7e1699d7bd`。

- **关闭逐步观测的双段长程资格。** 实际双段与原生间隔及
  34 路逐 token 对齐；单个长输入集合通过，
  `5a2283642b01d0a9164966a23c372326ea126b6f762bba383328907a6fc56971`。
  同口径诊断吞吐 122.57618 对 128.08223 tok/s（−4.2989%），
  TTFT +0.3867%、TPOT +7.0114%、E2E +4.1175%，
  `c9a569624d5ec93d74d1acf0c88b96f484becc3f5b51a4c47f6736c65386d28a`。

- **48 层原生状态与后继实际接管候选。** 四 rank 的三个
  状态组在相邻真实步的 96 个视图保持状态身份，观测范围
  无原生拷贝或重置，34 路逐 token 对齐，
  `301beb5822be3113201e1495b19eaabbe0500477c9f2df2c9a07b928b88fcbea`。
  699–705 另一次真实原生采集得到四秩当前原 carry，701/705
  的原 BF16 否决保持，702–704 可作为候选段，
  `40e39a4e935815adfec65ce7eba960e83e1ee1166f71ba291e644dd8a10d8c67`。

- **生产形态四步连续接管。** 禁止逐步观测后，695–698
  和原生后继通过一次实际长输入重放，34 路逐 token 对齐。
  原读证对阶段映射的 JSON 字符串键与内存整数键比较失败；
  保留原回执，在独立目录用原规则重读，
  `3856fd633847d727a716815a25e6bd29275e06d8b921073cdac37ff62f3f8084`。
  单轮诊断吞吐 124.30073 对 128.08223 tok/s（−2.9524%），
  TTFT +0.1013%、TPOT +5.3352%、E2E +3.0489%，
  `31289363e7e7c40a1334af17ddfb973883ae185f6e085ca8ac0ca48f646c1eb6`。

- **原生纯解码设备剖析。** 同一真实模型的第 1 和第 12
  个满 B32 Q2 帧，各采集四秩原生 forward。48 次原生递推
  总计每 rank 每帧 5.445–5.488 毫秒，独立原生 34 路精确，
  `4c45535d2e794a03de33add2efbdf0a6b9d2ea4c91808dd566277781570091c9`。
  两个剖析范围分开报告。把最大观测算子时长视为 108 个
  满宽步各自可全部消除的时间，只得到约 0.464% 的条件整模
  收益。混合及其他工作固定时，+15% 需要跨整个纯解码段
  约 2.746 倍加速。预算读证
  `2e5fdb2fa871b9eb2ebf7256f4c3fd6ad7f5b7aa404baa1ff350e7559b948645`。

- **R22 错误分支的跨实现证据。** 重新校验七个真实 owner
  的同请求与原始 SSE。旧轻量版、V64 和 affine 都在原生
  B11 的第 894 步首次偏离第 490 个 token。轻量版与
  V64 全 512 个输出一致，affine 只在后面的零基 509 和
  510 再分歧。当前通过臂保持原生序列，失败帧的采样前
  数值未留存。回执
  `795ed9f0ba3233d3a8e1d47c0122222834a0835f32e535be5dad5d7441d85dc7`。

- **通过但未带来整模提速的合并读回。** 两次同边界复制
  共用主机视图，全部数值和 34 路逐 token 对照通过。
  同配置单轮诊断 122.72672 tok/s，较原生 −4.1813%、
  较未合并四步版 −1.2663%。较原生 TTFT +0.4615%、
  TPOT +6.9437%、E2E +4.1121%，
  `71c76e73fe406267f9b2768dce4461ac3e894e00f2446207662b9a028bc01711`。

- **原生否决之间的三步单卡连续链。** 卡 2 上真实选中
  700 状态只写回 32 个槽，真实原生 701 从同一存储读取，
  原 BF16 否决保留，
  `18e73cd38090a6e81a1c9d3b33cfce6adbd18170acf6b3002a46cd7477f6a431`。
  卡 4 上真实 701→702/703/704→705 通过。中间共用
  一块 tape 和私有状态，最后一次只发布 32 个槽，705
  原生从同一银行读取，物理峰值 35,651,584 B。两端原
  BF16 否决保留，中间两套原门槛通过，
  `38d2fedf2038c602630d9c3a084859c91c4a8328ca6ddf1976920060e6eb11dc`。
  这是 L0 单卡算子链，未运行完整模型或公共采样器。

- **L4 真实层间证据。** 卡 3 上真实 698→699 L0/L4
  按层复用相同 tape，在单卡闭合两层原生深度和下一帧
  种子，
  `c801b9e2f1e86e383ce1c9696faa348243f02775d782904c113f21eb2d5dfa98`。
  另外四卡真实 695/696 L4 观察的物理坐标和样本在各秩
  独立通过，A→B 连续一致，696 原生 BF16 单值超原门槛；
  整模两层写回保持禁用。数值读证
  `b53b310a1f7ad7e4ab49f5bd7046962011b1bd48c1f05bc84fda53cf165ad3cd`。

- **四卡六步和另一段三步影子。** 702–704 独立同原
  BF16 和两个 FP32 深度，701/705 原生否决保持，34 路
  完全一致。原汇总因变量名遮蔽失败，在同一已退出 owner
  独立恢复，`01812e0c40f08c6ed396c819b494c98bf1176f149ce837fff189da42b61f0745`。
  同输入相邻 695–700 四秩六步独立影子也通过，每 rank
  同一私有平面，随后原生 701 接收完全相同的选中状态
  并保留原 BF16 否决，
  `8f2c99c6c1610e990dbcd438175150d46a0c8cafb3e03900dbb10cb4a1747080`。
  702 真写回首版在四秩 BF16 和 FP32 验过后，由旧窗口
  的采样深度断言中止，当前阶段的签名修复另行真机。

- **原生 L4 与冷启动状态。** 698→699 L4 真实同流、同
  tape、零 pre-copy 四卡影子与 34 路通过，L0 遵原生
  入口，`4bbae5d405d54f45befe4225bcdf7ed73cd7309fdee099d5f3aef7244ab85c8a`。
  原生冷前缀 16,385 token 的原始 gather 四秩均验证
  196,608 个 FP32 正零。引擎普通单应答路径的原读证只在
  其 update 现场看到两秩。已退出后补核同一冷请求的
  四秩记录，`9f3e62e931a4556f6a72ab151c591229e792971360a726b294738412a1572d89`。
  冷首次使用仅作该范围证据，退役槽复用另验。

- **702–704 四卡真写回。** 每步使用本次真实采样深度。
  702、703 保持私有，704 合计只写入 128 行已经选中的
  FP32 状态。原生 705 消费同一状态，保留 701/705 原
  BF16 否决。独立复核了 34 路完整输出，
  `e8667808a56ed6b4b336bbab5daf2bcb5f66e61861d7f8e7a77160485e194398`。
  同输入、同调度几何单轮诊断 124.588 tok/s，较原生
  −2.462%，TTFT +0.385%，TPOT +4.375%，E2E +2.635%，
  `5a8a2e03b24a345e6502fe0fd1d88ac02417df04872ff9cb76cc7cc8efc2ba58`。

- **消除活动段的重复主机读证。** 真机四步中的
  12 个私有目标均采用同角色连续原生证明，完整 34 路
  闭合。实际移除了原生 after-pair 的 704,643,072 B
  设备到主机复制，读证
  `7162ac9f979aaca89352cde4bd669abee3c3f15de3542b45ef74d280422cdd4c`。
  该 owner 额外回退观察失败，已单独保留。纯净版本的
  性能仍单独测量。

- **695–700 四卡连续写回。** 实际 696–700 每步以
  当前角色原生预复制收据准入。候选 695–699 保持
  私有，700 只写回 128 行，原生 701 接续并保留
  它的 BF16 否决。34 路逐 token 一致，
  `a17fe965350ca75fe239bc398296eff29affe528f7d09cb501a5e58e05c47b1c`。
  同调度几何单轮诊断 120.917 tok/s（−5.336%），
  TTFT +0.632%，TPOT +9.926%，E2E +5.871%，
  `b1674e8ef0679476009f0b8b2bd971483821a8196c114318460398298949f22e`。

- **宽度修复的实际负例。** R05 修复臂只恢复 29/34 路，
  第一处 R05 在输出偏移 399，R22 仍在 489。
  R05 当期为原生 B32 Q2（动态 tick 759），原生臂的
  因果探针四秩通过，修复臂在真实偏移 400 宣告漏捕。
  原读证重置了候选尝试，不能据此归因算术，
  `503412ec1fe631cd86fbb129f52885af7dbbade2bac56045af3a97a4504f32ba`。
  当前修复臂采在同一发布栈中保留各步的准入与故障路径。

- **双层发布和紧凑组件。** L0/L4 真机 698–699
  发布通过，原生 700/701 接续，34 路逐 token 一致。
  冻结原门槛及真实正负帧，
  `26bec567c38818acc1056767343c03e715e2c16a1de13b7c68c997aff249ba0a`。
  排查开销用的双层帧诊断约 −10.821%；前一准入步与首发布
  帧的观测耗时不可作为无观测整模收益。
  卡 5 上紧凑 702–704 独立真帧通过，705 原生按真实
  同槽消费。私有峰值从 35,651,584 降到 31,830,016 B，
  终折叠设备间隔 0.192 ms。三臂完整路径另测，
  `594813536e66fe81ad28625a27f767d311897647475b9bb0ace93b4c1a1bb2ea`。

- **第 490 token 共享错误分支。** 当前宽度修复虽结束
  全部 SSE，R22 从 489 偏移首个不一致，512 token 与
  两套历史轻量失败 R6/V64 全相同。首错在实际 dyn912
  原生 B11/Q2，前一实际 frame 仅发布原 488。未改变
  候选接受条件，仍欠同一因果输入的真实状态与已处理
  采样分数，
  `3c17cdbe2493e0c8213d6fc7b3b6944585ed18909d2c83431a309dd04c451979`。

- **关闭逐步观测的四步结构版。** 四卡实际去掉
  704,643,072 B 专用读回，原数值、状态和 34 路输出
  通过。实测诊断 123.845 tok/s，原生 128.082 tok/s，
  吞吐 −3.308%，TTFT +0.305%，TPOT +5.657%，
  E2E +3.319%，
  `e57c63b28be1e4391bea7c325ea9d53d0fa6ccd37a50fc218db8ac95855ac8d8`。
  对照的物理证据已作为 V4 同配置三对的长程准入。
  V4 固定候选和原生各三次，15% 只作为任务准确率触发值。

- **V4 三轮正式配对完成。** 同一 Qwen3.8-27B、
  32,768/512、并发 32、TP4 和 vLLM-Ascend 0.30
  原生 MTP1。结构化四步版的三轮吞吐 123.705、
  123.124、123.511 tok/s，对应原生 128.102、
  128.435、128.549 tok/s。三轮皆通过 BF16、
  FP64、四秩状态和 34 路逐 token 对照。配对中位
  吞吐 −3.919%、TTFT +0.639%、TPOT +6.495%、
  E2E +3.939%。15% 任务准确率线未触发。
  独立原回执
  `18d1e4de67b9d38fcb8a35cfd0bbda7188656dc286cd2d1e5a6594a06faabc02`。

- **同源单卡种子至写回时钟。** 原生 0.552 ms、
  物化私有状态 0.816 ms、紧凑日志 1.270 ms
  （六序位配对设备中位）。角色、状态门槛和 705 原生
  接续通过。紧凑版减少驻留内存，当前组件设备段耗时
  增加。此证不等同于 TP4 全模型，
  `b6946b3153aff9b56c88df0326d7e6367c08ee3f45ae812eed1cd1605d353dc9`。

- **正式启动门槛恢复。** 依次补齐 owner 的四卡逻辑
  可见映射、原宿主历史模块路径和明确关闭遥测的图
  就绪读取器。第三个旧 owner 四秩图捕获实成，但在
  计时前清理退出。按同一组原日志映射 metrics-off
  谓词后，原固定 KV938 与容量门槛不变。三次启动失败
  无计时，完整三对采用原冻结运行计划另签。

- **宽度定位的实机原因范围。** R05 绝对位置
  33167，两臂同一 causal prefix、相同当前原生 L0
  状态、Q/K/V/g/beta 和 BF16 递推读数，经四秩
  独立检查相同。处理后 score 排名和 argmax 各秩
  分歧，双臂均走同一实际 target 分支。旧 29/34 仍
  否决。K3 配置原生 FP32 状态相对当前 raw 开始
  30,720 B，K1 为 20,480 B，按安装版 reshape
  取得同层的实际原生存储引用后才复核成功，
  `f9fb6b36b443cd2f6bdbb629aac673c7d16b37cf5c1c0907cb653914f1544770`。

- **隔离短草稿对照。** 当前原生 pure B32 Q2
  的 K1/K2 proposer 双臂在真机确认第一草稿和原
  采样精确相同，全部四个实际 rank 及四组当前页
  归属经过认证。FA 从一个 896-token 物理页投影
  为七个 128-token 逻辑槽，到 worker 核对全部
  当前列。Mamba 仍按原物理单元。未发布第二草稿
  或进入下一目标验证，`8d9a957e9a438963f15c28af99e6c90991a2f83ef23f981b1188dbc7d5978b3e`。

- **状态快照取证去重。** 12 个真位置均使用原两深度
  计算已采集的快照，省 301,989,888 B 和 384 次
  D2H。RAW34 与原数值通过。单轮 122.708 tok/s，
  相对于上一个结构版 −0.918%，未加入正式接入。
  独立比较已完整写出，外层旧文件名签收失败另行
  恢复，`e5448a50efded216c5b2d170737199eb45787c9167a30fe90c0be919b1a524a5`。

- **同一 owner 完成前六步、原生 701 和后三步。**
  真机 695–700、702–704 九步各自通过原 BF16 和
  两深度 FP32，原生 701 与 705 的否决只限制候选。
  700、704 分别写回 128 行，其余接管步的原生写回
  为零。同一真实 701 原生采样/align/engine update
  后重新启用，真实 705 接续，完整 RAW34 锚定
  `4406980f0858629593c61918965aea55ccc75ff4a1e1bbbb94ab956d42ae0b37`。
  持久化后的九步单轮诊断 120.385 tok/s，较同几何原生
  −5.752%，TTFT +0.239%、TPOT +11.790%、
  E2E +6.751%，`69b1e36b527329994cf2d5f889be444e931fc51be0f165d4194028ced11ec358`。

- **R22 第 490 个 token 的实际比较边界。** 原生
  和修复各返回 34 路完整响应，29 路全输出相同。
  位置 33257 四秩 L0 原生 FP32 因果状态、五个递推
  输入和 BF16 递推结果逐字相同。rank0 的 LM head
  输入及施加约束前的原始 logits 已不同。两臂均为
  B11/Q2、22 有效且填充为 32 行，所选深度分别为
  一和零，处理后分差都为 0.125。下一次比较从真实
  模型切分点查找首个不同张量，保留原宽度否决，
  `d12574e1a53e28b94466392ab6ccf948d0817906029d027c21c38a85ff28c3fc`。

- **单卡物化 seed FIFO 启动否决。** 物理 5 的
  原生 702–704 和 705 返回读证，重复槽位明确由
  原 guard 拒绝。进入物化臂之前，父级实例中的
  Frame 与新增方法同名，实际调用报 TypeError。
  本次无 FIFO 臂计时，原报告保留，
  `1521239da30d53e90f2f9122b3367381648d20c94589063343f69f7202bfaa27`。

- **四卡首个真实 B32/Q3。** 两个 guest 在一个实际
  MAIN owner 中串行；原生 Q2 对照退出并释放物理
  2–5 后开启候选。装机 `_update_after_schedule`
  的前置零在途与原输出宽度增量分别验，同输出、同
  请求对象。此前 guard 在返回后要求零，在真正启动
  后无 target 证据，原失败保留。候选唯一 Q3 发出
  96 个 token，全与原生同因果位置相同。所有四秩
  L0 FP32 状态及 BF16 卷积历史各 96 份全匹配。
  独立原 FP64 与整模计时仍待扩大后判定，
  `30c6cddf34e63cff0c3f0f02a296b4681615881151ee7245b1919fc8ed0b42b3`。

- **FIFO 命名修复后的真实容量否决。** 实例绑定
  修复通过同装机 CPU 控制，真机进入物化臂，但该
  warm scope 触发既定 HBM 上限，原 owner 没有
  保存实际超额度。下一变体对照既有 backing 布局，
  保留 37,184,128 B cap、原数值与计时段。原失败
  `82844e168f255000847f7ce8c515ea932403eac88777989e8ee4ad39a79f2644`。

- **九步合并读回，原数值通过，吞吐诊断未获益。**
  保留完整和保护区两个原 SHA 域，一次取回每个物理
  页，按 28 条真机秩步回执预计减少 896 MiB 和
  2,688 个阻塞传输调用。三臂 409 个测量步形状相同，
  三组逐对 RAW34 一致。原生 127.732、旧九步
  120.385、合并读回 119.822 tok/s。新版本较旧版
  −0.468%，较原生 −6.193%，不晋升。正式性能仍
  沿冻结协议重新配对，本次使用原诊断遥测，
  `daddb5e9847d81ac135f499e59735dc917671ff1a4b81f9d9ed180e01b193e9c`。

- **R22 已缩到 L0 递推后与 L1 输入之间。** 两臂
  对各自原记录均为 RAW34，四秩 L0 结果不变。rank0
  真 L1 递推入口的 QKV、B、A 已不同；L3 及输出头的
  差异为后续。已存编译图 submod_2 原重放参数可观测
  L0 Z 和原 residual，并读自然返回的 L1 residual。
  只在后续有用途的真实配对中挂同一只读观测。
  native canonical 读证位于原 model-run，另签恢复
  `5a3effe09116937a7971a23a4b776aa01eac5bc034986db88850a79457380bba`。

- **K2 双 Q3 真序列通过，原冻结数值 VETO。** 实机
  1088/64/BS32 的两步各 96 个 token 和回落 Q2 的
  64 个 token 与对照逐位置相同。各秩真实选态及
  causal 历史同样相同，48 层需要时执行原生回落写入，
  `4cd9648a2a75bf8b3c40919ca172a4621014eac913125a6fda144d9b22d5cd82`。
  原独立四秩 FP64 重放的八个 FP32 均通过。rank1 两步
  BF16 最优可表示误差比分别为 0.003332171855 和
  0.003539489096，均超过 0.00303。rank2 后一步有
  一个旧 1 ULP 失败，原双判据交集有合法 BF16。
  原失败及恢复独立留存，无正式计时。最近可表示下界
  `ce3d3f0f3c2265ef561683b59374ebf6063cf4ac8ac4c2c2815f857760534184`。

- **单卡 DeltaLog FIFO 真配对通过。** 原位 guard、
  702–704 的 FP32/BF16、原 705 续接及 37,184,128 B
  峰值门槛不变。warm 验证读取已分配连续 backing 后
  门槛通过。旧否决未留实际超额量。三帧设备段
  FIFO 0.6372 ms、物化原调用 0.8309 ms、原生 0.5725 ms。
  六序位配对中位，FIFO 较物化 −22.95%、较原生
  +10.70%，保留两臂真实窗口同输入，不计整模收益。
  `c18e0d6ac77a65e0bd66bfbea367210f0caff4b34cc2d84971fba830f0b1d978`。

- **Conv 只读摘要去重。** 12 个真实位置均省掉原
  可选的 768 次前后 BF16 prefix 摘要读回。原 Conv、
  安全补集、RAW34 和完整后续原生均通过。整模
  123.589 vs 128.082 tok/s，较原生 −3.508%，
  较同配置 clean 四步 −0.206%，不晋升。正式读证仍
  使用已签三轮，`a4943190de9f6d0959ed0da06488ccb1e217cc36cbfece99605202b409672732`。

- **DeltaLog 物理 5 的直接 seed 与全帧守卫。**
  真 702 不 materialize seed、原生 root 逐字不变，
  私有 32 行及之后的 703/704/705 原流程验证通过。
  融合全帧守卫后所有六个序位的设备段快于旧直读，
  配对中位 −4.389%。与同轮原生设备段相比仍差
  +1.528%，两臂设备中位为 .58318 和 .57663 ms。
  错租约、重复拥有两类设备负例未改写状态或载荷，
  原峰值上限不变。此为单卡组件计时，`3c91d665387266cf3fe45084df772caf8b603450e5b1a680c21cbb0144fe6e33`。

- **maxK2 实际 K1 独立前置。** 首轮四秩图实成且
  固定938，旧 host reader 早于任何测量卡在日志的
  遥测和配置宽度；真实日志正向重开后通过。次轮
  首个 warm 请求512个 token 与原生逐个一致，第二个
  请求的观察器在原生退场交接时终止，未测32个主请求。
  只据首 warm 真实 SSE 另签局部结果，
  `5015419819cf21c430a35ab701be53abc635c030ad9aa2bc311427d61aebdf01`。

- **配置 maxK2 的原生 K1 长程前置已通过。** 旧真实
  32K/512/BS32 运行两 warm 和 32 主请求均终结，
  零抢占。原 native 退场后有 33 次真实双列入队并
  在下一步进入 Q3，主请求仅 17 路逐 token 同原 K1。
  R22 在同旧偏移 489 首次分歧。旧回执保留，
  `dcddd33e344801d45cd07411888a54124c1f5f674699b67d3ddddaf4466730c0`。
  按当前有效 K 测试装机 drafter 余量，并让
  原 zero placeholder 使用相同当前宽度。真机复测
  四秩都核验 940 个原 proposal 为一列，实际
  33279 配置宽度2不足、有效宽度1可执行，无 skip、
  无抢占、原 RAW34 全相等。此为无候选前置，
  `074952656a63621dd142fce5409c58d111f2cddfbdacef6043bbb7c77d92fa08`。

- **BOLE 长程单 Q3 的原生 A 已成。** 原 32K/512、
  BS32 长序列、四个连续 Q2 真位点及每角色至少 5
  个位置均有同 owner 四秩证据，原 RAW34 保持。
  FA 真注册名以 `.self_attn.attn` 结束，核对完整
  物理表与 drafter 注册后，原失败的后续位置已齐，
  `b01f4fa63080ccf7b01b9739c5300e2787a08ff4a3740245fb87176e507742f6`。
  首次 B 在权重加载后被旧同名模块的 bind ABI
  否决，未进入请求；经唯一源命名空间和实际
  Worker 加载入口重放签收后在原 A 基础上复验。
  本路单独保留原 BOLE 与 Delta 判定。

- **DeltaLog 省首步预复制已完成严格整模诊断。**
  原 source-native V64、原两深度及四秩 FP64 准入、
  实际采样后私有写入、后续连续写入、末步发布与
  两步原生读回、原 RAW34 均通过。首步每秩省
  25,165,824 B D2D，以及旧成对设备同步。原预复制
  曾顺带注册的旧选态 DSO，按相同 SHA 在原采样
  边界显式加载。实际 124.505 tok/s，较旧四步
  +0.533%，较同配置原生 −2.793%。相对原生 TTFT
  −0.083%、TPOT +5.394%、E2E +3.002%，
  `66e3f17f2df1fff5ce5be24090093ef36a070798340242340d2a5c44f4ac348f`。

- **BOLE 单次 Q3 长程真实否决。** 同配置原生 A 的
  32K/512/BS32 全程逐 token 一致。B 在真实 699–701
  步完成原生 Q2、BOLE 调度的单次原生 Q3、原生 Q2
  恢复。GDN 递推仍由装机原生算子完成。Q3 的 94 枚
  及紧接 Q2 的 64 枚实际发出 token 在同逻辑位置
  等于 A。两 warm、32 条主请求均完整终结并释放四卡；
  整体只 5/34 条逐 token 等于 A，BOLE 原数值失败，
  Delta 原数值通过。独立回执
  `7cde8b20c998ffdbc7187549d5fe850e5cee40c0fb480e823c7bfff7b246583b`。
  B 的 29 条分歧都在原生 Q2 恢复后至少 127 枚相同
  token，22 条仅在输出偏移 511 首次分歧。回执
  `4591d88a1bae4b863da3c9a8d11adbc96b3b0de67113b53b0239f3fb6c3d63f6`。
  恢复步 64 枚相等 token 中有 62 枚的步内采样序号已变，
  不能据此判定后续分歧的根因。
  `10c8a016d2d9840c2971dd06aaa32aa08bd711121dab34d36e2d526b33b91d80`。
- **该 Q3 两处 BF16 越界的表示能力。** 原 BOLE
  一 ULP 及 Delta FP64 门槛不变。长程四秩中的两个
  越界都有同时满足两套门槛的 BF16 码，保留先前短程
  双 Q3 有不可表示点的否决。
  `6d7efcc950026a4167af4ddbaff48320f22a7a71d558ba49dfe5a4285efb3cff`。
  对长程已留存的 589,824 个实际输出做 CPU 全域
  双浮点补偿投影重放，两套输出门槛均通过，原
  持久 FP32 状态不变。未做新的 NPU 验证，长程
  完整输出否决仍有效。
  `ace61da00dd4e59d5f7e9e018b36a06438f6c87d8a236308a6318a5f3e9335cd`。
  下一步在两个真实同臂重放中，以 R13 的实际采样
  分支和同逻辑位置原 logits 缩小首个分歧区间。

- **R13 首个输出分歧的同位置真机复核。** 两次
  四秩长程重放均与各自物理旧 owner 的 34 条完整输出
  逐个相等，A/B 的原始否决保留。输出偏移 327 对应
  输入位置 33094，真实前缀及前驱 token 相同。A 在
  原生 target 行 26，B 在原生 bonus 行 27，LM head
  输入、原始 logits 和实际采样评分已不同。两臂实际
  选中结果各自符合原评分，原始和处理后 top2 间距均
  为 A 0.25、B 7.125。最早已观测差异在 LM head
  前，下一层间核对要保存同逻辑位置的原生真实行。
  原始双臂回执
  `3812217cbc441f0d9b056c21c8fad17105266cf68eddbdab090c49cbe85de921`。

- **长程 Q3 补偿筛选先停在 CPU。** 保持原 FP32 状态
  存储并从每个深度的真实前态重算，普通 FP32 指数和
  K、Q 两个补偿点积在全部 589,824 个真 BF16 数据
  通过两套原输出门槛，36 个 BF16 字改变。条件筛选
  仍触及 7,815/9,216 个原 V64 tile，且装机 A2 的
  指数、规约误差界未认证，暂不占卡测试全量补偿。
  真机原有输出否决继续有效。全域离线重放
  `a4990ab2ba015b0e7de84e18dcbe630e67a6aed3f4e6fa092230475b5779f808`，
  条件选择覆盖率
  `5e1a21a7815212a15749ffd77d0b07fe5c0038018f5f8a62282a8dbc008db315`。

- **4096/4512 原生预算配对保留否决。** 两臂真机
  物理 2–5，原 32K/512/BS32，零抢占，同 532,480
  实际上下文输入，物理容量门槛保持。4512 有 45 步
  真实 mixed 装入 4480 上下文位置，mixed 147→128
  步，94.879→92.698 s。吞吐 124.974→129.497 tok/s
  （+3.619%），TTFT −2.180%、TPOT −2.967%、
  E2E −2.628%。主路 23/32、预热 2/2 逐 token
  相等，现有严格判据不允许使用 4512；该项只属
  原生引擎诊断。独立回执
  `30a661cd6176b78ca5f1685f4a50ddaa5b4abb28004c60cf23b4e17bd58babe2`。

- **两个原生调度改变复现相同的首次分歧。** 原生
  4096 与始终实际 K1 的真机对照全部 32 条相等。
  4512 预算与单次 Q3 分别独立改变调度后，R13、
  R22 在各自偏移 327、279 得到相同的首个偏离 token。
  4512 路径未读取 LM 隐藏态，目前只证输出相同，
  尚未建立共同算术根因。独立原 SSE 对照
  `79f7d6bab7a118534d269c9f577e2fe2f8b3ab72ba0078b538dc4af9d92fd768`。

- **A2 HCCL 单组实际组件否决。** 两种 mixed 和
  满批纯 Q2 同尺寸固定 BF16 输入的 TP4 对照完成。
  大尺寸设备每次约省 0.127–0.136 ms，同时保留强
  抵消输入的逐字不等和原生重复不等。当前不推进
  服务替换。旧读取因目录非空拒绝，从真实已释放
  owner 复核运行生成物，无需重跑四卡。
  `eda902b3f15284c2d9b90e2365902edfc63b76e6d07d0318b42b536e90524586`。

- **4096 mixed 输入搬运真机通过。** 原生 4096／
  MTP1 的新增路径只处理真实连续的 decode 和
  context 区间，打包 QKV 并借用只读 g/beta 视图。
  原生输出合并、Conv、FLA、状态写回和调度保持。
  四秩各覆盖 147×48 次，每秩真帧核对 QKV 零偏移、
  gate 正偏移及原 provider 后字节不变。409 个实际
  形状、缓存 ABI 和原始 34 路逐 token 保持一致。
  吞吐 124.974→126.151 tok/s（+0.942%），TTFT
  −0.537%、TPOT −1.435%、E2E −1.049%。mixed
  设备阶段少 0.727 s，未改变路径的 pure 少 0.532 s，
  本次单轮数据为原生引擎诊断。保留首次 reader
  对安装版默认编译配置的字段形式否决。用原
  4096 两臂相同的真实有效默认值重新绑定后，旧
  物理结果可直接签收。独立回执
  `fd5928f7e033714df56e527f8551f0d29b7000907c949b5e5e5b13d372e5e59d`。

- **R13 实际层间对照缩小范围。** 两个新四卡 owner
  分别复现既定 34 条同臂原始输出、相同原生 logits
  与采样结果。位置 33094 的原生 target 行 26、bonus
  行 27 都在实际 64 个 Q2 输入的模型前向中。
  rank 0 的 L0 QKV/B/A、原始两种前态来源、
  归一化 Q/K/V、g、beta 和原 BF16 递推输出逐位
  相等。最先观测到的不同为 L1 QKV 和 B，后续
  L3/7/15/31/63 的 FA 输入已经不同。仍需核查
  rank 1–3 的 L0、L0 norm/output/TP/MLP 到 L1
  投影输出，才可定位确切算子。当前只读观察保留
  BOLE 原有完整输出和数值否决。
  `bf054693d1fb005a6711ffe0a23d6c187c19b2c41b02fd47cfd7614f24eae2ad`。

- **4096 Packed-Z 冷缓存配对。** 真机独立读回修复了
  引用缺少可重建的 bytes 字段，不更改原文件或旧否决。
  四秩都执行了优化，rank 0 与原生一帧完整 5,508,096
  个 BF16 值逐位相等，409 步形状、缓存 ABI 和全部
  34 条输出逐 token 一致。相对已验证输入分区版，
  冷缓存吞吐 126.151→118.444 tok/s（−6.109%），
  TTFT +20.794%、TPOT −2.236%、E2E +7.723%。
  原读证 SHA
  `f7277bb75c88151b228025c5755514bf32bc1bd6bece410dc2b4f2147a37796c`。

- **慢点归因。** 对齐的 409 步中，只有两步慢点
  共增加 11.574 s。纯 prefill 步内写入原生后处理
  的 Triton 产物；首个合格 mixed 步内先后写入原生
  gather、scatter、Packed-Z 和采样产物。原生逐位
  见证只增加 3.003 ms。其余 407 步也含未改变
  路径的计时变化，目前无可独立归因的热态整模
  性能结论。保持原生和候选同等私有缓存条件，
  允许精确签收的同源 Triton 执行组重新验证。
  实际时钟回执
  `676aab998c05557131654c50baf357a7668c77f690df845466f380eb0e55ee2e`。

- **共用输入优化下的严格组合诊断。** 关闭图指标，
  两臂采用 4096 活跃 mixed 输入路径及相同原生
  调度、镜像和输入。真实四秩 strict A/B/C/D、
  原数值、末步 128 次写入、两次原生后继通过，
  两臂全部 34 条完整输出逐 token 一致。
  原生 MTP1 与组合分别为 129.056、125.030 tok/s，
  净吞吐 −3.119%；TTFT 51.945→52.251 s
  （+0.590%），TPOT 131.775→139.209 ms
  （+5.641%），E2E 119.282→123.388 s
  （+3.442%）。计量墙时增 4.087 s。此为复核的
  一轮诊断，未触发准确率阶段或新的正式配对。
  `158f068de9c4209668c172ff6bf674021bd7755252df744b1f3e0da0a245ee34`。

- **4096 Packed-Z 热缓存新进程配对。** 两臂均以
  独立私有根复用四组相同已验证的 Triton 产物，
  候选另复用一组自己的 Packed-Z 产物。四秩在
  实际 Worker 记录这些缓存命中与驱动加载。
  原始 34 路逐 token、409 步几何和全部状态 ABI
  相等。单轮原生引擎诊断 122.617→124.435 tok/s
  （+1.483%），TTFT −0.670%、TPOT −1.650%、
  E2E −1.198%。Mixed 98.082→97.331 s，未改变
  路径的 pure 也少 1.251 s。此对照独立于冷轮，
  不把未经同轮匹配的百分比相加。
  `fc97bdbcbad62741b76d2addefe38dce9d8cfcc30b3df5ec184481ae65e63643`。

- **R13 四秩分区采集。** 首轮 A 正常完成同臂
  34 条输出并落盘四秩各 1 MiB 的完整入口。旧
  读证把其余三秩的 L0 已选行混进整分区入口并
  重复取行，保留其否决和部分原始档案。独立
  修复后，两臂完整 34 条输出各自匹配，四秩
  独立读证通过。位置 33094 上，四秩的原 L0
  FP32 前态、归一化 Q/K/V、g、beta、BF16
  输出和各自实际同一 ACLGraph 分区的三项入口
  均逐位相等。该分区出口的 L1 QKV、B 和 residual
  在四秩均分歧，A 门在 rank 1/2 分歧。下一步
  按原 64 行输入和原 TP 组的真实原生分区做
  隔离重放，先复现该行出口，再拆看内部路径。
  完整真机回执
  `b6b1fc530f3e95962b019b134f0ba431af65b84d94c0bb96dae008fd9b57e921`。

- **同位置逐位相等时仍保留完整批次。** 四秩
  原 64 行中，A/B 的同物理行 core 只 4/64
  相等，Z 和 residual 各 8/64。按 A 偶数行与
  B 紧接奇数行比较，每种输入各 29/32 相等。
  只有 R13 的位置已独立关联。全批输入实际
  不同，后继重放必须沿用每臂原 64 行布局。
  `9b804f1bf63597fe67ee7d2cc1c28f09b3d0cf8d0972edc15ea34f194057efc3`。

- **DeltaLog P5 紧凑双深度判定首轮显存否决。**
  原生 A 实际选中态与 B 实际初值逐位相等。
  32,574,464 B 私有 arena 初次核对的新增占用
  33,554,432 B，在原 37,184,128 B 内。实际
  A 首次交替比较后保守新增量 98,594,816 B，
  旧执行立即停在原门槛，物理 P5 释放。不得
  将尚未拆分的增长视作基线；先证实多余的
  pitched view 复制是否可在同预算下消除。
  `95ed209de21203cb8bc07e7a988f74f21368145d338b18e3d3ac2abc637fdefc`。

- **DeltaLog P5 紧凑双深度判定真机通过。** 修复
  只读摘要时直接回读已有连续 backing，在 CPU
  保持原 pitched 逻辑字节范围，设备不再额外
  物化整份前态。原物理预算 37,184,128 B，
  真机受保护私有峰值 34,041,856 B。真实 A
  的已选末态由原生 P5 当前 B 直接读取。两帧
  各 12,582,912 个 FP32 与 98,304 个 BF16 的
  原判定通过，FP32 次正规值行为、单比特错值、
  重复槽与存储别名负例都通过。每帧只回读
  2,560 B 紧凑判定。8 次交替配对的被测主机
  结束时间中位 A 54.759→1.190 ms，B
  55.102→1.031 ms。设备判定增加约 0.188 ms。
  当前组件直接读取原生双深度状态，尚未证明
  省写入的整模路径可提供等价的当前状态来源。
  原始 HBM 否决保留。真机独立回执
  `16a727ade6c6e1968420049c9b46269ce7e231f75a5e4be6358b798775da0e98`。

- **R13 原生编译分区四卡隔离回放通过。** 原
  PIECEWISE 启动后，用原有驻留权重及四秩
  TP 组执行编译分区，两臂分别重放各自保留的
  完整 64 行。32 个原始出口摘要逐位复现。
  首次启动在 Worker 验证装饰函数源码时误读
  `contextlib.py`，清理原 owner 后修复，保留
  失败日志与四卡释放回执。修复版分别校验
  公开上下文包装器与 vLLM 底层生成器源码，
  调用仍经过原包装。独立回执
  `queue-BOLE-R13-original-native-full64-submod2-replay-context-v2-T4.UxivoXqX/INDEPENDENT.json`
  SHA-256 `066a3112132ad7872727077f46f02465ed8b678547dfc5f38548be2af8c0de3b`。
  本次无生成请求，分区内首个分歧算子待定位。

- **DeltaLog A/D 原写入器 P5 两次否决。** 第一次
  在构造时缺少已有已注册比较算子，摘要前缀
  `0613f4e8`。补齐后，真机 arena 为 32,607,232 B，
  原生 A 参考取得，候选在写入器完成状态处停止。
  归档 A695 是捕获序号，已安装直接写入器接收
  固定的 704 注册令牌。旧串接将两者混用。该
  出错路径真机回执 SHA-256
  `e8ac120c7bd42c87a09c9e7c2152dc063144fedbf7c9c4d9a1c006ae7df12845`。
  固定令牌只可用于独立组件回放，连续接管仍需当前
  调度、槽和真实采样证据。

- **原生热态混合输出原位放置。** 两臂输入分区、
  Packed-Z 和实际五组私有 Triton 热缓存相同。
  候选以两段连续窄写直接落原输出，两臂保留
  409 步几何、四秩状态 ABI 和完整 RAW34。
  吞吐 121.888→124.111 tok/s（+1.824%），
  TTFT 57.743→56.348 s（−2.417%），TPOT
  133.823→132.241 ms（−1.182%），E2E
  126.127→123.923 s（−1.747%）。147 个
  混合迭代耗时 97.777→95.100 s。四卡已释放。
  `queue-native-MTP1-4096-PackedZ-direct-output-pair-C32.JRbRJC45/WARM_DIRECT_OUTPUT_PAIR_INDEPENDENT.json`
  SHA-256 `d20ee986a07d13bb677908791a697bfaa0c6f6d6c022bc3aa31eaa4ab7a63c9b`。
  此为同配置原生增量诊断。后继正式比较两臂共用。

- **DeltaLog A/D 原写入器 P5 独立通过。** 修复
  固定写入器令牌后，当前 A 写入私有选态，D
  刷新原生参考并完成 32 次正典写回。原双深度
  FP32、BF16 门槛、次正规值、负零、单比特错值
  及别名负例均保留。物理新增峰值 34,869,248 B，
  原上限 37,184,128 B。主机完成钟中位 A
  15.785→0.477 ms，D 24.722→0.468 ms。
  真机独立回执
  `7f14f764c86153eb74aaf3aa954a9df147e4b3c27f4cb38ad340b89b63488bd5`。
  此次无模型采样，只覆盖两次独立控制的选态写回。

- **R13 FX 切点读证首次否决。** 同一真机再次
  通过原编译分区 32 个出口。四秩 FX 切点计划
  对比误把 Python 函数的进程内地址当成签名，
  因此在执行 FX 前停止。原始收据和四卡释放
  `7331567c03b2db5d74037d08d85683b03541870e2f42fd07473aa80336172afc`。

- **R13 四秩分歧位于首个 TP 归约。** 目标机实际
  PIECEWISE 原分区和私有 FX 观察运行分别复现
  两臂共 32 个原始出口。两臂保留各自的真实
  64 行输入；R13 当前行在四秩经过 L0 门控归一化
  和输出投影本地 GEMM 均逐位相同，随后首个
  `vllm::all_reduce` 输出在四秩均不同。实测
  结论针对 R13 的最早已观察切点。分开核对
  物理行位置、完整批次和同组归约顺序。
  `queue-BOLE-R13-original-native-FX-stable-semantic-cut-T4.fJllmK5a/INDEPENDENT.json`
  SHA-256 `577aba2d477c3442d52619ff458bd85ce18c0299cbdb04d9a832ce0ded5fa1ba`。

- **M3616 投影分片与确定性 HCCL。** 实际 Worker
  在原 TP 组前后确认 `HCCL_DETERMINISTIC=true`。
  四秩原 BF16 全尺寸换地址或同址重复均逐字
  相同，分片本地 GEMM 与原生也完全相同。
  相同归约前字节在两个片段串行归约后，各秩
  18,513,920 字中 6,603,279 字不同，按原门槛
  停在 BF16。异步重叠和 FP32 对照均未计时。
  本组件针对混合投影形状，R13 的真实纯解码
  归约另行复核。回执
  `ab7d65ea5c82642672c2b61738821a45fb44b01be486a6d84f2ffd67499e126b`。

- **保持自身背景的 R13 归约槽位试验。** 同一原生
  四秩组、完整 M64×5120、同地址同流重复逐位相同。
  将真正 R13 每秩输入同时放在第 26、27 行，两个
  背景均有 1,463/5,120 个归约输出字随物理行改变。
  其余 63 行逐位不变；跨背景同位置均为零差异。
  原 32+32 个模型分区出口通过。原 26 行只有
  3,405/5,120 字等于精确一次 BF16 舍入。
  `54086f27a92ef4b4d3c5e3be73482c7f8c0fdb0a80f2c8cbf2b97856beea1d75`。
  仅由 A 背景确定的每 64 字归约顺序，5,120 组
  全部无需重拟合即可逐位复现 B。真实 M64 的
  32 个奇偶行对有 24 对使用相同逐列顺序；
  8 对跨过顺序切点。受证据限制于该实际通信
  几何，后继需检验写回一个修复行能否保留其余行。
  独立真张量顺序判定
  `04f0cf2e3180736ff4808b40bc34184f31f5f7513fc1fd3a87bb3f6497de0504`。

- **同暖缓存公共路径的严格整模配对。** 两臂采用
  共同 4096 输入分区、Packed-Z 和输出直接写入，
  原数值与 RAW34 通过。原生 124.899→候选
  120.000 tok/s（−3.923%），TTFT +0.613%，
  TPOT +7.010%，E2E +4.093%。单轮诊断
  `9d20806693ccc97ebb4644fce943c516502f9c95107dd0b56fe7574c6b5ac574`。
  D 紧凑设备比较在四秩各覆盖原 32 个写入位置，
  主机中位 0.565 ms，原采样至四秩提交确认
  108.836 ms，独立 D 依据
  `339b2af1a942e50a03d0105a3eaf512bd92199ed5b91c2d6e0a766dd91eb19fb`。
  独立组合读证保留否决
  `0f9bd3fed98ac958deeaec9f31e8d5385ce377f3adfe073f467ef70d6346a871`。
  新计时包装改变调用者的帧身份，十二处均按原
  SHA 回退，设备隐藏修复把计时移回原资格门内。

- **R13 单行归约修正真机组件通过。** 原完整 M64
  归约仍实际执行。同一原生组只额外收集当前目标
  行四秩的 20,480 个 BF16 字，通过原位置的两段
  加法顺序把 B 第 27 行复原为原生 A 第 26 行。
  5,120 个目标字及另外 63 行的 322,560 字均逐位
  通过。设备配对最慢秩增量 0.36157 ms。
  `c9635c7b90ee1bc975a58909093a23be0878890466adc401d1e000203fcc4728`。
  未经模型真实前向，未授权任意形状或动态请求
  进入该修正路径。

- **FULL＋Packed-Z 原生对照恢复及候选容量否决。**
  过期子入口和读证各自按实际 MAIN 当前窗口修复，
  原 VETO 保留。原生 RAW34 独立通过，129.249 tok/s。
  `f8a023625971ab9600e248fde53a3b84ecda64b20f0df8291612add4c70bb852`。
  实际候选同 938 固定块、四档 FULL、四秩热缓存，
  等到测量第 539 步 T3586 的 L41，原生 FLA 实际
  需要 162.00 MiB，TP0 只余 154.56 MiB；完整
  候选性能否决，物理 2–5 已释放。下一对同臂复核
  共同缩小图尺寸时保持原容量、输入、状态和数值门槛。

- **DeltaLog 双深度 UB 比较真机通过。** 单卡原生
  A→B 真状态源及已验证的当前候选 tape，两帧
  各 2×6,291,456 个 FP32 和 98,304 个 BF16
  原判据通过，真实错深度、元数据、别名和次正规
  负例保留。候选设备只回读 2,560 B 状态记录，
  未生成 FP32 全局验证平面。私有峰值
  33,554,432 B，原上限 37,184,128 B。
  私有种子 A/B 主机完成 0.446/0.397 ms，设备
  0.312/0.247 ms，原生视图种子也通过。独立回执
  `queue-DeltaLog-Q2-native-UB-both-depths-only-P5.7HcnC5Ei/INDEPENDENT.json`
  SHA-256 `8a1727dd5c11e442d4ea9adb1c986c4b9cc2460accdcab4b52af428d2bf105f9`。
  保留原 live FP64 及当前原生参考，四卡整模路径
  待当前状态来源和交接验证。

- **原状态读证与双深度 UB 同跑的四卡整模复核。**
  真实 B/C/D 共 12 个秩步，在原 producer 完成
  边界同时保留两个 FP32 深度的旧 64 个逐角色
  SHA、原 BF16 和独立 FP64。真实设备新比较
  12 组全部通过，未生成全局 FP32 验证平面或
  添加设备同步。选态 D 四秩及 B/C/D 合并
  SHA 的 12 项另行通过，整个 34 路逐 token
  一致。实际自由 HBM 最小 686,407,680 B。
  新验证入口至入队中位 0.248 ms；在原 fence
  之后读取 199,168 B 小结果中位 1.384 ms。
  `ba4cbfc8023e0bde028f465776fbae896802c6d3cf25232270ca920d082c2275`。
  同一公共暖栈对照 124.899→122.103 tok/s
  （−2.238%），TTFT +0.221%、TPOT +4.500%、
  E2E +2.549%。双重校验保持运行，数据仅限
  整模诊断用。独立配对
  `1daf31a5ae740be4f25c7ee759f8d8ab70d7190431429d4f103e720bec0084ee`。

- **缩小 FULL 图后同一工作区仍分配失败。** 新两臂
  均采用真实 [32,64] max64。原生 RAW34 通过。
  候选第 539 个原测步 T3586 进入 L40 原生 FLA
  时，162.00 MiB 分配失败，日志报告 174.89 MiB
  空闲。第一个混合步 rank0 原 norm 复制前只余
  449,990,656 B，原门槛未批准该重复计算。
  `queue-native-MTP1-FULL-slim-NZ-PackedZ-warm-pair-C32.Y8RsOHIO`。
  下次同时核分配器可用段和真实申请类型，当前
  不再以相同路由占卡重跑。

- **四卡 UB 替代入口确认回退。** 继保留双重校验的
  实际 12/12 通过后，替代版仍过原 RAW34、原 BF16、
  独立 FP64 和选中状态。入口未收到当前步输入与
  种子凭证，B/C/D 十二处全部回退到原 CPU 校验，
  设备替代入队为零。实测诊断原生 124.899、候选
  120.934 tok/s（−3.174%），TTFT +0.846%、TPOT
  +5.878%、E2E +3.584%。读证
  `f4fd1f430623dde34d8102a97c4463f5a62224cc68fe9b137c3497599827d7`，
  配对 `ae27785e0cb5f152fbc2b448bfd1fe9964b6cbfd38b361cfc6fad416b2536537`。
  只绑定实际 CPU 回退路径；四卡于 03:23:40Z 释放。

- **同实际原生对照的保护区间读证。** 两次旧
  诊断的原生 owner、RAW34 和原 SSE 位置完全相同。
  A 入口至 D 四秩提交为 3.650 s 与 3.859 s，
  后一轮整模吞吐改善与该局部区间缩短无关。
  新设备替代单列验证，保留逐步位置及总墙钟。
  `4f160efe322311ac77fea06ba418cfebf4912d1bce01e03312840d908281675a`。

- **四卡实际替代通过，仍低于原生吞吐。** 将当前
  五个规范化输入的字节和实际种子绑定在设备调用
  的消费点。B/C/D 十二处真实设备逐位通过，沿用
  原 BF16、独立 FP64、选态与 RAW34。首版配对读取
  器误读已经替代的旧逐角色字段。保留真实 VETO，
  在独立目录用签名新回执重开原配对及其组合证据。
  `6f23520f76a6158dfc87a9aebd82abb9985906d44dc1ad01282309102cfa69f3`。
  同一历史实际原生 124.899、候选 123.291 tok/s
  （−1.288%），TTFT +0.230%、TPOT +3.073%、E2E
  +1.776%。诊断配对
  `e29806c309e527dcddf0eadc38cb45da6f690024eebec7751463309885a09092`。
  同原生、同 SSE 位置的 A–D 为 3.544 s，较双重
  校验诊断 3.859 s 少 0.315 s。将整个保护区间
  替换为已观测原生耗时的估算也仅约 +1.105%。
  `5c46a3187cbf9408b1277f88c98916c13c4344fa7c034681e1400c041c3ef689`。

- **FULL＋Packed-Z 原 OOM 在单行修复后未复现。**
  仅在返回张量身份检查后释放观察器的多余引用。
  装机 CPU 试验使延迟 GC 下保留的张量从 40→0，
  原返回 BF16 逐位一致。保持 KV938、[32,64] max64
  及原算子，真实第 539 步通过 L40/L41，原
  RAW34 完整，物理 2–5 于 03:48:41Z 释放。
  同键历史原生 127.500→128.683 tok/s（+0.928%），
  TTFT −0.344%、TPOT −0.958%、E2E −0.675%。
  公共路径单轮诊断
  `57e1a4e66925778a12b1501cd6bf84b614d69e8c93d7a0ecabf0747b5af477ef`。
  rank0 当前原逐位重复见证只余 449,904,640 B，
  未达保留的 539,218,016 B（含工作区），原否决
  `05276b1dbf39f6e27bcc78356d7f946ead56264abd663f41e8c67b44b54efe02`。

- **R22 第 490 token 的原 M32 完整边界双臂。**
  旧原生真实长程完成，四秩在假定 QKV contiguous
  后归档失败。修复承认原子图中的 QKV stride [4096,1]，
  依实际投影装机源码及无重叠的范围验证。新真机
  两臂均闭合、释放物理 2–5，8 份原边界归档覆盖
  原 M32；原生与修复臂各自 34 路同臂逐 token 通过，
  原跨臂 29/34 仍否决。实际逻辑选中行入口的 L0
  递推输出、Z 和残差在四秩都逐位相同，编译子图
  出口残差各差 1,934/5,120，QKV 各差
  1,315/1,284/1,321/1,399 个 BF16 字。原子图内
  算术根因待复核，R13 的归约机制不可直接代入。
  `9ab1a9f6344829254affefb0d8dcf9fa93a4230f901341c9377fe15e9f0b36dd`。

- **R13 单行归约修复已作用于真实模型，原 token
  分歧仍在。** 实际模型四秩在绝对位置 33094
  写回第 27 行瞬时出口，原其余 63 行及 canonical
  状态继续保持。原隐藏态、原始及约束后分数均变化，
  候选完整 34 路输出仍与未修候选逐 token 相同，
  原生对照在零基偏移 327 的首个分歧仍存在。
  候选前两名顺序保持，分差 7.125→8.375，原生
  第一名不同且分差 0.25。四卡于 04:10:47Z 释放。
  `051229d18ab004b3d239f007c6cb5f260d986a696c8d45761719087f876cf5cd`，
  分数读证 `f36b98733d3c406388535f505b748811e2d389410bd3accbb3feb7b53477a89c`。
  保留单归约局部修复通过与原跨臂整模否决。

- **严格四卡预热叠加种子批量读回。** B/C/D 的
  每秩 32 次逐行读回改为 1 次带填充的实际读回，
  原逐行 SHA、双深度设备验证、独立 FP64 和 RAW34
  通过。12 处真实单搬运，纯搬运中位 1.469 ms。
  `ac33089bee13af6b7b4c9d7053574c60761c0f82ea92c760b101923b4c087f76`。
  与上次实际单替代相比，B 1057.26→875.95 ms，
  整个固定 A–D 3.544→3.563 s。历史同原生对照
  124.899→120.883 tok/s（−3.215%），TTFT +1.157%、
  TPOT +5.660%、E2E +3.606%。总墙钟还受到保护
  区外约 2.628 s 变化影响，当前保留诊断范围。
  `b92fb2cdc2397e59debd4ae923491c634a52e2de5f82ba35887ec9540132e7f1`，
  固定位置 `a79ef8c933a79f69efdd47a9ecc7b734f658ba735389daa4a3ee8b196b440cc9`。

- **物理 3 双层已发布有效态真帧回放。** 原 rank0
  L0/L4 真 698→699 逐步通过：原 BF16、两个
  FP32 深度、写后实际读回及每层 6,291,456 个真
  连续 FP32 字。第二步使用首步实际状态。原
  14,630,518,784 B 参考 arena 单列，新增峰值
  6,291,456 B 低于 37,184,128 B 原上限，实测最
  小空闲 16,603,172,864 B，原错层、别名、过期
  代次拒绝和 FP64 依据保留。04:22:30Z 已释放，
  实际模型两层接管与下一次原生读回待验证。
  `816adc798e013142375dcc0972f9afe6c4621d2871e2581dd3c53f485166cd3c`。

- **R22 精确首处分歧定位到 M32 第一次 TP 规约。**
  真实复用预热 Worker，原两臂完整 32 行出口
  在有无观测时均分别与同臂原归档逐位相同。
  门控输入及四秩 L0 投影规约前均为零差，规约
  后各 1,451/5,120 个 BF16 字不同。
  `a7107445fb5de30f449b66aacf4d25d52f03aef395a116e01031c3df3b359d9b`。
  原第 19 行为逐 BF16 舍入的 0+2→+1→+3。
  第 18 行前 3,456 列为 2+3→+0→+1，后续列
  沿用原第 19 行。按该位置顺序独立预测了两臂
  后续 MLP 规约全部 5,120 字，无需重新拟合。
  `f7aa36526dbff2f48a5fd59d5f16aa14ce631dbcebfce4c9d1da0d3ceaea50f2`。
  当前保留触发位置迁移时的原生路径和原 RAW 否决。

- **P3 授权后的真实模型 L0/L4 连续写回通过。**
  真实 698、699 两步的设备写后读回、原逐角色
  校验及随后原生 700/701 都通过，完整 34 路逐
  token 相同，04:42:05Z 物理释放。实际候选避免
  原 384 MiB 选中态参考 H2D，每秩未增加原
  24 MiB 参考缓冲。读证
  `804422d014155bb49256b5b31ff3d13b070fffd19bbe6308e35734fb66a4902c`。
  与旧双层诊断比较 113.911→114.348 tok/s
  （+0.384%），同历史原生 127.732 tok/s 下
  仍 −10.479%。原授权标签 698、699 对应
  API 日志 Iteration(697)、Iteration(698)。
  这两步在同原生对照下是 188.38→14996.14 ms。
  两层设备写回、选态 SHA 和秩间票据约 27–28 ms/步。
  原 7844.20 ms 计入了候选第二步和原生排空第一步。

- **四秩定位缓存区间审计，并实现等价的仿射交集。**
  原 L0 和 L4 交付前各约 1.7 秒，真实 MTP 中
  再次核对两层约 3.39 秒。保留原冲突范围、槽向量、
  否决、格式和所有数值条件。每秩 129 个已签真实
  布局复建后的完整判定逐项一致，CPU 单次
  1006.56–1017.88→9.387–9.623 ms。
  分段读证 f1e161179e61bbcc85ce3155ac5bde9ff86f0ca4a673db22da2d1fa1c92623d8，
  CPU 完整读证 bc657de6bbee3a7b31edbaecf422e5876306e281394b209223d3f96c283be446。
  真机首轮两个活跃步 14996.14→1299.26 ms，
  整模初读 126.454 tok/s，rank1 的原生 700 续步
  在独立读证时发现同步前读取了异步 host 计数。
  保留独立否决
  140abcf3d12804f11f9343cb5d60edad497a694b80a5e1692f83076d0173716a。
  修复按装机原事件先同步后读取相同缓冲，原验收
  条件继续执行。独立复核了第一轮原始 34 路输出及
  两步写回，保留其缺少原生续步证据的否决。
  1a58681f7779409427b7c5a311eab94a85cc71d45131b35d873698f8b81877d4。

- **仿射交集及原生采样事件修复通过四卡复跑。**
  四秩 L0/L4 连续写回、原生 700/701 的实际
  选态及消费、冻结 FP64 和 34 路完整 token 通过。
  两个活跃步 14996.14→1405.81 ms。与旧双层相同
  诊断对照相比，吞吐 114.348→126.285 tok/s
  （+10.439%），TPOT −16.293%，E2E −9.974%。
  同配置历史原生 127.732 tok/s、TTFT 52.551 秒、
  TPOT 132.893 毫秒、E2E 120.459 秒。候选分别为
  126.285 tok/s、52.551 秒、135.870 毫秒和 121.981 秒，
  对应 −1.133%、+0.001%、+2.240%、+1.263%。
  物理 2–5 卡于 05:24:33Z 释放。
  真实独立门槛 62f360628440f43559c74bbeaf7b0bcf9531ac3970074e154ce33c29caea2b15，
  同输入、同容量诊断 3c646e455442f65ede3e28a1671a7b9b40ca0ca6afbb9c4eede926f0709bfa90。

- **694 真机只读加原连续九步通过。**
  首次新目录保留了原独立判定器的旧绝对地址，
  在模型启动前退出。用原绑定入口重建本地判定
  回执，并在 CPU 重放真实参数的候选分支。
  首次否决 60f04c54cfbc7c7bf457a170860f7b54a8db6cdf80b1f9fa31168153474c59a5，
  无设备重放 554c92e55b5904838d71a27eec5a07ff77a50434e87773f816ba4e4cc1f3025e。
  四秩 694 候选 BF16 及每秩 12,582,912 个
  两深度 FP32 字与原同源状态一致。694 原生
  采样和提交后，695 每秩读回 6,291,456 个真
  FP32 字通过。原九步和 RAW34 通过，05:41:55Z
  物理释放，保留 694 无候选写回的现场证据
  beccaa1b1244c40ed840972c36a290c4701ac7f44eaf2dc802e79830a35ba4b0。

- **物理 3 单层保护字节校验的容量和正负例。**
  全 32 MiB 镜像触发原峰值守卫，否决留存
  9491667feeca830a40d3f0c0b6fdad4e19e2f43274a3e6362461d23b4c2d1e36。
  24 MiB 镜像逐位比对未选中 FP32，原 8 MiB
  余区继续核 SHA。真实 698、699 两步全域与原
  保护检查一致，覆盖被修改的未选中态、Conv、
  padding 和错误别名。A 的实际写入字供 B 直接
  消费，29,360,128 B 新峰值低于 37,184,128 B
  原限制。两步的组件合计分别 56.347→34.405 ms
  和 57.905→34.376 ms，待整模验证。05:46:10Z
  释放。读证 5fbd07858c6a4f02ac1eb66dc574a849d7f80004b75758f406f35fa6e4dbc8fd。

- **694 真机接管并接续原九步通过。**
  原同比候选在 694 只发布当前真实采样选择的 FP32
  状态，另两深度计算及四秩读回满足冻结门槛。
  695 读取逐位一致的实际前一步种子。一个真实
  owner 运行连续 694–700 和 702–704，原生
  701、705、34 路逐 token 和所有秩均通过。
  05:55:20Z 物理 2–5 卡释放。独立回执
  aa3f4c6e2b1621429f8454d9f778c7567ddb0d987d2db9e26c03222baf476a8a。
  同输入不同 owner 的诊断吞吐 117.742 tok/s，
  历史原生 127.732 tok/s，变化 −7.821%。
  TTFT、TPOT、E2E 分别 +0.510%、+14.977%、
  +8.666%。相对只读 694 加原九步 −2.035%。
  读证 1d01fdb4c1cb0b91cab3cf88805ac81ea92a2683add881f424f5fc86b3689d68。
  先缩短每步严格校验，再增加连续接管范围。

- **24 MiB 镜像的四卡整模复核触发原峰值守卫。**
  物理组件的正例和组件时间继续保留。真实 698
  在任一候选 canonical 写回之前由全四秩发出
  VETO。四份相同精确否决
  423e29516644a1484deb4f7e4491e31b368dd0b0fe51a83156b8db4062a8b524。
  06:02:07Z 四卡释放。对同一原保护域继续验证
  一次 FIFO 提交的原地址序完整 host 拷贝，避免
  为此增加设备镜像分配。

- **696–698 三步的设备双深度校验成功替代原 CPU 重读。**
  原严格九步的现场四秩有 12/12 处真实 NPU
  双深度校验，各深度为 6,291,456 个 FP32 字，
  原数值和 34 路逐 token 全通过。06:51:29Z
  物理 2–5 卡释放。独立回执
  e114082e1676d60075a0811da59be9155d66c1e107fdf5c406c44803b97aaefa。
  三处 API 对应活跃步合计 2773.06→2494.18 ms，
  原生相同三个日志步 282.72 ms。整模由旧九步
  120.385→120.270 tok/s（−0.095%），相对
  127.732 tok/s 历史原生 −5.842%。同工作负载
  诊断读证 a67d0562c2d4d335953db5abf974695d7ac34477bdcaed3ad605de3be209bd7f。

- **物理 3 的纯 host FIFO 完整保护 SHA 验证。**
  独立检查真实 698、699 的原始完整字节域、原
  A→B 种子和保护域正负例。每步 32 MiB 原 SHA
  的前后耗时分别 54.085→47.110 ms 和
  54.053→43.708 ms。完整拷贝通过同一原 FIFO，
  使用 pinned host 缓冲，当前组件独立回执
  ec5940a06ef8a46ff04592c06ce510085a83316c29404bb2c2a82310c0e62764。

- **完整 host FIFO 四卡接入通过，整模吞吐仍低。**
  原 L0 保护域维持完整 32 MiB 原 SHA，使用真原
  FIFO 和独立 pinned host 缓冲，避免新增 HBM
  镜像。四秩在两步复测同一写前后 SHA、真实
  L0/L4 写回、原生排空和 34 路原始输出通过。
  两个活跃步 1,405.81→1,313.83 ms，整模
  126.285→125.570 tok/s（−0.566%），同历史
  原生 127.732 tok/s 下 −1.693%。07:00:56Z
  物理 2–5 卡释放。独立
  13998ed093024501cbba16d15c6098001877f3f19d8a93c2ab3d0234fdd4d253，
  匹配诊断 7733140b7dce1dff76eb8c1598ed9463b9986832e052593fc2634aa634c9175d。
  继续验证九步重复保护证据的等价合并。

- **同工作负载新原生和九步单次全域 PREPARE。**
  yyp 物理 2–5 的 Qwen3.8-27B rev 6e218df9、
  vLLM/vLLM-Ascend 0.30.0、32K/512/BS32/TP4，
  关闭 profiling。新原生 MTP1 为 126.99364 tok/s、
  TTFT 52.58652 s、TPOT 133.88301 ms、E2E 121.00092 s。
  九步候选 120.27546 tok/s（−5.290%），三项
  52.54596 s（−0.077%）、148.35310 ms（+10.808%）、
  128.35458 s（+6.077%）。保留原 FP64/BF16/FP32、
  12/12 双深度设备校验、34 路逐 token 和所有秩终态。
  696–699 的 16 份现场回执证明每处保留原完整新鲜
  SHA 和选中态核验，消除同一原地址/原租约内 32 次
  重复读回。四个活跃步 3,393.68→3,097.99 ms，
  新原生对应 390.16 ms。相对上一九步 +0.0042%，
  整模诊断仍低于新原生。原判定入口读错已签结构的
  `outer` 字段；纠正独立读取链后，同一次实际作业
  完整验收，历史原始错误与两层前序读证均保留。
  07:17:59Z 物理 2–5 卡释放。独立通过
  9203e1f81da97ee8209e2ada3d60381d01ec9d91c76f7b704cb923fff9b50f22，
  匹配诊断 b34aa73872017a5d5b0f27ab065709e7395be04b827670c3f6831509b564032d。
  新原生数值读证 bc54a6ae98e29700cbab6d11329154e7ed27903079331a2edb504559f2ee7023。

- **单设备速度与尾段物理行收益边界。**
  同物理 5、相同 L0 真实 702–704 输入和原接受顺序，
  六轮交错 NPU 事件三步中位数为原生 0.55203 ms、
  当前 dense 私有状态 0.81573 ms、compact 1.27031 ms。
  独立读证在设备事件外，第 705 原种子及冻结门槛保留。
  读证 6a2b0ac9e3deb1f13fe7a3a41c23607b67b036932abd2cc3c530dd5b9b76aeb7。
  只扩最后真请求时，若原生两帧均 Q2，新增首行
  要和下一原生 target 位置一致，必须满足 T_B=T_A+2，
  同时原 M 和 TP 路径一致。现有 892–939 的 47 对
  紧邻纯解码帧无一满足，稳定 B11/T22 本身
  不能给这一拓宽授权。下一次已有用原生 owner 先
  在实际 runner 观察四秩帧元数据，筛到同位再截
  两帧 BF16/FP32/FP64 和真实 TP、采样及 RAW34。
  数值和性能须以真机为准。主机独立离线读证保持
  原判据，并排除在设备算子和 HTTP 实验计时窗口外。

- **更快的 DeltaLog 单卡版本及真实对照。**
  原三臂慢路径在首帧作整域 guard 和 24 MiB seed
  搬运，原 C 入口经两处流同步，搬运路径实测
  0.250 ms。已留存的真实物理 5 的 direct-first
  + V64 fused guard 版本去掉该搬运，合并前置
  guard，三步中位数为候选 0.583 ms、同场原生
  0.577 ms，配对仍慢约 1.53%。三帧原 BF16
  和 FP32 双深度通过两套 FP64 判据，原生 705
  消费的 704 状态逐位一致。原生端点 701/705
  的冻结 BF16 门槛各有 1/2 个值越界，原生标签
  和两套判据保留。真机独立读证
  3c91d665387266cf3fe45084df772caf8b603450e5b1a680c21cbb0144fe6e33。
  现成变体已测过。下一项可单独验证 702 已采样
  tape 加入 703 前向的单跳 UB 融合，需新 ABI，
  每跳可移除约 0.06 ms 独立回放发布及一次
  24 MiB 重读。原全帧保护、原 FP64 两套判据、
  原采样依赖和 704 canonical / 705 原生保持。

- **四卡 BF16 混合投影分片的确定性与最终组件 VETO。**
  M3616/K4352/N5120，1792+1824 行，实际四张
  910B4，L20 原 checkpoint 权重和生成的激活。
  默认规约控制本身不能逐位复现，整块重复每秩
  差 3,878,534/18,513,920 字，局部线性无字差。
  结果 add384b55d8c9b08a81afdcf6a3cbed615809bb274b2202254d8d42f225da267。
  仅变更 HCCL_DETERMINISTIC=strict 的通用四卡
  TP 入口异步分片全部位一致，六轮配对节省
  0.296 ms，结果 45d3c51762f247206865fe8baf4e04945db9037ab2b0c89ac06375ee84006266。
  再用实际 Worker 的 GroupCoordinatorPatch、
  通信组参数和真实库，原线性、串行规约和异步
  规约以及随机型、抵消型两套均逐位一致，12 轮
  仅节省 0.18489 ms，低于组件的 0.20 ms 门槛，
  停止整模提升申报。07:33:45Z 四卡释放，独立
  eb308f666b1ee97fdbd35ccdd202780eedfa958464f87426c7d21fdfc9c21f05。
  此处严格规约与冻结整模选项 true 是两套诊断
  设置，保留各自数值及证据。可单独用真实 R22
  M32 四秩张量检查严格规约能否同时重现旧原生
  行 19、消除行 18/19 差异，再决定 Q3 路径。

- **R22 token 490 原位不满足严格规约取代条件。**
  从真实 M32 各秩原生 row19 留存的 5,120 个 BF16
  输入词，在同原 Worker 和 tp:0 上于物理 2–5
  使用 HCCL_DETERMINISTIC=strict 重放三轮。四秩
  均显示所有放置行与 strict row19 完全一致，
  但每秩原位 row19 对已归档的原生 row19 均差
  1,505/5,120 词。当前冻结输出下否决直接更换
  全局规约模式来扩大 BOLE 接管。此组件其余行用
  预先规定的 BF16 处理，验证域为真实目标行的
  TP 规约。07:45Z 现场四卡已释放。独立回执
  aec21b65211550ec97b4e49431b328582b723ffdc74b343d1a05b3888b03543d。

- **持续目标首轮，原规约顺序修复 R22 的两个真机切面。**
  保留正式原生 HCCL_DETERMINISTIC=true。读取
  同一真实模型的四秩 L0 attention output 和
  MLP down 投影 BF16 行，用原 Worker 的 TP
  组收集目标行，按归档规约顺序逐次 BF16 相加。
  在物理行 18 和 19 均恢复原行 19，四秩各两处
  5,120 词逐位一致，覆盖写对其余行无影响。
  原生规约移到行 18 复现差 1,451/1,260 词。
  12 轮平衡设备配对中，包含原全量规约的覆盖
  写分别额外耗时 0.346/0.179 ms。目标行是真
  输入，其余行合成。该结果是组件复核，后继
  需要同原模型完整 M32 ingress、原图和四秩
  egress 观测。09:02:58Z 物理 2–5 已释放。
  独立读证 dedfbc564bded0ecb8590a14f7e06218172d57eba0a2b1630c71c9a0510d444e。

- **持续目标第 2 轮，真实 M32 原模型子图恢复。**
  yyp 物理 2–5，原 0.30.0 Worker 加载正式模型
  和 PIECEWISE compiled 子图。保持原生 HCCL
  true、两次原全量规约及其它 31 行，只覆盖
  修复臂移位后逻辑 token 的物理 row18。原两臂
  的 untapped/观测版全 M32 egress 各自复现。
  修复臂六处真实切面及 qkv/a/b/residual 四种
  egress 的目标行全部逐位等于原生 row19，
  四秩各保留其余 31 行逐位一致。没有实际 HTTP
  请求或采样续接，禁止将此结果归为长程/性能
  通过。09:10:23Z 物理 2–5 释放。队列
  queue-native-R22-real-M32-original-order-repair-TP4.Z3e7pEzN，
  独立读证 b0a01e9100402e448a3ce288b6c625ab2764f86f82ef196576744799c59fda04。
  后续用真实请求检查第 490 token 和首个后继
  分歧，确保钩子严格限于已证明的实际行、分支、
  形状和集体规约序号。保持原冻结 RAW34、原
  采样和状态闸门。从实际后续首次分歧决定范围，
  避免把每层额外通信扩成常驻开销。

- **真实 R22 请求发布了 L0 修复，首个后继差异位于 L1 递推。**
  保留同一 released sampler、原 Q3 缩窄及 TP4
  HCCL true。一次真实 M32 帧中原图执行后，
  两次规约修复更新 row18 的原图持有输出，四秩
  保持其它行和原地址。L0 入态 FP32、算子输入
  和 BF16 输出与原生一致。L1 QKV/B/A 从原
  不一致变为逐位一致，L1_out 已再次不同，之后
  L3 和 LM head 也不同。全部 34 路 HTTP 各 512
  输出，原生同流仍 29/34。R22 首差仍是第 490，
  修复前后 R22 的全部 token 相同。09:26:12Z
  实际 2–5 释放，独立 VETO
  5b88e4291905c211733ad62953689fff94cb6ae446463837d66f1b0f39a4cbd3。
  下一步在真原生/修复的同一 R22 源请求捕获 L1
  卷积输入、实际延续槽、l2norm 后 Q/K、V/g/beta、
  FP32 入态、末态和 BF16 输出，按原发布时序定位。

- **M32 原规约的空白行搬移在两处真输入上否决。**
  相同真实 R22 四秩输入，实际 HCCL true 对 32
  个位置复测三轮。两处 row19 原位精确、row18
  重现 1,451/1,260 词差异。只有行 19 与 20
  在两条真输入上同时等价，这两个位置当前活跃。
  空行 22–31 无一可借。09:26:50Z 四卡释放。
  真机结果 c87a34ec6a41bc3d76830b22f7d006619ceb5f2f955fb2b0a1e33a278cce3548。
  保留跨时刻原生位置的配对验证机会，当前如
  两个活跃行都要交换仍须核对各自逻辑原生参照。

- **真机 L1 首差定位在已有的 FP32 入态。**
  原生、L0 修复臂均按完整原负载先后在物理
  2–5 运行，原生同冻结基线 34/34，修复臂仍
  29/34 路逐 token 对齐，R22 首差第 490。
  四秩实际 L1 Conv 输入、输出，以及已进入
  原 FLA 的 q/k/v/g/beta 全逐位一致。首个
  剩余差异在真实读入的 L1 FP32 状态，导致
  该步 BF16 和 FP32 写回均不同。原生 R22
  在 M32 的 B11 全 Q2 内首次推进接受深度 2。
  修复臂在 B12 的 23 输入、11 Q2+1 Q1
  拥有真实已接受 1 token 的前置帧。下一步
  用实际批内行与 spec 子集槽匹配那个写入，
  采集 native 同逻辑前一 token 的 L0/L1
  原输入、当时的 FP32 seed 和首深写回。
  当前没有整模正确性或收益晋级。两臂物理
  释放 09:38:16Z / 09:44:59Z。独立回执
  1bd261ab7d05db7914d48d4a0475269fc33b56dcd3a7608db67184e0538344fc。

- **DeltaLog 单跳融合达到设备端组件速度正收益。**
  原物理 5、已签 702–704 L0 真实输入和逐请求
  接受深度。703 V64 从原 701 canonical 读取种子，
  在 UB 还原已经由原采样器选定的 702 状态，
  写入既有私有 holder 同时直接执行 703。
  703 原选择写回、704 唯一 canonical 写回、
  705 原生前向保持。六轮 702–704 同源 NPU
  事件中位数为新 0.56404 ms、原生 0.57621 ms、
  旧融合 guard 0.59485 ms，配对时长分别
  −2.938% 和 −5.919%。六轮新臂均快于原生。
  包含主机等待的组件中位数为 3.67964/4.28158/
  1.08386 ms，配对新臂对旧融合 guard +78.060%，
  需用实际服务路径确认主机端开销及归因。
  原 BF16、原 FP64 判据、双深度 FP32、完整
  保护和 705 原生端点通过，新增全帧错槽与
  错已选择深度均保持哨兵不变。观察峰值
  33,554,432 B，原上限 37,184,128 B。
  首次独立试验在错误用例初始化前漏设 actor
  角色，修复测试入口后复用同一已构建 DSO。
  09:48:05Z 物理 5 已释放。独立读证
  26e1ec87a62ce79a9e4278de801ff6a302d5239241d49c980be3b2fcb4fefaa6。
  此为单卡组件，进入真实跨步服务替换前核对
  702 选定后的私有 holder 是否在 703 前有必须的
  读者，不能以稍后写回跳过任何真实接管依赖。

- **DeltaLog 连续双跳已有六轮真机净设备收益。**
  原物理 5、同一真实 L0 702–704 输入和实际
  采样深度，对照原生、单跳和双跳。704 直接
  从原有私有 holder 读正确的选中状态，在 UB
  还原 703 的已接受更新，并就地放回同形状、
  同槽位的私有 holder。702/703 无独立选中
  状态写回算子，704 仍只有一次原 canonical
  发布，原 705 续接及 BF16/FP32/FP64 全过。
  被篡改的上一跳票据在设备上保留输出、tape、
  原 holder 与 canonical 完全不动。设备事件
  中位数双跳 0.50773 ms、单跳 0.54547 ms、
  原生 0.58101 ms，六轮配对双跳均快于两臂；
  配对时长分别 −7.354%、−12.638%。主机完成
  秒表中位数分别 0.62305/0.67261/2.30077 ms，
  跨轮主机波动仍要在真实服务端同条件评估。
  峰值 33,554,432 B，低于原 37,184,128 B。
  10:04:36Z 物理 5 释放，独立
  ad81ee4b88f552171e55397b76a06fa77314d731252ab49f6557234f0954d88b。
  两次延迟写回须在上线前处理现有 PREPARE
  对前一当前 private holder 的全材料状态依赖。

- **BOLE 取证的混合前置调度假设已纠正。**
  同轮 488 原生四秩 L0/L1 首个写回实证完整。
  修复臂 488 的 11 个 Q2 加 1 个 Q1 在已安装
  Ascend GDN builder 中把 Q1 归入 prefill
  元数据，仍按实际 token 走原调度策略。初次
  观察器按纯解码字段筛选，保留其缺件回执和
  同轮 489 真读入。已基于原 builder 取真实
  spec_token_indx，按同许可重新运行修复臂，
  沿用已完整的实际原生前置证据。

- **BOLE 四秩真实选中前驱独立读证通过。**
  实际 488 的 L0 入态、Q/K/V/g/beta、写回和
  BF16 两臂始终逐位相同。L1 五个原生操作数
  相同，FP32 入态、写回和 BF16 已经不同。
  修复臂四秩在 489 逐位读取 488 的实际选中
  写入且槽位匹配。完整 34/34 请求各 512，
  29/34 路逐 token 对齐，R22 首差第 490。
  原读证缺 freeze_expected import，固定原版
  已签读证后只重新读取原机回执，无需重跑模型。
  新独立读证 dd267130e5612f1f3821fe7d1543b1e60079e47e320f65d6d2a8c4c83e814db4。
  现已用 MAIN 先后采集两臂 R22 全解码前缀的
  L1 真实选中状态，按输入位置和真实长程 HTTP
  逐帧对齐，追溯首个写偏。执行句柄
  queue-R22-L1-real-selected-chain-TP4.SbSZ7jpl
  和 read-R22-real-L1-selected-chain.aKf2RW3x。
  原生臂成功退出并在 10:23:50Z 释放，rank0
  实测 254 帧均通过捕获，修复臂正在执行。

- **DeltaLog 已构建支持真实设备完成票据的接入算子。**
  目标 Worker 可保留现有 702 私有完整状态，
  703 以相同 V64 内核算 BF16 和 tape，输出实际
  逐 row/head 设备完成票据，把接受状态的写回
  合并到 704 原始输入前向。704 仍沿用唯一原
  canonical writer。CANN 9.2.1 无设备构建成功，
  新 DSO 945a4f98c6a5be34725e3c379e8987c289a3b6633b3afb2f7e50c202b500bd13。
  压实先用同源已签 702–705 进行单卡对照，需
  独立通过 BF16/FP32/FP64、物理保护和 NPU
  计时。MAIN 将在本次 BOLE 的 TP4 实际退出后
  立即执行，队列
  queue-DeltaLog-Q2-real-703-device-ticket-to-fused-704-P5.12oyV1PB。
  算子构建和排队均不表示已通过真实服务接入。

- **BOLE 真正首个 L1 选中数值差异在 33204。**
  原生与候选四秩每秩共有 489 个逻辑输入位置，
  首差之前无覆盖缺口。到 33203 选中状态逐位
  相同，33204 的输入 token 和实际递推种子仍
  相同，但归一化 Q/K/V 及 g 已在四秩变化，
  rank2 的 beta 也变了。原生 B16 M32 在
  depth1 row18 执行；候选 B17 M64 在另一个
  前向的 depth2 row19 执行。自然选中写入
  到下帧读取的连接分别为每秩 253/253 和
  270/270，34 路完整，首个 R22 token 分歧
  仍是 490。独立读证
  806acfcdefdf615ed8e9a1ea62d2f07654b5f629320f2f784cddeae9161b1b5f。
  当前已有按这个真实逻辑输入的两臂 L0/L1
  投影、卷积、递推和原编译 stitch 被动探针。
  执行句柄 queue-R22-33204-native-M32-repaired-M64-layer-boundaries-TP4.dunWTmB4，
  共享 MAIN 在 DeltaLog 四卡实际释放后启动。

- **DeltaLog 保留实际 702 完整接受边界后仍有设备收益。**
  相同 702–705 四帧的物理 5，703 V64 按实际
  完成逐 row/head 状态，704 在原同一 holder
  重建真已选择深度，融合后单独 703 写回次数
  为零，704 sole canonical writer 和 705
  原生均保持。六轮设备中位数新/原生/单独写回
  为 0.55110/0.58191/0.59841 ms，配对
  相对分别 −5.271% 和 −8.743%，新臂六轮
  均快于两臂。BF16、FP32 两深度、原 FP64、
  705、保护边界全通过，峰值 33,554,432 B。
  独立 2e8181b3e2df1c41ca044456376970e99f375e5b49ca84dd75ccc3f94c84f2f8。
  实际 Worker 已安装真正的原 703 采样和
  PREPARE 票据绑定，并在 704 对物理重建
  结果复核。首个试验在实际起模前发现旧
  只读独立判定器目录绑定，保留其失败证据，
  使用原判定器的精确原路径和散列重新绑定，
  已通过读回预检。真机运行句柄
  queue-BOLE-DeltaLog-live-worker-703-704-immutable-reader-rebound-TP4.bJitIG9m。
  新路径仍具备现有原数值、原 RAW34 和
  701/705 原生否决锚；本单卡成绩不计整模。

- **真实 TP4 Worker 跨 703/704 的选中 tape 融合闭合。**
  主接入 stage 通过 yyp 物理 2–5 的正式同栈模型
  请求，完整 RAW34 每路 512 token 与原生逐位
  一致。四秩在 703 各 384 个 row/head 完成，
  真原生 sampler 和 PREPARE 绑定新票据，单独
  private writer 调用为 0。704 真 NPU 在同
  holder 重建 32 行，逐字通过原 BF16 和两个
  FP32 深度，原 FP64 及 701/705 原生否决锚
  保持。只有 704 对 canonical 写回四秩 128 行，
  705 原生实际读取已提交状态。独立
  5ebe6b38a324ed05b0910731b82ba6f70c83cb1c53466adb1c3ef035ddd885eb。
  现有诊断吞吐 124.68970 tok/s、TTFT
  52.54526 s、TPOT 139.05489 ms、E2E
  123.60249 s，早先实机对应诊断 124.58776
  tok/s。两次未按正式配对执行，不把差值计为
  新收益。当前范围仅 L0 的 702–704，不把
  RAW34 通过解释成接管覆盖全天或吞吐达标。
  703 仍有审计开销，原 703 的同一 64 页
  after-align 和 worker-return 双读合并到
  实际 PREPARE 的一次原 SHA，保留原有地址、
  事件、生命周期和选中状态判据。使用已验证
  的相同 guard，并排到当前 BOLE 双臂之后。
  执行句柄 queue-DeltaLog-live-703-704-single-preabort-scan-TP4.lvPvOKkZ。

- **合并重复 canonical 扫描的实际 TP4 复核。**
  四秩真实 703 PREPARE 各重新为完整原域计算
  同一 SHA，前两次相同读合并，原 BF16、两深度
  FP32、FP64、物理页、705 以及原生完整 RAW34
  均通过。第一次读证把实际字段
  actual_full_canonical_SHA 当作 original_full_canonical_SHA，
  在原机用实际字段重读同一封存数据。两次回执
  均保留，成功复核
  da064f7bfa477a5436faa8cf25682325c4849e54aa5106c67693e6c2c196fcca。
  本轮 124.34324 tok/s，TTFT 52.64527 s，
  TPOT 139.47189 ms，E2E 123.91560 s。
  上版 124.68970 tok/s。服务日志 703
  910.98→920.86 ms，702–704 合计
  2045.76→1978.34 ms。这两次各是一轮带
  取证诊断，整轮加速未经配对证明。

- **DeltaLog 继续验证减少真实 HBM 写入。**
  已构建两个按原顺序的 tape 直接终态写回。
  703 保持设备完成信号，704 在 UB 重建较早
  的接受状态，全程保留 702 holder，704 原
  采样后仅将实际选中行写回原 canonical。
  同进程对照使用不同 CCE 符号。独立新 DSO
  f64fbd11251d556399f1c5b69d261128ee7c665ad9f4adef566966fc157cf5ee
  已通过真实镜像的 PrivateUse1 注册。单卡
  队列 queue-DeltaLog-Q2-retain-tape-direct-final-C32-P5.SbU7dJfS
  将按同源原生和已通过的融合版做六组配对。
  保留错误末行接受深度和错误设备票据用例，
  必须证明拒绝时两个状态域的字节保持原样。

- **R22 两层被动诊断修复原核心调用接口。**
  初次只绑定四个位置参数，但已发布的
  Ascend _forward_core 通过 mixed_qkv 等
  关键字调用，保留 native exit 3 和真实四卡
  释放。新探针绑定实际源码签名并原样转发
  参数，前置语法和两个形态绑定均已通过。
  真机执行句柄
  queue-R22-33204-actual-two-layer-native-core-ABI-TP4.g8NLti04。

- **BOLE 33204 的第一次已观察差异在真实 submod2 出口。**
  原生与候选四秩、同一逻辑输入的 L0 卷积
  输入/输出、递推输入/种子/输出和选中状态
  均逐位相同。原编译子图 2 的 core/Z/residual
  三个进入值逐位相同，退出的 QKV/a/residual
  均分歧。L1 原卷积确实消费该 QKV，原递推
  状态种子相同但操作数和终态已有差。原候选
  wrapper 的直接入口/出口观测因关键字适配
  缺失，保留其否决。用同一实际作业的已记录
  卷积、递推、编译子图进入/退出和原 RAW34
  独立核对四秩链路。成功定位读证
  a1bd57239f0c2fd45ddb24947d61aa438979257dbe1e4a458f8b7d5f9a294dde，
  原完整探针否决 ff6887ef37448a27182662db336307d9d16584c5b600836b15adcc673566beb3。
  原生 M32 row18，候选 M64 row19。后续区分
  两次集体规约及其它子图内算子顺序，避免把
  L1 递推当成首个分歧来源。

- **DeltaLog 只写最终状态的真机数字精确，收益低于现版。**
  物理 5 的三帧同源六组配对，所有 BF16/FP32
  两深度、原 FP64 及 705 原生端通过。仅在
  704 采样后回写选中行，保留的 702 holder
  没有中间写回。错误末行接受深度和设备完成
  票据均阻止写入，原状态位保持。新/已有融合/
  原生设备中位 0.56139/0.55520/0.57110 ms；
  新臂对已有融合配对 +0.523%，对原生 −1.703%，
  六轮只有两轮快于已有融合，保留当前较快
  的融合路径。独立
  e057cc0470adfd47375daeea0b2a6399b47778f9bd1b421e878925e2ba6fd9c0。
  为确定更大可替换份额，原生全四卡诊断
  queue-native-pure-B32-Q2-kernel-attribution-TP4.isxdaSVg
  只在 5 个预热后的真实纯解码 B32Q2 步
  采集 CANN 设备时间线。正式吞吐比较继续
  全程 profiling 关闭。两类结果各自保留。

- **2026-12-07 原生 B32/Q2 的真实设备瓶颈。**
  yyp 物理 2–5 的四个 rank 各记录原调度的第 692–696
  步，真实输出 64/64/63/63/64 个 token。
  以原始 NPU trace 和实际镜像的 CANN 9.2.1 驱动解码。
  五步每 rank 的时间线跨度 595.55–597.05 ms，
  GDN 递推与卷积专属区间 32.681–33.659 ms，
  矩阵乘 147.567–147.884 ms，全注意力
  115.013–115.950 ms。通信时间因 rank 而异。
  设备区间包含并发，不能将剩余跨度解释成空转。
  独立分组回执 `read-native-B32-real-five-frame-operator-partition.hqbqOFV7/INDEPENDENT.json`
  SHA-256 `718725235de26220cc16935ccf3ac9a903d40a086237bb302dee250a925aa712`。
  GDN 优化的范围只有整条设备时间线约 5.5%。
  原生相同输入诊断 129.016 s 中上下文或混合阶段
  98.137 s。若其余阶段耗时固定，整模吞吐增加 15%
  需要纯解码至少加速约 2.54 倍。该估计仅用于选择
  方案，继续保留正式三轮的关闭 profiling 约束。
  优先按每个实际接受 token 评估主要矩阵乘和全注意力，
  并计入相同批次中的宽度、接受率和设备耗时。

- **BOLE R22 整段移行否决。** 在逻辑位置 33204
  运行真实 captured submod2，四 rank 的 M64 活跃
  row19 与空闲 row39 交换再复位。四 rank 实际完成，
  地址校验和发布成功，原 QKV/B/A/residual 及 L1
  的 FP32 仍有差，34 路完成但只通过 29 路逐位比较。
  R22 第一次分歧从 490 提前到 438，淘汰该改动。
  真机独立否决 SHA-256
  `b2f0b544af8ff81770a5b863997da88ad51d91d4f20bfed98bf5bcbef8ca2f10`。
  另一个实际四卡组件证据
  `8e4c81898c0606c738cf49091d78074880f6e1f087d3498707259707309014fb`
  表明，两个真实 archived 输入在选定 M32 和 M64
  行的孤立 HCCL 规约逐位一致。
  新队列 `queue-BOLE-R22-submod2-causal-two-original-collective-shapes-TP4.r02HKQ3U`
  改为在活模型的同一步直接核对两次原规约的输入和输出。
  同时保留两个实际图形态的原生出口和其他活跃行。
  仅在两处及其下游四 rank 均逐位通过时允许发布。

- **BOLE 四秩真实规约的首个可定位差异。**
  原生 M32 的同一步私有回放逐位复现原模型存档。
  M64 的逐规约放置试验在两形态第一处规约之前
  四秩逐位相同，之后四秩均不同，第二次规约入口
  已不同。QKV/B/A/residual 下游仍有差，四秩
  均拒绝发布。原始三方门槛保持，真实物理卡释放。
  独立回执
  `aefd3c26ecc5b3542faa9717049b70fc1aeb17cfdc71fe2c7ee77ea059dcff68`。
  实际安装版从 `vllm.all_reduce` 下发到 TP 设备组，
  通过原生 `torch.distributed.all_reduce`；组件的
  相同行结果无法代替真实活模型的规约顺序与形状。
  已启动队列
  `queue-BOLE-R22-submod2-first-collective-fresh-M32-TP4.6jKqDS1v`。
  只替换 M64 第一处规约返回的选中行，使用当前帧
  刚产生且与真实原生存档逐位相同的 M32 设备结果。
  第二次规约保持原调用。发布仍要求其它活跃行、
  原图地址和内存门槛保持，且目标下游四秩逐位相同。
  该定位手段额外运行一次私有控制，不计入吞吐。

- **第一次规约干预确认第二次规约也需修复。**
  yyp 物理 2–5 的四个 rank 均复现第一处原 M64
  规约出口的逐位差异。用同一步真实 M32 规约的
  选中行校正后，第二处规约入口四秩逐位相同，
  原 M64 规约出口重新出现差异，发布否决。
  QKV/B/A/residual 未全通过，保持原模型图输出、
  原 RAW34 和物理卡释放证据。真机回执 SHA-256
  `cc8eac3cb2aff0fe19905020522394c2bf96ef5d45b8443003af5649845146eb`。
  下一队列
  `queue-BOLE-R22-submod2-native-size-current-slices-TP4.ahYCE9ZW`
  已进入 MAIN。两处分别从当前候选张量构造原生
  M32 尺寸，在同 TP 组用原实际算子规约，仍保留
  无关活跃行与图输出地址。真实 M32 整段只作为
  独立的本步控制，不提供候选写回值。若通过，才
  具备移除整个 M32 参考子图的局部证据。该范围
  仍需扩展到长程及全模型。

- **同一当前帧的两处规约恢复，仍有后继差异。**
  yyp 物理 2–5 的四个 rank 各以真实候选操作数
  分别构造 M32 通信切片，取得两处规约的逐位
  原生输出。QKV/B/A/residual 和 L1 入态至写回
  的独立判定通过，其余活跃行与图持有地址保持。
  M32 整段参考仅用于本步独立核对。实际 34 路
  各完整输出 512，29 路逐位相同，R22 首差仍
  在第 490 token。单帧数值恢复不作为整模正确性
  或性能晋级。封存回执
  `da4e2d189761cb43a49760776426341fb7e7b3c78677279763be0f6e719136dd`。
  后续扩大需跨当前写回和原生读回检查连续状态，
  并避免在全模型常驻多次额外全量规约。
  原生 Q2 已取证，下一实际 Q4 设备计时使用完整原
  warm 链和当前 lease。原 Q4 子入口仍读历史窗口，
  该次拒绝在模型启动前，保留原物理释放和终态。
  当前队列
  `queue-Q4-pure-B32-device-phase-current-authority-TP4.hpSFaPeQ`
  已通过实际 MAIN 和 guest 窗口绑定。
  只采集两个真实 B32/Q4 步，并以各秩实际 sampler
  输出数归一化矩阵乘、全注意力、GDN、通信及设备跨度。
  同臂 34 路、四卡释放和原始设备切片核对完成后
  由设备隐藏的独立队列导出，正式基准继续关闭 profiling。

- **BOLE 宽四的设备收益被实际热路径成本盖过。**
  yyp Q4 真实两步（worker 693/694）产出 128/125
  个 token，四秩一致，目标图模式 NONE，原同臂
  34 路逐位通过。原生 Q2 用真实五个 PIECEWISE
  步作诊断。按输出 token 归一化的四秩中位毫秒，
  Q2→Q4 矩阵乘 0.4646→0.2755、全注意力
  0.3636→0.2098、通信 0.4272→0.7093、GDN
  0.1042→0.1549。无已记录 kernel 的时间区间
  0.3608→11.5771，取证设备跨度 1.876→13.783
  ms/token。原 Torch 框架标记显示采样阶段中位
  1179.107 ms，前向阶段 474.643 ms，采样内
  每步约 2017 次比较和归约类框架调用、约 5002
  次拷贝和取标量类框架调用。框架嵌套区间不相加。
  现有成本足以盖过两项设备收益。图、插桩和
  scope 都限制这组诊断，正式三轮继续关闭 profiling。
  设备证据 `7f2cd005d9fcd273c87348765110eee2fd5672d7dd29cecc8c136e29e54e2bcb`，
  框架阶段 `f5e643b1d89747032b5a3de0dd1b805e28ce4476e2276d7d5a9cab0c37751700`。
  按这份证据，用真实 B32/Q4 保留帧验证融合原
  BF16/FP32 逐位及有限值检查。保留带符号零、
  次正规值、NaN/Inf 以及首尾边界反例。物理 5
  队列 `queue-BOLE-Q4-B32-fused-original-row-finite-P5.ABmi903L`
  在当前四卡物理释放后经 MAIN 启动，六轮平衡配对
  同时报告设备事件和主机完成耗时。

- **R22 连续接管试验有真实读回，后续保护条件否决。**
  33204–33256 的 53 个已采样位置在四秩均覆盖。
  33204 两次规约修复实际发布，33205 入态与原生
  逐位一致，实际新操作数在四秩分歧。七次后续
  规约补偿尝试均因 rank0 的前置条件否决，
  完整 34 路中 29 路逐位一致，R22 首差仍为 490。
  独立回执
  `869d036478bd27911da263b1b8630430fd2c53b8ab839469cada922b1b6bce30`。
  下一队列
  `queue-BOLE-R22-continuous-native-size-reclaim-owner-cache-TP4.se83TLQ7`
  分别记录真实显存、图地址、活动范围和 ABI 检查。
  只在确有足够本进程已保留但未分配的 allocator
  空闲缓存时释放，并重新测量原物理门槛及余量。
  保留原 RAW34、FP32 写回/读回及其它活动行判据。

- **R22 连续 L1 入态至写回已逐位恢复。** 33204
  至 33256 的 53 个已接受位置在物理 2–5 的四个
  rank 上，输入、递推操作数、读入种子、FP32 写回
  和 BF16 输出均与实际原生逐位一致。八个位置的
  两处规约补偿实际发布。原资源否决是 rank0
  工作进程的空闲缓存占用，实际四张物理卡及状态
  门槛保持。例：33205 原物理空闲
  466,071,552 B，阈值 521,203,712 B，释放该工作
  进程的空闲缓存后 1,202,171,904 B。
  整模同流仍 29/34，R22 首差仍在 490。
  独立回执
  `2f66abc00e80b8bdc659de364a740777fda2cc1b5c8beca94f692e5db780e104`。
  实际五个分歧角色及一基 token 序号为
  R05/400、R06/512、R13/328、R22/490、R25/352。
  新队列
  `queue-BOLE-five-real-stream-GDN-to-LM-layer-frontier-TP4.7SU8Y7h2`
  已等待本次性能诊断的物理释放，随后在 MAIN
  先跑原生再跑本修复臂。按 6 个源位置核对 48 个
  真 GDN 层的入口和出口、原 LM 输入、可见 logits
  和实际采样。两臂完整原生验收继续保留。

- **融合逐行比较只晋级 BF16。** 物理 5 的
  Q4/B32 真归档输入完成六轮平衡 NPU 配对，
  保留原逐位、有限值、带符号零、次正规及无效
  反例。BF16 设备 6/6 较快，配对中值 −3.30%，
  主机完成 5/6 较快，配对中值 −73.01%。
  FP32 设备 +17.91%，0/6 较快，继续原实现。
  独立回执
  `fcdd6672e8324abf1c1e89b7837d27e395193a78efd725c72ca82a5a2b9f532a`。
  首次调度带入 TP4 的等待选项，单卡入口在
  设备准入前拒绝，修正为原单卡参数后通过。
  已安装同工作路径 BF16 版本，首次实际调用
  另与原比较核对，保留 FP32/非紧凑输入 fallback。
  当前队列
  `queue-Q4-pure-B32-fused-BF16-current-authority-TP4.isPXS6vN`
  对相同 693/694 纯解码步再次记录实际使用和
  独立设备及主机时间，正式配对仍待整模正确性。

- **带 CANN 追踪的 BF16 设备比较整模诊断中止。**
  原启动和热加载完成，Q4 开始记录两个目标步时，
  rank2 Worker 非正常退出，实际 HTTP 未完整结束，
  原修复臂、反例、结果和真正物理释放全部保留。
  当前同容器的宿主内存计数无 OOM 或 failcnt，
  可读的对应 CANN 日志无确定退出归因。
  `dispatch-Q4-actual-pure-B32-fused-BF16-device-phase`
  的该次真实 owner 为 `twig-fixed-Q2-direct-piecewise-continuation.25dpTkb4`。
  按原 owner 已终止和四卡实际释放校验，已开始
  五路后续差异的先原生后候选队列
  `queue-BOLE-five-real-stream-GDN-to-LM-layer-frontier-released-TP4.vdDZe1Ju`。
  BF16 接入将在其物理释放后用
  `queue-Q4-pure-B32-fused-BF16-host-only-TP4.aJdcBYkm`
  隔离 CANN 追踪变量。设备 profiling 关闭，保留
  双步相同规模、真正逐位首次对照、四秩使用记录
  及 34 路原同臂验收。此复验用于判断运行稳定性，
  通过后另取同条件关闭 profiling 的原 BF16 对照。

- **五路分歧均先于实际采样。** 原生/候选完整
  34 路，四秩各记录 6 个源位置以及真实 48 GDN
  层的入、出摘要、实际已发布的 LM 输入与 logits。
  R05 和 R13 的首个实际差异分别是对应位置的
  L1 输出，GDN 入参仍逐位一致。R06 首个可见
  差异是 L0 输出，R25 是 L32 的 QKV/输出。
  R22 在 33204 和 33256 的 L0/L1 入口及输出
  均逐位一致，第一处可观测差异在 L2 的入口及
  输出。五路最终均是实际 logits 不同，暂保留
  整模同流 29/34。独立回执
  `e6175d481f3b627f7fa13806d9b10d6673168f9625c8a4d6017815fbf615265e`。
  下一队列
  `queue-BOLE-R22-repeated-compiled-GDN-stitch-frontier-released-TP4.PxkYgqbK`
  已进入 MAIN。沿同一已签原编译 stitch 的实际
  十三个参数和层间权重来源识别重复的 GDN 层间
  图，复用已证明的当前候选切片规约。首次排队
  缺少实际归还回执的复制，重用当前真实主机清理
  回执恢复，设备准入前的原否决保留。

- **关闭 CANN 追踪的 BF16 运行复验通过。**
  四秩各有实际首用逐位确认和至少 64 次调用，
  32K/512、BS32 的 34 路同臂响应完整逐位，
  实际 693/694 分别输出 128/125 个 token。采样
  主机中位 1152.338 ms。该数值用于无 CANN
  追踪的稳定性判断，保留正式同原生配对与等
  插桩性能对照。原始回执在
  `dispatch-Q4-actual-pure-B32-fused-BF16-host-only`
  的 `B32_Q4_BF16_HOST_ONLY_INDEPENDENT.json`。

- **实机十帧确认 46 层存在移除重复原生回放的机会。**
  独立重核同一次四卡 Q4 正常退出数据，40 份
  所有者回执、十个保护帧、实际原采样顺序和每层
  32 路两套布尔面。后 46 个 GDN 层在四秩及
  所有十帧的 BF16 前向和 FP32 已选状态均通过
  实时的原生对照，首次状态的所有者规则按实际
  首拍/续拍区分。前两个富判据层继续原路径。
  独立 `f36da392477c2c9bbe32cd192fb0e099cb0862a34f8052df484b483042449585`。
  候选已实现直接用实际原采样选择从已持有的
  BOLE 因子重建后 46 层的选中状态，保留首轮
  实际 BF16 值守、正确性不确定时原生回退及当前
  分组的 FP32/BF16 写后完整读回。
  `queue-Q4-pure-B32-mature-tape-settlement-TP4.s178E7py`
  等待当前真实四卡释放。独立读取必须证明安装版
  真正少提交原生递推以及同臂原 34 路实际闭合。
  跨原生整模的正式门槛保持。

- **46 层选中态直接重建真实运行，整模仍未过。**
  保留 L0/L1 原富数值门槛，三步 Q4 的每个 rank
  实际少提交 46 次采样后原生递推，只保留 L0/L1
  两次。原 24 组写回和 FP32/BF16 设备读回完成。
  后续七次 Q4 准入均被四秩当前物理空闲阈值
  拒绝，退回原调度。实际 HTTP 34 路各完整 512，
  对此前 BF16 Q4 仅 22/34 逐位一致，保留原
  Work/同臂验收否决。独立
  `0eaf14ddfad0567623d19829432fb583ffbd9f54e8a9fb336d7eaea7ce97d33a`。
  整模诊断 115.30121 tok/s，TTFT 53.47724 s，
  TPOT 152.93889 ms，E2E 131.62917 s。
  相比上一非正式 Q4 108.74918 tok/s 指标 +6.02%，
  相比历史同负载原生 MTP1 126.99364 tok/s
  指标 −9.21%。两 Q4 臂实际接管 3/10 帧不同，
  不把诊断差值归因到复用算子。当前恢复方向只在
  原 Work 无法借用且当前低于原门槛时尝试释放
  自有空闲缓存，继续重新实测物理余量。

- **R22 已读取四秩真实 AOT 层间 ABI。** 将第
  一个 13 输入、9 输出的边界当作通用模板只实际
  匹配 submod2，因此未处理 L2。原直接候选仍
  29/34 逐位，真实结果
  `572cda1513d8caa4ab6ba15239d1a2a6055317771e8a86eecfc8262517a14425`。
  从本次各 rank 保存的 AOT 只读取编译源码字符串，
  四秩源 SHA 均为原加载的 stitch。32 个相邻
  GDN 边界有两种实际 ABI，L1→L2 是 submod4，
  15 输入、7 输出。已绑定完整的 QKV、B、A、Z
  和 residual 选中行，保留其它活跃行、真实地址
  和显存门槛。ABI 只读证据
  `42aeb385542a5951c1db2d168981b913277cf69a591a7d2bb84075eca2792f01`。
  `queue-BOLE-R22-typed-32-compiled-GDN-stitch-frontier-TP4.oQYC6gVM`
  已实际进入 MAIN。仍按全 34 路及真实 LM 与采样
  边界决定数值是否推进。

- **32 个 GDN 层间图真实逐行恢复，R22 分歧移到 L4。**
  分别绑定 13 入口/9 出口和 15 入口/7 出口两套
  实际 ABI。四秩在八个 R22 位置的每个活跃帧，
  均发布 32 个合格编译段。L2 的边界逐位恢复，
  R22 在 33204 和 33256 的第一处可观测差异均移
  至 L4 输入。仍为 R22/490，整模 29/34 逐位。
  真机独立
  `cdc0331dd705f408031dd4b6e5bec7a55cf257dc0fb347c5b44a87322c8efaed`。
  按四秩真实 AOT，把共用 rotary 缓冲和实际层
  权重分开，绑定全部 63 个相邻分区，其中 16 个
  进入全注意力、15 个离开全注意力，另有 32 个
  GDN 相邻。只读独立回执
  `5396731e596c6b7e84efb747130a4afb21b2ef853e854520384026d607d5a6c4`。
  新队列
  `queue-BOLE-R22-typed-63-GDN-full-attention-stitch-frontier-TP4.eGE72UyQ`
  已等待实际物理卡释放。对当前权重、实际 TP
  子图、固定位置、字节和原访问生命周期执行严格
  原判据，并保留原始 SSE/LM 分歧。
  选择态回放候选恢复冷启动 Work 的四卡队列为
  `queue-Q4-pure-B32-mature-tape-cold-rearm-TP4.sAWNYdri`，
  已获当前 MAIN。只在原 Work 未认领且实际空闲
  低于现有门槛时尝试回收本进程已保留但未分配的
  缓存。原容量、原始 FP32/BF16 及 34 路验收仍需
  独立通过。

本批证据用于限定机制接管、原始数值和严格跨模式验收。
准确率阶段及改进候选继续使用各自真实证据。

### 2026-12-07 Q4 显存冷回收和连续覆盖的反证

- yyp 同一 Qwen3.8-27B、0.30.0、TP4、32K/512/BS32 诊断中，冷回收后 10 个受保护 Q4 步全部由四个 rank 落账。每步每 rank 确认后 46 个 GDN 层的采样后原生递推已省掉，并取得原 FP32/BF16 规范状态读回。4 个步的各 rank 回收本进程的空闲缓存，实际读数重新达到原门槛，合计 16 笔回执。
- 原判定器要求准备前显存快照等于随后准入读数，保留其失败。新增独立诊断用前后两次实测与同一帧/rank 的回收回执闭合，并比对 34×512 原始流。相对前一 BF16 Q4 臂 34/34 完全相同，相对三步 mature 臂 22/34 一致。以上比较均为 Q4 诊断。原生 MTP1 的严门槛与三轮正式对照均待达成。
- 本轮 106.893 tok/s，TTFT 53.325 s、TPOT 173.927 ms、E2E 142.202 s。相对上一 BF16 Q4 臂 108.749 tok/s 为 -1.71%，相对三步 mature 115.301 tok/s 为 -7.29%，相对原生 MTP1 参照 126.99 tok/s 为 -15.83%。多个步骤同时改变，吞吐差异无法单独归因到冷回收。
- 降级逐步冷回收为诊断手段，保留更严格的整模逐 token 判据。后续只在工作区能安全复用、热路径同步与实际设备时间有净节省的纯解码区间扩大接管，继续核对 R22 跨全注意力边界。冻结目标 146.04 tok/s。
- 独立诊断 `read-Q4-cold-rearm-everystep-TP4.ag1qGulD/INDEPENDENT.json`，SHA-256 `d924fc9f8522a652b6e2e417aa1f98268a8fca9ed5633400e4350e84c2d69d7a`。R22 仍由上一节的 MAIN 调度句柄接续。

### 2026-12-07 真机 R22 内核边界与常驻工作区复验

- R22 三种边界合计 63 个分段，在 8 个实际窗口 × 4 rank 全部发布，合计 2016 条，零 veto。与当次原生仍为 29/34 路逐 token 一致，R22 首差第 490。逻辑位置 33256 的 L4 入参 QKV、A/B 一致，首个已观测差异出现在 GDN core 返回，早于 norm、out projection 和 LM head。原生深度 1、候选深度 0，下一步取实际 Conv 后 Q/K/V 以及 native 深度 0 选中后供深度 1 使用的有效种子，与候选当前种子比较。回执 `queue-BOLE-R22-typed-63-GDN-full-attention-stitch-frontier-TP4.eGE72UyQ/INDEPENDENT.json`，SHA-256 `f2d4c13137b986ee0d08bec5285040f23eeea50798d8b87ae0a21b8071f72a8c`。
- 上一轮冷回收中 5 次 native drain × 4 rank 全部拒绝留存 Work。当前候选保留原始 Work 的同 cohort、原生 drain、所有权、ack、K2、容量及别名门槛，接受同时满足完整 46 层替换、原 L0/L1 回放、全部规范状态读回且无回退的另一种退休证明。取消热路径冷回收。设备屏蔽的旧分支、合法分支、缺一层、跨帧、未结束设备栅栏均已检查。
- 四卡 MAIN 正运行 `queue-Q4-resident-Work-TP4.0rgYE0Zt`（目标运行 `twig-fixed-Q2-direct-piecewise-continuation.kGGaftcP`），入口清单 SHA-256 `40039e5ba96dd617007fd71382b73a7b10270cf00762a7dd1627974b40516d6d`。收尾后运行 `read-Q4-resident-Work-continuity.Lm2LFcaC/run.sh`，对每帧 rank 准入、已留存 Work 的 FENCED/ACK/STOCK/TAKE 串联、原状态读回和 34×512 原始流独立验收。同 Q4 对照与原生 MTP1 对照分别记录，各自保持证据边界。
- 冷回收 10 步 1,269 tokens，派发至采样入口共 3.870 s，采样 10.398 s，结算 RPC 0.074 s。排空、准入、分配器调用无同一时钟区间。以签名原生分相预算 `v030-twig-native-15pct-decode-wall-budget.QdXE2gww/PERFORMANCE_BUDGET.json`，保持其它阶段相同、纯解码整体同比提速时，+15% 需要原生 27.725 s 的纯解码时间降到 10.897 s。按现有 Q4 前向耗时，仅修分配器与采样无法达到此目标。下一步拆出纯模型前向及 bridge 的最大 rank 区间，比对原生可复用的图执行。

### 2026-12-07 常驻 Work 实测与初版整模对照

- 本轮 34 条 SSE 完成，10 个受保护 Q4 步、四次四秩原工作区复用全部落账。相对于上一冷回收版，34/34 逐 token 一致，吞吐 106.893→107.832 tok/s（+0.879%）。相对于同栈原生 MTP1 的 126.994 tok/s，本次 −15.088%，仅 22/34 路逐 token 一致。TTFT 53.377 秒、TPOT 171.687 毫秒、E2E 141.109 秒。未进入正式配对。独立回执 `read-Q4-resident-Work-continuity.Lm2LFcaC/INDEPENDENT.json`，SHA-256 `02eaeef7ddaa913a1857d1be7eaac0d68fbe1d45d420647c493802503c20a379`。
- 同模型、长度与并发，V3 首层防护初版三轮均值为 104.324 tok/s、49.393 秒、189.785 毫秒、146.373 秒。当前单轮相对该历史均值依次 +3.363%、+8.066%、−9.536%、−3.596%。另一个起点为真正连续替换的 V6 四轮均值 46.703 tok/s，当前相对其 +130.890%。时期、接管范围与运行参数有差异。E2E 用 32 路终止时钟重新统一还原。独立回执 `read-earliest-V3-and-continuous-V6-to-resident-Q4.mH8HGVkX/INDEPENDENT.json`，SHA-256 `5adb4fc0ba1d92e8ba0139145e114b415c75543841bd7c78f1d643b48a1ecd12`。
- L4 新鲜原生、候选的 MAIN 双臂队列为 `queue-R22-L4-true-conv-fla-current-lease-TP4.9WJuEJ0m`。首次排队误用了上一实验的候卡截止，设备启动前退出 75。当前队列从租约清单的 UTC 终点计算截止，实际 MAIN 准入仍执行原始启动与释放检查。

### 2026-12-07 同负载时间拆解与满批接管上限

- 从两臂 32 个 HTTP 请求和各自已签名的日志字节区间独立回放。原生 409 步，候选 405 步，编号在各自观测区间连续。原生/常驻候选的纯预填充分别 3.713/3.766 s、混合 94.638/97.603 s、纯 B32 10.615/24.629 s、纯 B1–31 尾段 16.254/22.128 s。端到端 129.014/151.940 s，计时器区间外余量分别 3.794/3.813 s。最大差额在纯 B32（+14.014 s）和未满批尾段（+5.874 s）。未满批尾段步数 147→173，各并发区间单步中位均上升。
- 常驻候选 10 个 Q4 步合计 13.697 s、发出 1269 tokens，派发至采样入口累计 3.960 s，采样累计 9.646 s。仅令这些 Q4 步耗时为零且保持其他阶段固定，估计整模 118.517 tok/s。以固定原生其余阶段为前提，整个纯 B32 阶段即使耗时归零，整模上限也是 +8.965%。继续扩大 BOLE 需要覆盖健康的未满批区间或降低混合关键路径，两者皆须先比当前每个新增 token 的实际代价。回执 `read-Q4-measured-mixed-pure-tail-budget.XNwdMkrk/INDEPENDENT.json`，SHA-256 `5765f66d6617cabbbb696a58b70e8b98c867a5baa18ff099d52ae5b7a1cb2343`。
- R22 L4 候选臂取得四秩 Conv/FLA 真值，原生臂的观测器在显存或 capture 联合检查退出。仅重跑缺原件的原生臂，沿用同一候选的四秩实证。新入口在目标角色进入模型前测当前进程可回收缓存，按原阈值判断，分开记录 capture 与物理余量。恢复句柄 `queue-R22-L4-native-headroom-reuse-real-repaired.N1J0oweM`。L2 首步真替换另由独立 sibling 准备。

### 2026-12-07 同调度形状的时间差与 L2 首帧双重数值门槛

- 新独立读证 `read-Q4-exact-active-mixed-tail.yPdyOd09/INDEPENDENT.json` SHA-256 `44f3d8bb5bcba65c8e9905cdef42acb828feff937ca4a125fa3d76e2d8b3838c`。32 个 HTTP 请求各完成 512 个输出。混合阶段共 147 步，85 种 (context requests, context tokens, generation requests, scheduled generation tokens) 的出现次数两边逐一相同。两边都处理 510464 个实际调度的 context tokens 与 4720 个 scheduled generation tokens，候选累计多 2.96511 秒。尾段 147→173 步，scheduled generation tokens 4775→5643。在两边都有的形状上按对称均值计价，步数项 +2.60777 秒，单步耗时项 +3.24761 秒，未匹配形状 +0.01893 秒。scheduled tokens 不能充作已接受的 HTTP 输出。
- 真机 `queue-Q4-resident-Work-L2-after-sampling.Em2JOLJb` 在首次保护帧先交付第 2 层候选 BF16，真实采样后在首个 GDN/Conv 写入之前恢复原生数值核验。四秩各 32 行的候选及原生 BF16 全部逐字一致，四个 FP32 深度判据均通过。rank 2 的零基行 1、12 各有一个元素，原生与候选同时超过原 FP64 参考的 BF16 门槛。四秩表决为 3/4，停止并释放卡，未向 engine 交付该采样，不计整模吞吐。独立回执 `read-Q4-L2-real-two-row-shared-reference-veto.rebSiNcU/INDEPENDENT.json` SHA-256 `3e6c5ef2fc6601a7a4945867fa0d6c6cdc61d7a0675f3e8d35a48de945b9863a`。相同输入和两条门槛下，原样移走此帧原生调用无法过线。
- R22/490 在原生 rank 1–3 与候选四秩已留原算子分解。同一 GDN 入口的 selected mixed_qkv/a/b 相同，已采三秩的卷积输出及归一化 Q/K/V 分歧，g/beta 相同。原生 rank 0 进入 L4 后物理余量 483258368 字节，低于 521203712 字节门槛。旧异源联合读证也受已保留候选几何引用路径不同而拒绝。新同源双臂 `queue-R22-L4-logical-convolution-window-TP4.wgcmgxmr` 的 MAIN 按顺序运行原生及候选，并将四个实际卷积 tap 按同一请求的逻辑位置比较，同时保留原始核、权重、偏置及错位对照。

### 2026-12-07 四卡任务覆盖与第 490 个 token 的三个历史卷积输入

- 同源串行双臂的最终四秩读证 `queue-R22-L4-logical-convolution-window-TP4.wgcmgxmr/L4_INDEPENDENT.json`，SHA-256 `ab6e67fa1a09c8eaaa5ddbff1ad6bf029be5bcf610dff357202807cbdb70eba6`。原生及候选在逻辑位置 33256 的 L4 当前 BF16 输入相同，之前三行在全部 rank 上均不相同。权重、偏置及 activation 一致，两边错位行负控均有区分力，max_query_len 不同。逐 token 全量原判仍为 29/34。后继 `queue-R22-L4-history-producer-to-consumer.ZJOZ4UAT` 按原先后顺序对每个历史行连到本臂此前真实采样接受的输入，并核 L0/L1/L2/L4 边界，区分历史生产与读取。独立 holdout 队列 `queue-Q4-native-L01-with-46-BOLE.rKeNYOO1` 在前臂释放四卡、目标实现封存与 CPU 真实源码预检齐备后通过同一 MAIN 接续，CPU 独立读证可与下个空卡交接并行。
- 截至目标时钟 UTC 15:39:11，过去 6 小时/24 小时四卡 MAIN 准入区间并集占 63.76%/66.57%，分别有 6/21 个超过 5 分钟空档；这两项包括初始化及清理。上一对已排好双臂在主调度交接只间隔 0.065 秒，随后至后继任务间隔 3903.86 秒。UTC 15:40:34 实际卡 2/3/4/5 均已有各自的 vLLM worker。覆盖读证 SHA-256 `015795af0d5d75d1995f184232825dc20bc6cc2cfb6679005ed02776cc7aac0c`。
- 原生与常驻 Q4 在首个请求实际收到第 512 个 token 的时点，全部 32 个 HTTP 请求还剩 4766/4806 个输出，最后一个请求完成还用 16.642/22.648 秒。相对首个完成前后 50 ms 分别检查仍相差约 40 个 token。此客户端事件不是引擎调度边界；验证了两个原始 SSE 和请求 SHA、每条完整序列共计 16384 token。双臂汇总 SHA-256 `3c646c69345fc754aa2519ae44ec917b455197efd8290ee1caafd9e1a762e012`。

### 2026-12-07 尾段 52 个占位步骤的真实来源与干预结果

- 常驻 Q4 与原生的每臂原服务器 tail 连续后缀和 32 个完成 HTTP 流逐步匹配，每步活跃角色集合收缩，每个角色至多一组返回。候选又逐次对齐 `actual_sampled` 中真实 token。常驻尾段调度 5643、实际发出 4744，原生调度 4775、实际发出 4705。常驻 52 步的前序只有配置宽度三的占位值，879 个请求步实际只产生 879 个输出，另外 121 步在真实一列原生草稿下，1955 请求步产生 3865 个输出。独立 SHA-256 `cacdbf117c4ddb17402e2d1e7a84ebe6af2020b550676779a5c6271d2fdf46b0`。引擎 Prometheus 的实际 draft 接受比例，常驻 1910/2809，原生因采样窗分辨率可定在 93.22–100%。
- 在原生已完成真实所有者状态移交、纯解码小批量时，将原 MTP1 查询数量用于原 33280 限长。保留全局三列容量，只有实际 max_seq_len 为 33278/33279 且四秩在当前真包确认 ordinary、一列的步骤可翻转。在实际 `_propose` 入口再次核对宽度及返回列。类似的限长修复 12 月 5 日已经在旧 ordered 运行过，本次验证常驻 Work 加 46 层 BOLE 的工作负载。新队列 `queue-Q4-real-tail-MTP1-drafter-length.NR3sqGln` 的 MAIN/独立读证均 0。测量 tail 55 个翻转步骤、889 行得到真实草稿；全部 warmup+测量共 59 步。尾段 173→148 步，22.128→20.384 秒，均发出 4744 个输出，占位造成的步数 52→1。整模单轮 107.832→108.421 tok/s (+0.546%)，相对原生 126.994 为 −14.625%。TTFT 53.283 秒、TPOT 171.825 ms、E2E 141.086 秒。相对原生逐 token 22/34→26/34，仍属失败。完整同负载切分 SHA-256 `06a3aab8d01b7cfd4141772026690ded02a80ed1d3388a40b94cded7f58e2559`。
- L0/L1 真走原生、保留后面 46 层 BOLE 的独立诊断 `queue-Q4-native-L01-with-46-BOLE.rKeNYOO1` 相对常驻运行单轮吞吐增加 7.60% 至 116.023 tok/s，相对原生 −8.64%；后 9 个非归档保护步采样中位 115.88 ms。对原生完整线 22/34、对原 BOLE 34/34；8 个层/秩组合中的 5 个首帧原生 BF16→原 FP64 参考有失败，旧阈值拒绝。诊断 SHA-256 `afcbb871870251f121c6d26bf13d84c7b1c9192561c98c66b87c0069ad675d72`。
- R22/490 的全部四秩与三行均将各自早先实际采样接受的 L4.mixed_qkv 原样读回。33253、33254、33255 的跨臂 L0/L1/L2 输入及 core 输出均相同、L4 的 mixed_qkv/a/b/core_output 均不同。原本臂卷积写/选槽不是这三行分歧来源。已有 receipt `queue-R22-L4-history-producer-to-consumer.ZJOZ4UAT/L4_INDEPENDENT.json` SHA-256 `c491c5bea5b2cb0350541f6423e4aab34a526926b47adf421d3dd52f28ee61c2`。下一读证已排 `queue-R22-L3-earliest-compiled-history-both-arms.88F75Qlg`，真实图的 ordinal 6/7/8 只取最早位置。
- 普通 mixed CPU 分段计时首次真实启动在挂钩时拒绝之前已包装的 DynamicEngine.ingest，未测出耗时，owner `twig-fixed-Q2-direct-piecewise-continuation.eRjkwXX1` 退出 3 并释放。修复需核验完整实际包装链保持原外层语义。禁止将此轮计入任何性能比较。

### 2026-12-07 四卡调度时间核对与第 3 层采集失败

- yyp 目标时钟 UTC 10:15:37 至 16:15:37 的 43 个 MAIN owner 时间并集为 14244/21600 秒，其中 TP4 为 14083 秒，单卡 161 秒。最长没有本任务 owner 的间隙 14:34:08 至 15:39:11，共 3903 秒。独立时间明细 SIX_HOUR_OWNER_AUDIT.json 的 SHA-256 为 24da1dc6680e36592ff33ed88b426af640eef711bc83d773fee56fe7b41eef1e。每个 owner 的开始、结束均记录原件哈希。历史记录不支持积分得到 AICore 忙时。新租约内 audit-MAIN-four-card-samples.xwvLLikV 每 60 秒记录 MAIN claim、四卡 PID、HBM 和 AICore。
- 队列 queue-R22-L3-earliest-compiled-history-both-arms.88F75Qlg 的两个真实 owner 都正常退出。独立读者退出 3，结果 SHA-256 c3d0decd1a71c4da1b5dd05171619fcd7d271d6949118655354e35f79eceef2b。两个臂都未取得四秩 L3 张量平面。原生采集受余量保护拒绝；候选采集受实际调度形状检查拒绝。读者访问拒绝记录中缺失的 mode 字段，保留其 KeyError。不得据此宣称已定位 L3 数值首差。下次先在 CPU 检查原生四秩实际观测内容，再决定是否放行第二臂。
- 原生释放 16:17:32，候选同秒开始；候选释放 16:24:31，已验证真实三层包装的 mixed 诊断 owner K5COLmJ6 于 16:24:33 开始。三层 host ingress 设备屏蔽预检 f840680a9b007c5d18a8a5625853be3dfd874e57d8c4e3da36492aa1274d0844，四卡计时和吞吐须读该作业独立回执。

### 2026-12-07 严格 Q2 分组状态读回与 R22 首个注意力输出差异

- yyp 四秩严格 Q2 L0/L4 698/699、C700/D701 原生，运行时已绑定真实 policy、native_drain701、FP32 成组读回模块。冻结原 FP64/选中状态和 34 个 512-token HTTP 序列仍通过。真实同入参同几何、同栈诊断队列 64WgDb8f，总报告 bb7738245889b01868384c2b090276c95bbf1541a7fd80b45ee9107f5ce61c9d。原生 MTP1、前一严格版、成组版分别 127.732485 / 126.285067 / 127.077594 tok/s。新版本相对原生 TTFT +0.0553%、TPOT +1.1993%、E2E +0.7002%、吞吐 −0.5127%。两步实际接管 1405.81→1308.34ms，两步原生排空 460.54→462.37ms；单次墙钟总差不全部归因于已定位的改动。
- R22 当前原生四秩在真实位置 33253 获得 21 个平面并通过全部原生流。修复臂预启动最初因设备屏蔽的独立读者在设备可见父进程中重新验权而退出。UkKGX3Gf 保留相同模型与探针，以设备屏蔽子进程重新验原生证明，仅重启修复臂。两臂共八份真实采样，各秩首差均为 ORIGINAL_L3_ATTENTION_SELECTED_OUTPUT/fa3_attention_out。当前挑中行的 Q/K/V 和位置一致；原生有效 B11/T22、修复 B12/T24，实际 M32 packed18。整模仍 29/34，R22 输出 token 490 仍否决。独立报告 1b566e59d1803b20f0ac4db6815ee7de6bd56c74ac2a16049b1c5facbb04871f。接下来针对真实 layer3 backend、该请求逻辑 KV 历史、长度 mask 及实际兼容的 FIA 复算区分。
- 按同一真实原生 129.01433s 测量窗逐步接入 32 个 HTTP SSE，纯解码余 11632 个输出，单角色最多 511；原生纯解码 256 步/26.86914s。其他耗时不变，达 15% 可用纯段 10.04118s。若单步最多 128 个 target 位置且完美接受，每请求最大4个输出仍至少128步；最大8时至少91步。算术可证，缩批高深度与对应真实设备耗时未证。原始角色需求 6acaec3c5c6d5b5c52d235adfbc7eda24aa75131a9e011da68543fcd236465ae，离线预算 4d1f7e030ec7f00fd0616ec449ce31aa59459497d7f9862777db3975c52c9057。四秩已证仅 B32/Q4 十帧共1269输出，容量证据 d4a09c4193fc1bba896cab1b63445a7a672f242fe1549fe3b1064ba565033388。

### 2026-12-07 四卡调度观测和 R22 第三层逐页对照

- yyp 16:20–17:33 UTC 共 74 个完整 60 秒定点样本。40 个四卡同有 VLLMWorker，23 个四卡 AICore 同时非零，26 个至少一卡非零。前一六小时 21,600 秒内 TP4 owner 14,083 秒、单卡 owner 161 秒，无 owner 7,356 秒。owner 覆盖含启动与清理。按样本前缀、各卡 PID 及 owner 核实，报告 92132b61f534d63a536d59bee16fdb9c6091f5d2a1c159895b4052456c04ce64。原生 DM7lIPGp 的 owner 建立至 GRAPH_READY 回执落盘约185秒。
- 混合预填充驻留计时回执 25af22065b6858882306de09c18c1b4c79c490ff672904f72a2743ef10c5c85b，共147帧、85种匹配形状、97.40129秒。五个互斥 host 区段合计 53.855ms，采集本身另耗 90.443ms。这五段在该轨迹上解释不了秒级差距。
- R22 目标绝对位置33253。17:38 UTC 同机原生与 repaired 均结束，paired paged-KV 独立报告 de3d14ce2dc795877609f87b5593ec8779ea6fa70d9434bf9aa40fb992f06659，队列 .0L61ak9V。四秩在现有 provider 上整页与逻辑可见 KV、选中 Q、数学/掩码语义一致，实际得分均不逐位相同。原生 B11/T22、候选 B12/T24；保持 29/34 轻量版 token 490 原否决。几何单变量对照 .aomn5oXG 已通过读取该报告的前置条件，当前控制只到 rank 0，待真机判定。
- 吞吐侧实际 MAIN owner RlK5hsUG，队列 .xI5tiv7i，同镜像预检 2f30e306516617a44082dd4caee96740f2399631668ef83136d5f9c0ca01c95c。复用同一候选 34 路与已签原生流，分别跑严格与变宽判定器。严格 D701 后只缩减一行原生 MTP 草稿，验证 64→63 逻辑位置能否贯通实际四秩；单独截短不会减少本轮 drafter 物理计算。旧等待器 .sufnA3zZ 对纯摘要误用了 sha256sum -c，未创建设备 owner，已用新不可覆盖队列修复。无新正式吞吐或精度结论。

### 2026-12-07 真机不等宽单步与注意力实际工作区

- 严格 D701 原生凭据的层名在真实 writer 中是 L0/L4。原 RlK5hsUG 因读取整数标签退出，不作为长程模型结果。修复运行时与独立读者；采两个真实 owner 四秩各两层回执，共16份，均能绑定同一设备步710。新 .B8rYcEel 由 MAIN 调度完成，严版数值和整模验收仍各以真实 reader 判定。
- .B8rYcEel 真正由四个 rank 对 32 行中一行减少一个 MTP1 草稿，原 MTP 仍实际计算32行，target 63 位又补齐至64。四秩原生 target 索引与同一图回放已核，34路各512 token传输完整，29/34 与同栈原生逐词一致。request-00 在本次变宽后的首个输出即第332个 token 分歧，另有 request-13/22/24/26 首次分歧在328/490/352/280。四轨交叉 7267b76581a7a004bcd19b6e7fb9c4f43c729e00be20dfee05e26bb36c9af22c，原严格仍34/34，历史轻量也29/34，两候选整条流彼此仅28/34相同。淘汰 target 直接改变行宽的该策略。独立判定 2346a5875e67bcfa96d9764603c8b1f4889c4fe10828d4344905d121bb37f960；补齐冻结判定器目录导入后只重读证据，未重启模型。
- 几何 B11/B12 初轮 .6rkzsmf3 的 native RAW34 与四秩 21 面均过，但 query 组合门早退，额外 attention score 为零。物理5独立 query-only .YDbLqXJV 测 native 及局部 invariant 两类实际 V3，含长短两套对照、两几何，共8次。query 和 executor 销毁均成功。原生工作区79976448–80074752字节，局部 invariant 为100663296字节，均超最初37184128字节规划。守住517009408字节实际物理余量。其余行用两套合法长度代替，完整真批仍要用同帧实际参数查询再打分。原始 de3e53e8932212abc4e0814c57fa85627bfdf1ef5a7585c9729e387b91261ad4；分项独立 b8ba3a7a5905084330ee93f260c3e38412eadb712d5b17090bcf2993ed1daf60。
- .cJZ63SMo 同一个 TP4 owner 观测真正第2/3次 MTP forward 的物理行数和 L2 原生 B32/B2。深 MTP 物理缩批的 CPU 源码对照不计性能。当前整模净收益依旧未达门槛，准确率评测未启动。

### 2026-12-07 同缓存注意力对照、两行原生回退及四卡利用率

- `queue-R22-L3-same-backing-stock-and-local-invariant.ECg1h0LI` 在 rank 0、第 3 层、位置 33253 使用相同 KV 缓存。原生 B11 重放 33,792 个 BF16 字完全一致。B12 引入一条真实请求后，原 22 个查询行共变 333 字，其中选中行变 7 字，未复现旧轻量版的选中输出。独立判定 SHA-256 `d23ff57104371ed637903c31b3f38bf3da2e917f049c5076757389e831e08dbb`。原步长下 batch-invariant 工作区为 961,283,072 字节，现有预留量无法容纳。单卡连续张量的 100,663,296 字节只适用于其对应存储布局。
- `B8rYcEel` 的逻辑宽度 64→63 仍填充至 64，长程仅 29/34 路逐 token 与原生相等。直接裁掉 target 验证行已否决。原始四臂重判见 `cpu-real-ragged63-four-trajectory-join.KazCLOOl/INDEPENDENT.json`，SHA-256 `7267b76581a7a004bcd19b6e7fb9c4f43c729e00be20dfee05e26bb36c9af22c`。
- `twig-fixed-Q2-direct-piecewise-continuation.jAZTiGLu` 的第 2 层 rank 2 已取得同一真实 B32 帧两行原生 B2 对照。request-01 与 request-12 均实际接受 4 枚，12,288 个 BF16 输出字和四个深度的 1,572,864 个 FP32 状态字逐位相同。单帧结果不能代替四秩、原 FP64 及长程门槛。队列 `queue-Q4-actual-L2-after-ActiveL0-B2.1Vk7haO4` 保存设备释放和独立终局。
- 较早 `cJZ63SMo` 的 ADDON 实际指向原入口，`yMMaI6Vg` 因替换图执行类方法在服务启动失败。后继改为只观察 propose，独立 CPU 正反控复现旧失败并通过真实 0.30 stock piecewise 绑定。判据 `cpu-propose-only-strict-graph-mask.3vwv41wl/ORIGINAL_PIECEWISE_PASS.json`，SHA-256 `d0a8b490cc846f90d3f7133c2073d6ac3b170b6a56f35646f76852aaf3236ff2`。已就绪的 MTP 草稿各深度真实宽度观测由同一 MAIN 在 B2 物理释放后调度，句柄 `queue-MTP-actual-graph-propose-only-after-B2.AYtSjwx4`。
- 12 月 7 日 18:28 UTC 前 6 小时所有 MAIN 实验覆盖 64.63%，TP4 覆盖 64.57%，最长空档 3,903.86 秒。16:20–18:28 UTC 有效分钟采样 129 个，73 个四卡都有工作进程，42 个四卡 AICore 同时大于零。调度覆盖时间包含加载清理，采样计数不能换算成连续忙碌时长。可复算数据 `audit-four-useful-TP4-handovers.wwyFChpS/REPORT.json`，SHA-256 `e2fb9d6bc000f6e8b9e9fcd10bd2196f437b428f5821fb872affb2b9705fd9eb`。

### 2026-12-07 19:00 UTC 四秩回退及 MTP 末段原位宽度对照

- 同一真实纯解码帧 L2 的 request-01/12 在四秩分别接受 4 枚，B32→B2 的 49,152 个 BF16 输出和四深度 6,291,456 个 FP32 状态值完全一致。原生回退组件独立报告 `queue-real-Q4-L2-all-ranks-B2.4nIjDKp1/B2-read/B2_INDEPENDENT.json`，SHA-256 `e07036a034c7173ab287d76dec27c16f06657b722489083d5a820e8562588906`。
- 物理卡 5 的 GDN 隔离计时使用真实 rank 2、L0 两个连续 Q2 的操作数，原顺序组为四节点，密排初态。每模式八个轮换区组，各 16 次。B32 0.28343 ms；计入收集的 B2 0.29818 ms；已备齐输入的 B2 0.16868 ms；Triton 一次收集并写入 seed 的 B2 0.34119 ms。三者对两行所有 BF16、四深度 FP32 均逐位等于 B32。此版融合更慢；预收集省时只有在真正能摊销收集时才能计入。句柄 `queue-real-fused-B2-gather-row-cost.VVbANVdA`。
- 689/690 两帧的 MTP 深度 2 和 3 都只需 32 行而物理提交 128，按秩先加两深度后取最大设备时间为 7.054/6.444 ms（包含必须实际完成的计算）。真实私有末段对照 ABBA 的 N128 自控全等，N32 两次一致地偏离；每秩两帧分别有 81,647 和 79,264 个 BF16 字不同（每帧 163,840 字），枚举的第三枚 draft ID 相同。原进程继续用原生输出，34 个 HTTP token 流与该诊断的上一原臂一致。独立报告 `read-private-N128-N32-live-model-and-all34.DKm4qK16/INDEPENDENT.json`，SHA-256 `eafcd74b6492fc653819f28daa5a94cb615e2e7011e16ddae374b426866c8771`。禁止把这组旁路的 HTTP 输出当作窄末段整模验证。
- 原 409 步 native 复核在 `cpu-C32-frozen-whole-native-BOLE-phase-wall.SS7OE2K7/INDEPENDENT.json`。同一时钟上独立阶段包含 6 个预填充、147 个混合、108 个满批纯解码、148 个其他纯解码。纯段合计 26.31 s，如保持 94.36 s 混合等其他阶段不变，要达到整模 +15% 则该纯段需要降时 63.59%。这是对该次原生日志的条件估算，不能与其他跑次的区间相加。
- 已发起单真实帧四秩稀疏计算候选 `queue-real-sparse-L2-first-attempt-no-full-B32.Qm2oa6wA`。每个 worker 的第一个获准帧用原始候选侧 FP64 及负对照，按四秩交集保留候选行，至多两个失败行回退。原生侧判据及 34 路逐 token 仍需独立核对。工作区 `cpu-deploy-L2-single-live-entry-per-worker.rrjOwCS1` 保存实际代码；旧 `rich.oracle` 引用已修为原始带哈希的 `rich.load`。

### 2026-12-07 19:25 UTC 四卡真实接管与原生长程对照

- 本机归档队列 `queue-real-sparse-current-HBM-and-local-independent-state.sP3jj6my` 首次在同一真实 L2 帧取得四秩稀疏接管。原 FP64 及负控门槛保持，32 行中候选实际处理 30 行，两行回退。四秩资格采样空余 649375744 至 713248768 字节，依据原设备预留及实测额外峰值所需 613478400 字节。组件报告 SHA-256 `6334f99a888666ec83bb0854a751b35b61261b2cbfab88f1892acf3af380ce85`。捕获张量只在 yyp 本地。原尺寸 B32 独立原生回放的条件队列是 `queue-conditional-L2-native-replay-physical5.7w61u20d`。
- `read-sparse-retry-versus-parent-and-frozen-native.vJxVLeTK/INDEPENDENT.json`（SHA-256 `318e9f3698544eafcab6c67229565cee698a9a6832b64c92439328ec0c09ea69`）核对了 34 路请求的输入哈希和各 512 个真实 token。此次与 Q4 父实现 34/34 相同，与冻结原生 MTP1 为 22/34，父实现自身对原生也是 22/34。当前整模长程门槛未过。严格版继续保留为 34/34 路线。
- 稀疏接管前的原 CPU FP64 单秩一层在另一个真实 L0 输入需 1.1963 秒；完整独立判定用于正确性实验。热路径资格还需要以同一原误差门槛验证其替代实现，并测端到端用时。
- `queue-real-Q4-width-first-divergence-and-blind-reuse.uOecORMr` 将 MTP 末段拆成七个实际子算子。在两帧、四个 rank 上，32 行和 128 行的局部 O-proj 与 down-proj GEMM 对活跃行逐位一致；通信输出在两帧均出现 BF16 分歧。盲帧保持两处 HCCL 为 128 行后 hidden 及第三个草稿 ID 相同，分段私有实现两帧分别慢 18.34% 和 9.28%。HTTP 与同 Q4 对照只对齐 22/34。下一取证在 34 个 HTTP 全部结束后运行实际局部 GEMM32、原 HCCL128，以免改变后续请求的调度，句柄 `queue-actual-postHTTP-GEMM32-HCCL128.yMWrteT4`。
- `queue-real-causal-drafter-D2-piecewise-exact.69oVt3Gb/INDEPENDENT.json`（SHA-256 `290a2dc7b3712f1043c4b961b7dd5bf6c5419740a1b257465b3ecc070f8f9336`）在真实 PIECEWISE D2 的 attention 输出活跃区达到逐位一致，末段未过。新 detached 进程的实际 CANN 日志采用默认 HCCL 确定性开关 false，归档原跑四秩均为 TRUE。对照必须对齐该设置。Q4 父、此次 sparse 及冻结原生三个整模运行均为 TRUE。
- 调度审计 `audit-useful-four-cards-and-current-sparse.jiMDddy7/REPORT.json`（SHA-256 `76f191f7cb1389a259fa0d32cd4764bc64f08748277cd385b2954b3c9e6f589d`）以目标机 UTC 为准。16:20 至 19:22 的 183 个分钟采样，106 次四卡都有模型 worker，65 次四卡 AICore 同时为正。前六小时全部 MAIN claim 覆盖 64.14%，TP4 覆盖 63.57%。采样及 claim 时间不能作整模吞吐。

### 2026-12-07 19:45 UTC 原生 B32 独立真帧回放、D2 及计时口径修正

- 在物理卡 5 依次直接调用当前镜像原生 B32，对应原 L2 真实接管帧四个秩各 32 行。每秩候选 30、回退 2，BF16、四步 FP32 和实际接受深度的最终状态逐位吻合，原 FP64 及错父负控通过。独立报告 SHA-256 `7a14503c27e35152ec47c1fca8f3a07c752b6ea7d652654933a55d91a1225e0e`，获取入口 `queue-conditional-L2-native-replay-physical5.zwvicre3`。首次单卡入口将带有 bytes 的原签名当作两字段签名而在算子前失败。新 sibling 正常检查路径、字节数和 SHA，并用三项篡改负控核验。
- 原 live `pre_stock_gate` 约 1127 ms 同时包含状态读回、原资格检查、逐行摘要与资格投票。此前单独 L0 计时 fixture `GDN-real-pre-stock-FP64-cost-and-memory.LG1ybDEn` 错将原 CCE 保留的 0 号状态槽用作第一个有效槽。撤销其 15/32 数值判读和完整算子成本外推。实际四秩 L2 独立结论来自原 owner 的真实设备槽。CCE 源码 `df05eb13128d859a31afd1c3e5f487ca445d3bbc92b2781295fb4a8bec95e6db` 在两个入口都跳过所有不满足 0 < slot < slots 的块。
- `cpu-real-frame-original-numeric-batched-same-FP64-AST.iLGpBsgg/FP64_BATCH_INDEPENDENT.json`（SHA-256 `68ee306e385ec10c66487a8c0c8bc6898cff2c2f3fd877f744da713971c4e9f5`）在同一真实四秩输入上共享前三个参考节点，四线程保持相同运算次序，参考计算从 375–388 ms 降至 127–133 ms。同样例的批量比较器反而慢于逐行比较器。真实逐字及负控已验证。上述时间只覆盖 CPU 组件。
- 同一原生 K64 D2 PIECEWISE 复现首次在恢复真正的 HCCL 确定性开关后完整过位。四秩真实 CANN 日志和 Worker PID 已对应，attention 活跃部分、已定义填充、最终 hidden 逐位通过，私有 KV 和非目标态保护通过。唯一变更的 D2 归档 `queue-actual-D2-frozen-HCCL-after-sparse-replay.BsHQz4R9/INDEPENDENT.json`，SHA-256 `f006a8da10be0435626b39fede52a3054b61a8a92f79fa9929fa32088e792cb8`。后续 D3–D7 须由自己前一深度的预测递推；评分时单独使用冻结原生响应。
- `queue-actual-postHTTP-GEMM32-HCCL128.yMWrteT4/TRAILING.json`（SHA-256 `4db9c03e8ac33041fad7c81b48f72704623d00c1b9ded0d16e34a4310c6b7729`）在 HTTP 关闭后对 689/690 两帧缩小局部 GEMM，原生通信仍为 128 行。两帧四秩均逐位一致，HTTP 34/34 对齐同 Q4 父。最后一组原生测量的两个投影总时含 11.05 和 17.09 ms 离群值，当前设备计时不能申报稳定收益。

### 2026-12-07 20:04 UTC 连续七步草稿、真实回退代价与首个目标打分分歧

- 同一四秩 owner 先逐位复现原 D2，再连续五次以自己上一步的 hidden 和 token 驱动 D3–D7，无未来 target 数据注入。以原生 MTP1 冻结 HTTP 逐角色核验，31 个可比角色中 30 个连续命中 7 枚，request-28 命中 6 枚。request-17 的历史可见长度含一个额外旧位置，不能计入；这个样本没有验证该难角色。D3–D7 同一秩的最大合计设备时为 23.4941 ms，未含宽 target 验证、采样、回滚。主证 `queue-actual-D3-D7-greedy-one-native-MTP-horizon.xCBkzrRi/HORIZON_INDEPENDENT.json` SHA-256 `7c65c4a795e207d38a90af85a67cb2b97f5587335c1cae9c66853cc19aa0deaa`。离线角色重判 `brief-D7-causal-coverage-rolewise-and-L2-time.1MdXbSKm/REPORT.json` SHA-256 `fe10f3b604ec21549b2963d1e895ca040c2564ca5235e95cbd6e00534e994c58`。
- 扣除 FP64、投票、重放审计开销后，纯算子 30+2 仍慢。四卡独立使用真实同帧 L2 各自原始输入，核对完整原生输出与实际选中状态；四个秩中最大的设备中位时间为原生 0.38390 ms，原位串行修复 0.68258 ms，先发原生 B2 后并行 BOLE 为 0.81746 ms，先发 BOLE 后并行为 0.79164 ms。即便预收集两行输入，双流仍为 0.68204 ms。裸 BOLE 0.21850 ms 不含修复，不能计入净收益。维护者应停止在这条相同 ABI 上叠加 host 同步优化和复制流。设备报告 `queue-actual-L2-concurrent-native-and-BOLE-after-fork.tvoK814J/INDEPENDENT.json` SHA-256 `9e214657002af02e18928a278c02dcc0ea371503160101552877ddf48e9531fc`。压缩状态的潜力仍需通过有真实 target 吞吐意义的连续接管来验证。
- 原生与候选在 rank 2、行 1/12 的原 BF16 门槛各超 1 元素，均通过原 FP32 状态门槛，候选全部四步 FP32 都与独立原生逐位相同。其他三个 rank 这两行均过原门槛。所以仍保留两行全局回退，未调整任何阈值。
- request-28 的第 40 枚输出（零基 offset 39）两边收到相同首草稿。严格/原生真实 target 的第一与第二名分差为 0.125，拒绝该草稿；宽路线该帧实际为 B32/96，其 target 分差 6.25，接受同一草稿。所有 rank 对应一致。首次扩大 target 的 offset 33 根 token 隐态、logits 与接受仍逐位一致。严格臂的 34 路均跟冻结原生一致，宽臂对旧 Q4 仅 2/34；不据此认定已复现旧 Q4 128 槽整条轨迹。两臂源及数值证据在 `cpu-real-strict-Q4-first-target-sampler.iivcho2h/INDEPENDENT.json`，SHA-256 `8feac36cdaf5764f7ffb5fd15472c5885db57707a89f8ba6f9e66a849815e54b`。

### 2026-12-07 20:29 UTC 真实尾帧私有页、八节点算子与严格目标验证

- `queue-native-K1-live-D7-start-R17-R31-and-return.pHVnsR0h` 已从本机原生 MTP1 留下 request-17 的早中晚及最终完成的 request-31 尾帧，冻结 RAW34 全等。独立报告 `b7d70fe63c9fc03660cd3886d940c7c34305d40f88e32e0c126e05b0b2d531c7`。request-17 在原生第 898 步完成，request-31 在 939 步完成。第一份七步草稿命中样本无法评分 request-17。
- `queue-actual-B1-tail-registered-page-lease-and-COW.YdWTjIga/B1_LEASE_INDEPENDENT.json`（SHA-256 `e51b556e5055501ea5125471c967ddeff0e20a5f4a321980323436d43054d54b`）在真实首个 B1 尾帧核对 allocator 租页和完整回收顺序、同 backing 私有 FA 页恢复、原生 GDN/Conv 到私有工作区和相邻 B2→B1 D1；原生 34 路逐 token 全等。该 owner 的 K7 target、K7 sampler 均未执行。
- 八节点 BOLE/DeltaLog Ascend C 单链扩展已在目标机使用原工具链编译链接，沿原实际 C++ 内核并为八行 gate/beta 留足缓冲。源目录同级 `v030-BOLE-DeltaLog-Q8-CPU.pYqBjUPk/Q8_LIBRARY.json`（SHA-256 `c2e94bd9fe5f98ba474bede96d7eb3da74f5ca288aa39224b6deecab509dcd02`），库 `cf8545ab7979d9458f0c62a9821eb816725c8a050b1dfaaf32b8a8efd5d07bda`。四个连续 Q2 的 rank2 真帧捕获在同镜像隐藏设备预检过；`queue-four-genuine-native-Q2-and-BOLE-Q8-independent-op.qCt3VrVQ` 仅在每个实际已选页、接收 token、逻辑位置及 FP32 槽之间全部衔接时用物理 5 回放完整八深；这仍属单层对照，完整性能需同一步真实宽 target 验证。
- request-28 的 35/37 逻辑输出比较后进一步收窄：新 Q4 宿主 `EJhG2rWl` 相对其上轮 `PjIlsDxA` 为 34/34，相对冻结原生及较早激活的 Q4 各为 2/34。Q4 附属槽和严格根在 35（32/32 角色前缀同）、37（31/32）都达到选中角色的末隐藏态及整行 logits 逐位相同，39 的两个原生 target 最优 token 排序翻转。两臂 38 都是 bonus。证据 `813b3a2e832f7841b9d2dd423cf0fe33f50b05d6868c3d98173f7f63e4f20217`。尚无证据将该分歧归于具体层。
- 带观测器的整模型出现其他三个 rank 在物理卡 2 的附加上下文。四个独立轻量进程的旧/新读回短控未复现这一现象，不宜用它的数字直接解释真实服务内存差。低显存观测器整模对照在 `queue-actual-Q4-worker-local-copy-same-target-sampler.J1Qy6NWU`。

## 2026-12-07 20:55 UTC · 纯解码覆盖、R31 七步与 offset 38 首差

- 两个真实对照各自 34/34 复现其对照源。请求 28 在零基 offset 38 的 token 相同，完整最终隐藏态和 logits 已分开。四秩观测到的第 0、1、2、4 层状态与第 3 层采到的 KV 位置相同。下次沿 offset 38 的更深残差定位；两个对照在该位置均有 31/32 个请求的输出前缀可对齐。
- 真 R31 B2→B1 出发，N32 图上的目标请求从输出索引 503 起连续七个因果自产草稿命中原生。仍须同一模型目标前向、原生采样器和选中状态的验证。
- 原生整轮 129.0143 秒。仅满 B32 的纯解码覆盖 10.6151 秒，哪怕这段全省，整模吞吐上限也是 +8.9655%。覆盖整个纯解码尾段后，连续八位置打包的统一整轮单次成本预算，在请求集合固定与允许减员两个事后模型中分别为 129.45、156.89 毫秒。三轮正式收益仍待实测。
- queue-native-K2-state38-exact-strict-owner.gxltljox/INDEPENDENT.json，SHA-256 `00e88b0658d4fad41fc80a8112e4c5a76aa095c43eee3612d94199dfe824fd35`。
- queue-R31-real-B2-D1-to-private-D7.RDZa9aTY/R31_D2_D7_INDEPENDENT.json，SHA-256 `1ced0653a04d5bc3fff99de0c20f89f6cd0571e596e2f5f8696eb0d6c6129c69`。
- cpu-Q8-net-ticket-budget-exact-native-roles.t2lLRhpb/INDEPENDENT.json，SHA-256 `1cffd8110f153f09eec2eb9e3b5ce646d40181ed9acc730b58204cb68b1acdcb`。

- 物理 5、rank 2、L0 的 Q8 组件首次通过原 BF16 和八个选择深度的 FP32 逐位对照，同时通过原 FP64 标准、错父负例及四个真实 Q2 提交边界。原生采集服务 34/34 请求哈希和每路 512 个输出 ID 均匹配冻结原生。证据 `PTuolD1i/replay-on-5/Q8_COMPONENT.json` SHA `e342594bc2113a6aead59612433b6ac33274f7c007bc8c3aa49f5ecc97ec8eb2`。这四次 Q2 连续提交尚不能证明一次完整 Q8 模型请求。
- 私有 Q2 预演每秩 10,240 个 BF16 中 10,236 个字不同，48 GDN 和 16 FA 层均未通过。独判 `bfpkmQX0/PRIVATE_Q2_INDEPENDENT.json` SHA `9a80f60195d85edb7f170a4c2d50b4b5c0ebabf5634466f2f0d53362cc7dd120`。原生安装的因果卷积将 0 认作空槽，旧私有两行使用了 0。改用正槽 [1,2] 后仍须通过原全层判据，实际 Q8 目标和采样器以新的通过回执解锁。
- Q8 组件读证与状态提交计时使用不同的库导出。写接口有 10 个指针参数，含流及最后的 status 指针。首版 ctypes 少声明一个，设备报 507057，未产生有效延迟。修订已从实际 C++ 函数声明核对每个参数，10 个超过 32 位的地址经原调用约定 CPU 往返无损，等待真机验算。

- 后续 64 层对照在每个 TP rank 记录了相同真实 bonus 行的 64 份 5,120 维残差。两臂各 34/34 复现其自身源。零基 offset 38 的 L0–L20 逐位相同，进入 L21 首次不同，之后持续到 L63。下一处分解实际 L20 的 GDN、两次投影与 TP 规约间的返回值。独判 `d7hwfczu/INDEPENDENT.json` SHA `da49d8418a7fe2d20d824cbcf66178c7c604de1d13223b01a256c4aa0f2a4f6f`。
- 修正 64 位 status 参数后，芯片调用已返回，组件计时在前置 BF16 比较仍被否决。需把原生、开关 FP32 见证、实时包装这几路输出和选中状态分别比对。尚无该写回路径的有效设备耗时。

## 2026-12-07 21:53 UTC · L20 首个变动的 rank 与真正的宽 8 写入

- 物理 2–5 的两臂分别 34/34 复现各自前驱。请求 28 在零基输出 38 的严格布局行 57 和宽布局行 86 对齐。首次已测的变动在 rank 2、物理 4 的第 20 层 b（12 个 BF16）。同一投影的 a 及卷积、q/k/v/g、逻辑 37 的状态与四秩残差输入均逐位一致。rank 2 的 beta、状态 38、局部输出投影随后分开，第一次 TP 归约后传播至其他秩。原 b 目前只留摘要。单独复算同一行的前置 norm 和打包的 b/a GEMM，区分输入与 matmul 几何。证据 6da9qg3x/INDEPENDENT.json SHA-256 c358e89c0649ad8672a111c4091eb7d7143edb054a5e2999b270b8a1fe1c3f55。
- 正槽 Q2 对照经全部 48 GDN、16 FA 及各秩 BF16 通过，yl5nrvzn/PRIVATE_Q2_INDEPENDENT.json SHA-256 0ec1a5959cb7c3c5f661e550e283e1a6528e62b68ace8783bcee48898345c8a3。第一次真实 Q8 目标已计算 logits，原贪心采样的无状态空历史触发了调用前检查。修订沿用已安装版本的真实空历史表示及五个反例，公开接管仍须实际采样、各位置缓存、选中态与下一步原生读取均通过。
- 在真正连续四次 Q2 取到的自然 B30/B31 请求集合中，各有 3/2 行原生及候选 BF16 均在同一个字超界。两者逐位相同，各选择深度的 FP32 状态与四次原生提交边界相同。对原输入计算的 FP64 最近 BF16 均过原界。这组判据与历史 N16 阈值不同。设备回执 Of6AThHp 的 B30/B31 SHA-256 分别为 7dbb08653996c5aecb8a25a5deb9c73e4b01970093b5fb99ea456fb8a199a82a 和 a593d0c96dffa01165855c00ac96f2cd49a1d36bdb5eac8712cfe46a6f370a62。真实引擎这四步的每步仍有 32 个请求，未覆盖引擎主动减员。
- 相同输入的单卡读写诊断中，宽 8 CCE 的 BF16 输出正确，但原计时调用给写入判定器的“已验证末端”是 0，实物内核要求 7，正向写回被否决。原对照报告 RtIqbKdC/Q8_ORIGINAL_AND_WRAPPER_DIAGNOSED.json SHA-256 b9fe3b95e769b130af81498abedc40c04e58a33f8b813f6ee9b91a09fba61753。UqScSnMH 用完整验证深度与实际采样深度两个字段，并先检错槽、验证深度 0/6 的拒写及正向状态位。这些诊断均未取得新的整模配对性能。

## 2026-12-07 22:16 UTC · R31 真八步、BF16 可达下限和本地投影

- 标量显存峰值接口修复后，IQueaK0p 的四秩在同一真实目标调用分别采样 8 个 token，与冻结原生片段一致。替换最后一个提案的反例各返回 7 个，原生同进程续走全部 34 路。独判 38227c718690716c27832e2b4fda6eca5e604957475123ba9ee91cb328ad9088 仍为否决。八个位置的 FA 独判 5f64f8806eae90214b3e824a726eaa82a8d53ff334a204758346560ba700f6e1 显示前两个位置各 16/16，随后六个位置各 0/16，四秩一致。最终选中态各秩仅 1/48 个 GDN 层的 FP32 与 Conv 同时精确。
- 各秩 43、38、44、44 个 GDN 层通过原数值门槛，共 169/192。23 个失败中，15 个单独触发整层 BF16 比值、6 个只触发逐词 ULP、2 个同时触发。对实际张量重开冻结 FP64 独立判据，17 个比值失败均为同输入和 BF16 返回类型下不可达到的阈值，最优比值范围 0.0030394354–0.0037396925，原门槛 0.00303。下限回执 e6ffc58be946dbb5eecf7b02dba3ca42cd690b9a65f734f6e261f2cf51d702c4。该实例不再重跑作为可通过的公开接管候选。下一比较使用同逻辑位置的原生 K1 四个实际短步，核对输入、卷积与状态；维持全部冻结指标。
- M9x09ZJp 把原 CCE 验证、回放、所有者写入注册进 torch_npu 队列。正向与四个负例闭合，B1、真实 L0、源 rank 2、物理 5 的 31 对交替设备计时，完整算子路径原生 0.47216 ms、BOLE+DeltaLog 0.36812 ms，逐对中位耗时降低 22.29%；预分配的 31 对分别为 0.22786 与 0.08626 ms，逐对降低 61.80%。单次真实写回和原生相同输入八位置均包含在计时中，取样与整模前向另计。计时回执 9ab18536e0335f83ec61bb1918a17005b0e78781ba509392fdfa2161b3a54340。
- k56hih3y 使用相同真实归一化行和权重，对 L20/rank 2/b 进行原生 M96→两个角色对齐 M64 的盲判。2,304 个 BF16 字中一个改变，得到严格 MTP1 的输出指纹；同源再跑 M96 无变化。设备独判 a0b2ac6a0cdfb30fe3645b6a9645f7660105aad8a59c8e5cb2162108316b70b5；独立 FP64 a31401c7f75581dd7c49f45a6234a04de0e9f056ef202fadc612ca67e9606922 显示在这个字上原 M96 才是数学最近 BF16。单组件修复与已证明的整模净收益须分别报告。汇总报告 82ee1ecd93480931aeade3510ac746611cc50034a8265fd9657bd70a20ff8ef0。

## 2026-12-07 22:45 UTC · 宽 8 对四次原生短步的收益及四卡成本

- 同一轮原生 MTP1 在四卡取得 4 次连续 Q2，并复现冻结的 34 路输出。原数值门槛下，物理短步通过 712/768，合计八位置通过 166/192 个秩与层组合。原生 19 个与私有 Q8 的 17 个组合各自超过最近可表示 BF16 的误差下限。两臂最早两位置的 48 层均一致。第三位置 33272 第 0 层仍一致，第 1 层三行卷积历史一致、当前输入已异。回执 izwztdch/INDEPENDENT.json 0025bb0294c57a84b49cbcfdbca10dcb932695ebfff6573c145103a2c4bba085。沿 L0 输出至 L1 输入的真实算子继续细分。
- 真实 B30/B31 的 61 行中，有 29 行属于四个能过原数值门槛的整组。对照四次原生 Q2 在同一状态池原址更新，一次注册宽 8 含末端提交，整层组件设备耗时在四组的 31 对交替样本中位数各减少 14.848%、17.626%、10.804%、4.939%。119/124 对正收益。各自对比同宽原生时得到的 25.8% 至 28.9% 使用另一比较器。LUKpfKEr/INDEPENDENT.json 4507706128ea6263e6839eac433839ab630b770d5ed3cd57bb5909542e4b72e8。三轮整模性能尚待长程。
- 同一张真实秩 2 输入上，M128 可以修正 2304 个 BF16 字中的 1 个差异。捕获发布及消费者的原基线为 0.02894 ms，M128 为 0.04825 ms。四卡实际接入在 P40 输出槽 5 遇原生整型形状被断言拦下，未产出 34 路比较。按原 FX 的 sym_size_int 修复精确整数相等检查，保留其余槽规则，在屏蔽设备的实际镜像先测正确与错误的值及错槽。阶段 Sk0wwVaD 单独使用可恢复的所有者。审计和新计时归档 d5I4MBbt/SCHEDULING_AND_EFFECTIVE_EXPERIMENTS.json SHA-256 20056b8a9dce5d210d0d0b0f00f80ddd6bd1318f7ffeddb55fda1f8ddfb88bbc。

## 2026-12-07 23:07 UTC · 第 20 层改动真机接管与第 715 步的共同分歧

- 四卡 XOhsAJvj 按旧 32 路冻结输入完整结束。每秩 62 次实际首次目标调用只做 1 次原生 M128，原 M96 调用为 0，下游读取真实返回地址。第 28 路首个不同输出的零基位置从 39 推至 101，批内最早从 39 推至 89。只有两个预热流完整一致，正式仍为 0/32。NxUfA8Gc/INDEPENDENT.json 12a41e0dffb69355ef64950e48f73aea641b79fe6e8953afe78cbe922cb7927f，四秩接入 399333ee7f6c8194137ede8cc9bd2b3d0a2ec519ffe5736621cb18504db0cfa9。真实符号整型槽按原值保持，GDN 实际关键字按原入口透传并核对 b/a 地址。通过原机实现回读主干真实签名 AOT 共 30 项 FX 操作，证实第五个 GEMM 只通过 chunk 及两次 contiguous 产生槽 1 和 2，另五项可继续交由原图写入。YaBwdzzz/P40_BA_DATAFLOW.json d0093348d11f0902e90998204efb11cfcb17287803fb5124db4b13cb01742c80。
- 候选及既有 K2 分别对 32 路每路完整 512 token 做真实采样偏移及 HTTP/SSE 一致性校验。旧版首错分别在本臂调度 689（1 路）、703（1 路）、715（30 路），修复后为 703（第 17 路，偏移 177、本次返回三项中的第 2 项），715（其余 31 路，各自本次第 1 项）。714 宽 3、所有 32 路各发 3，下一次提供 1 个 draft。715 宽 2、所有 32 路各发 1。这是下一步缩小原因的共同切换处。检查上一接受深度与下一输入宽度的真实状态槽、页及首位置采样。fBBHFATR/SAMPLER_FIRST_DIFFERENCES.json f4d34bf9d32cc98f7bd304ee879dbe44d179e980ec3d9f5216b5d594763d572e。
- 单卡物理 5 的发布融合在 29 行覆盖了冻结数值与负例，四组 full layer 配对中位节省微秒分别为 +1.04、−4.44、+0.80、+1.36，61/124 对胜出；维持原发布实现。NdqGh9NG/INDEPENDENT.json fce4d400d62bd0dd0942eb7e404a389bb574248d271b12ddb4c5ee4c229ccc13。非 RAW 汇总 kbf2VDpi/WHOLE_MODEL_LONG_AND_715.json a56461fd156c0d1fac5f42039ffffe1176b631c97181e47cb5e942d98502a2ae。

- 物理 5 的原库切宽对照以可解析合成输入先执行真实宽 3，再执行宽 2。prev=1/2 时三行均按原生 BF16 与 FP32 通过；prev=3 时该行两个当前写槽仍是原值。混合 [3,1,2] 与 [1,3,2] 只有对应越界行不写。直接把 3 截到 2 取错状态。将同请求真正选中的上步末态迁入其当前目标槽，单独使 GDN 选择该槽，全部测试行逐位通过，异请求和物理填充保护齐全。原机独判 5_hoaql_/INDEPENDENT.json 1ff4e95623497549c0a58652ae6a1a21148a0da61f7c80bb5c7a7067ffca688a。此证据针对算子；整个第 715 步需直接读取经过框架 Mamba 对齐后最终传入算子的真实数值和槽，卷积保留自身接受历史。仅对触发条件做通用实现与长程复核。

### 2026-12-07 23:43 UTC · 原机四卡调度、715 真帧和自然 B15

- 按 MAIN 的准入/退出时钟统计资源分配，再分别统计每 15–16 秒的 NPU 进程与 AICore。23:39 UTC 截止的过去一小时共 229 个有效采样，四卡同时有进程 131 个、四卡同时有 AICore 活动 85 个、四卡均无进程 71 个。最长全部未分配区间为 320.53 秒；MZE4qIw4 与 tW1ArOJu 两个 TP4 的原机起止时间相隔 1 秒。复核目录 report-MAIN-four-card-use-and-verified-decisions.A9uDEXDi，SCHEDULING.json SHA-256 f596a54c2a4151523b333689bb4bcb9b8d027a19eba97c196d1bf9ca5e941664。
- MZE4qIw4 的四个实际 vLLM worker 在 715 的原生 GDN 入口均观测到 32 个请求上一帧各接受 3、当前宽度 2。R28、R31 上一步被选的真实状态槽在四个 rank 的完整槽表及状态中仍保留。这两条 wire 首次分歧在从零开始的 101、89。独立报告 read-signed-715-first-target-vs-current-state.Jn7q7FNh/GDN_BRIDGE_INDEPENDENT.json，SHA-256 f1188435b485895fec576d93f7e7f454ea2945c350f4b883261b8d5818858f0f。R17 在 703 的更早分歧需独立定位。
- 原生 TP4 tW1ArOJu 捕获 BS32 自然排空到 B15 后的连续四步，872 至 875，其中 873 请求 22 发生真实拒绝，原生 34 路 wire 通过。独立读证 queue-true-B15-shrink-after-transition-control.JEq2uM1e/B15_NATURAL_CAPTURE_INDEPENDENT.json SHA-256 a06e086ed3bc6dbecec3d88f25b2d1d129852ecc2292f1e97e091458aa028f6e。B15 候选另需配对。
- 单卡 5 原算子搬移对照 YkgElSWQ 在三角色合成帧中，一次满路径的设备配对中位增加 1.314 ms。保留这个有成本的正确诊断对照。独立初态读槽已在同镜像注册，接续队列 queue-GDN-independent-read-slot-real-Q2.VolR0css 在 13 个图内位置的 TP4 作业释放后，由 MAIN 用卡 5 验证 BF16、FP32 和原 FP64；当前未获得整模新吞吐。完整真帧及源码仍按原机权限留在原处。

### 2026-12-08 00:24 UTC · 第 715 步原门槛修复与模型接入

- 7Nelz7gC 收到 B32 第 715 步四个 rank 的真实 Q/K/V/g/beta 和所选 FP32 旧状态，按请求身份核对 714 采样和 715 物理槽，128/128 一致。RAW 留 yyp。四秩 BF16 归一化误差下界 0.00270702 / 0.00241732 / 0.00252739 / 0.00230222，均低于 0.00303。
- 同一轮通过 MAIN 在物理卡 4 和 5 并发执行两个不同的修复对照。独立源槽 CCE 的 BF16 和 FP32 与正确预置的原生逐位相同，原 BOLE 单 ULP 仍越界 1/0/1/1 个词。用完整真实 FP32 状态做 FP64 读出后变为 1/0/0/0。全部 393216 个 BF16 输出的全量两步 rank-one 补偿重组在真机通过，两深度 FP32、DeltaLog 归一化和 BOLE 单 ULP 均保留。全量重组预热后的组件时间约 154–157 ms。
- 同一 head/value 通道跨当前请求筛选，按物理存储行读取种子。ELfIhqS6 的显式读槽与稀疏重组在真实 938 页有步长的存储上四秩均通过原判据，额外峰值从 782237696 减至 45980160 字节。预热后每个 rank 组件 52–55 ms，尚需融合；不计整模增益。独立汇总 report-genuine715-numerical-fix-and-real-projection-repair.WpyG9ubs/ACTUAL_NUMERICS.json，SHA-256 eea85bf219c89e9d2cfe539db872366e723cb56907fe386370fcbb2ad2a8e864。
- Q8 首个分歧在编译图注意力投影的跨秩归约后。真实四秩单分区 jufR0OhK 的两次修复通过 13 个中间点与完整 M32 的四个出口。下一条 2QeJWlcR 在真实 Q8 模型里检验每次投影只启动一次设备集合通信，保留公有输出和各原判定器。
- 修正输出的首个 TP4 整模 1fmp12Fe 在首次请求 HTTP 500。worker 误把 48 层 GDN 当作同一 KV cache group。修复阶段 v030-GDN-48-real-groups-UieJ4z9L 分组验证宿主票据、物理槽和每层元数据，完成原镜像隐藏设备路由、四卡组票据结构的正负例和共 48 层的聚合检查。新 MAIN 队列 queue-real-group-aware-readslot-34-long.7O95zY3P，实卡长程与三轮正式收益仍待核对。

### 2026-12-08 00:35 UTC · 真实 worker 接收边界与 Q8 全模型结果分级

- QJ4OWqZj 中 48 层已按各自 cache group 注册，4 个 rank 均收到真实网络请求。轨迹记录到引擎 713 时，实际 WorkerWrapperBase.execute_model 拒收给内层 NPUWorker 新增的调度参数。保留失败回执。在同镜像真实 wrapper 上先重现异常，再用有请求作用域的传递方式重放正常、空参和异常路径。新实现 v030-GDN-real-worker-wrapper-48groups-yJyw0lCd 的隐藏设备预检及原宿主绑定通过。队列 queue-real-wrapper-715-whole-Q2-model.kglcbxIh。
- 2QeJWlcR 在原生公开路径收到 34 条完整 SSE。私有 Q8 的首个实际接收分区修正已生效；原数值通过数为每秩 41/41/41/44，总计 167/192，各秩的原选中状态仍未通过。独立 FP64 读出证实 25 项失败中 17 项已达 BF16 可表示性限制。全 64 层的对照保留对状态路径的诊断价值。长期调度应在原协议允许的其他自然宽度和批次里寻找可连续接管的机会。
- 两步重组 Python 对照已保留。两个已编译核的设备等价与成本验证已排入 queue-real-fused-715-two-NPU-kernels-original-gates.q6XdzKPr，此前 52–55 ms 的单层对照不能计为整模收益。

### 2026-12-08 00:51 UTC，yyp 真实四秩接管及冻结门槛

- UYLeGeC1 完成相同 34 路输入，各 512 输出，19 个调度步在四个 rank 各收到全部 48 个 GDN 层的显式读槽回执。与冻结原生逐 token 完全相同的请求由旧宽版 2/34 增至 24/34，整模长程仍未通过。首差为 request-28 输出下标 145，定位到该次实际调度 736，B32、宽 3。715 的两个请求首层独立数值已通过。不可用 715 的局部回执推定 736 的结果。
- q6XdzKPr 在物理卡 5 依次重放四秩真实 B32 输入，融合两核通过原 BF16 和 FP32 各深度门槛。相对已验证的旧补偿实现，各秩六对计时的设备中位值由 58.86/59.50/59.29/60.73 毫秒降至 0.71/1.78/2.70/1.06 毫秒。组件时间独立于正式整模性能。可复核汇总 WHOLE_715_AND_FUSION.json 的 SHA-256 为 6ac0786aa239fdb941c33e054074184d05f57a6d29595423c92ea7bc625c7433。
- iXwEl6wq 在物理 2–5 同时重放各自真实 B15 rank。BOLE 接管前三个深度并通过原数值门槛，第四步切回原生，四秩最终输出及状态与原归档逐字相同。第四步 rank 1 的 request-22、head 0、channel 75 仍超原一 ULP，完整 Q4 保留失败。独立汇总 SHA-256 为 361943002f04c3cfe47e9e3941763fa975c33bd8c3d8f1ce8a763b88e79e1469。后一 TP4 整模 owner Frb4Ej39 与此作业释放同秒衔接。

### 2026-12-08 01:15 UTC，原生时间预算与 B15 连续读出

- 以真实 vMRLhR2e 对照的签名请求窗口重新聚合。32 条计量请求各 512 输出，127.7325 tok/s，实测 128.2681 秒。上下文 3.71374 秒，混合 94.36312 秒，纯 B32 10.42685 秒，纯尾批 15.88349 秒。当其他时间不变时，将纯 B32 全部消除最多增加吞吐 8.8482%；达到整模 +15% 需要省 16.73062 秒，纯解码整体至少快 2.7465 倍。保留为分段条件预算，不作为实测速度。
- Frb4Ej39 对上一版 UYLeGeC1 全部 34 路逐 token 相同，对冻结原生为 24/34。715 的旧补偿各秩均被调用，新核零分派。Frb4 的安装栈和启动记录给出 K3 卷积状态每页 30720 B，原包装器按 K1 的 20480 B 过滤。新入口 kCkxq1LQ 保留核、原阈值及分派后的实测检查，逐秩额外记录准入谓词。
- 四秩真实 B15 连续 4 深度因子读出 sa2lpUr1 通过全部原 BF16 和 FP32 判据，L0 的四个递推深度状态逐字与原归档一致，输出与原生分别差 2/6/9/7 个 BF16 字。原生 MTP1 整模 pk8NKyUz 全部 34×512 输出同时匹配 tW1ArOJu、ESsWm4jc、vMRLhR2e；874/875 的在线取证分别在复合谓词处退出，该轮不证明连续接管。后继须保存具体布尔量及实时余量，才能区别 HBM、绑定和状态原因。汇总 RESULTS.json SHA-256 为 4e64435083123c4d46ed51e4813a98ae5dfdac36a1afd9ba2611a272b7b475ad，在线逐流对照保存在 2wMZd5t3。

### 2026-12-08 01:42 UTC，B15 同工计时和在线显存界

- oBktZ9pj 的 19 对真实双步设备计时包含原生两代 GDN 状态。以原生物理槽直接写回后，四秩中位由 27.11–27.20 ms 降至 3.008–3.012 ms，但该次原生为 0.307–0.327 ms。只计这两帧 L0。同工短程数值和四深度状态通过。
- oGRBSMAJ 在冻结输入给出 34/34 × 512 的原生相同输出。874 真进入替换、原 GDN/FA 及采样器均返回，四秩均在末端跌破 517009408 字节原界，875 入口同样否决，不能声称这次连续接管成功。GDN 调用区间分配峰比入口多 714.72 MiB，返回时存活量只多 12.02 MiB。单独真机分段 Lfo48Vnt 显示读取种子独占 2.647–2.660 ms，分段间包含实测提交间隔。首要修复点为在 938 页有步长物理库上取 15 个真实物理行，重新验证峰值及原状态，无需反复跑原版。汇总 B15_BOTTLENECK.json SHA-256 为 4f5a5b8adef0e325435b8c686ed34340068221b89ca83eb80c76240a2bf71d33。
- kMVNf5Zs 的真实 K3 卷积形状已匹配安装栈，四秩各 48 个可见 GDN 层都因完整 backing 区间重合退回。页所有权应依据运行中的统一 BlockPool、各组当步的实际页及完整访问范围。需要覆盖同组别名、跨组活动页冲突与部分 backing 区间重叠的反例。旧核退回时的 24/34 完整输出比较保留。

- KV0069Q2 实测 A2 直接按物理行读取 15 条种子，各秩逐位与原种子一致。冻结四深度判据通过，首次额外分配峰 11828224 字节，19 对的候选峰增量最大 12614144 字节。两次 Q2 候选中位 0.611–0.655 ms，同次原生 0.296–0.330 ms。首个 CPU reader 未显式导入 torch_npu，使用设备隐藏引导修复后复读同一已释放 owner，在 MzdkWVmp 得到原判定 SHA add2b14cbbc9981b5839f2c5fd79f3d3e0c031c20f92efc252f6ee954b3d6c56。此处峰值与先前真实在线余量相容，更新后的整模准入另验。
- R28 同输入第 145 个输出下标的四秩实测，原生与候选在 L0 GDN 的三个前置输入相同，L20 的三项已不同，两个原采样器的 argmax 各自吻合最终发布。原生 SkwtlYuF 一臂完整，候选 PsKi8bgY 因 drafter 在 backing 尾额外保留五页而未获两层递推内部平面；完整首差尚未定位。原生另外观察到 15 个活动请求时共 530 个空闲页，其中 479 页保有前缀缓存哈希。全深度私有 Q8 页探针在租前拒绝，没有发出页或运行 Q8。汇总 LATEST.json SHA-256 为 af3b30db4ac74eefc5e18b303a1bf2bbc9516142b7961c2f477772e82ac2a731。

### 2026-12-08 02:14 UTC　yyp 同期原生与连续两步

- 真机 xm89giEd 在 874、875 连续两个纯解码前向让 TP4 各秩的第 0 层走候选。同期原生 s7qwYoJk 按原 34 路逐词判据通过，与冻结对照完全一致。两臂同输入、各秩四深度状态及局部采样过原判据。候选整模只有 33/34，相同请求 25 在这两次接管输出 435–438 后又一致 51 词，第 490 位（从 0 数）首次不同。首个公开分歧与首个内部偏差须分别定位。独立同期对照 MlyoiFuE，时序 0Q6mHn4D。
- 另一条宽步候选 WnVfqVq4 在 715 的四秩各实际进入 48 层，完整逐词结果为 26/34。首次 L0 两核事件包含约 3.064 秒两只宿主启动器的冷构建。缓存种子 lQzAiZz7 仅在屏蔽设备时验证；待有独立价值的新运行验证其实际命中，核诊断和整模指标分别记录。
- s7qwYoJk 同时完成未改原生反馈和真实 B15 调度边界的 46 页临时借还，FIFO、引用、哈希索引均复原，尚没有跨帧 Q8 前向；独立判定 VvjSNze0。冻结窗口 01:15–02:14 UTC 每分钟采样，四卡同有 worker 44/60，四卡同有 AICore 27/60，载入到首次预热请求的原生窗口耗 182 秒，下一 TP4 在前项释放后 1 秒启动。排程独立判定用 CPU 并在同一次整模诊断合并互不改变模型轨迹的观察；统计以设备与模型实际工作及所得决定为准。总证据 74I3ufLJ SHA256 a08e7f52ff910aeb9ca919e8dc70cadf5975df347a0c6e6e5ff3e3c679a02dff。

### 2026-12-08 03:18 UTC　原数值门槛下的连续两步与全34路

- 双臂真实采样端口 ZzqE9krT（SHA 851abbd0199db0e8774ea1ef8779094e532ac5f83c6f2bdf843c42d1df13556b）：请求25在875第二行的第0层单个BF16值更近FP64，随后同一行L1残差已有差异。在下标489，两边实际接受同一草稿1220。下一枚bonus上词4089在原生得25.500、候选得25.375，词328均25.375，因此平局改变下标490。
- USFtjKP3 实际第0层、874及875、四秩均替换一次且原生GDN计数0。实际两路已经产生的BF16读出相距≤1 ULP时取原生，其余取因子读出。四秩、四深度原数值与选态门槛全通过，34×512逐词匹配 tW1ArOJu、vMRLhR2e、s7qwYoJk；与盘存原生实物相比，仅rank1第875步一字不同。独立候选专用读证 SHA 80612b3b7f09322f3f1e6feb3cda4a6a22ebfff2b07beea56d591b3c90bed736。旧原生专用入口要求候选拥有 NATIVE_MTP1_KV938_INDEPENDENT.json，保留其拒绝。V1Osdjiz 原失因为薄包缺少四个已声明A2文件，恢复 Eq4iHfJ5 已按原签名补齐并在屏蔽设备时重开失败构造器。
- 完整链路证据 SHA 4112a57b2ad899abd6331dde1619ec8cdb3c84d3ef2c4ee4c9d5f099208089f8。取证候选126.477115 tok/s，冻结历史原生127.732485，同取证原生126.451956。至此未做正式三轮，无15%吞吐结论。内联选择核四秩19个三臂配对均过原数值，但完整调用相对独立选择器的配对中位为+0.00476/+0.00820/+0.00168/-0.00278 ms；不能从少一次提交推出整模收益。
- 真实完整32角色的两个纯解码边界各有30个长度可接管角色、119自由页、0无哈希页；B31只7张无哈希页，B23有31，B15有55。单B15完全消除也只有+0.73%上界。MDSchKaZ 绑定256个纯解码步的11632个真正剩余输出，若每步最多14或20个角色取8词、其他角色最多2词，其理想下界分别80或64个前向；平均全包耗时上限119.7或149.7 ms。先测实际纳入角色与资源成本，再谈收益。X1bPVRGD 用真实序号重排恢复已确认相同集的 K1→D7，第一个新 B32 原生回收实验验证专属模型临时前缀缓存的发行分配器语义。

### 2026-12-08 04:06Z 的 yyp 同源草稿、轻量接管和缓存证据

- GUc8vtqM 在原生 MTP1 的 B15 两个连续模型步的 L0 实际替代 GDN。profiling 关闭，四秩分别有三段各15路相邻状态交接，原 BF16/FP32/FP64 门通过，三组同期或冻结原生均为34/34×512。新读证沿同一作业签发的 off 模式复核，原只认开启计时的读证拒绝记录保留。候选126.353762 tok/s，对冻结原生127.732485为 −1.0794%，对带相同取证的原生为 −0.0777%，尚无当前版本正式增益。独判 ffa4f0a14e56b1a8e6c9c7a2f32a7796505d56c26c9b1d1ac7d18da2ab8fccab，真启动四票 74b9a9e5f22eed077e6010daf01f59784e00ce6aaacf1ae5e36b918375fd66c5。
- BciNxH8k 保留原生公开 K1，内部14个角色实际支付D2–D7。在相同隐藏行上交错运行全词表和分片两种原生打分，84个额外 ID 均相同。六个深度的设备均值求和按秩为6.574–6.588 ms和22.911–22.918 ms，当前草稿侧选全词表。对同一 owner 的实际响应，12路七词全中，R17仅连续三词，R22首词即偏离，stock补集R31的一个D1吻合。没有执行宽目标采样。独判 18905c3b225d7349d61c1154b9e88a9f38e7598c7dc15d39f1b46341d82c5b44。
- cvj9atUV 的首个实际纯 B32 边界，30个语义候选各自有一个互异、可写、没有哈希的 FA 尾页能容纳本请求后续8格，检查前后池的引用、哈希和队列相同，34路一致。这只证明页条件，实际写入、回滚、target和提交仍待核验。独判 e187776abfd7c413f94d93ca4e93e9bd9bb2cd84dab752caabd38c2a1dd18e82。
- 已留存的另一条原生 L0 872–875 轨迹中，完整114行含补集，rank1任意 BF16 输出的 Delta 误差下界为0.003113160636，高于冻结0.00303。保留此窗口的失败，勿将其替代873之后实际已付草稿的参考。目标机原始记录留存，读证 898f60954f5cad89297b55082568c9f59294166b7c0fde44ad00325befa7a304。

### 2026-12-08 05:59 UTC · yyp 四卡调度及选态复核

同一小时 229 个有效采样中，150 次四卡都有 vLLM 进程，78 次四卡 AICore 同时为正，49 次四卡无进程。随后 05:51:22 UTC 两个单卡作业同秒从四卡释放点起跑。末态缓存在 L0 两个真实秩分片、24 轮平衡次序下把设备总时从 0.32592/0.32424 ms 降到 0.30671/0.30615 ms，仍受原数值门槛约束，整模验收待测。读证 b6b975b206fc72ff717dd5813cf5a659b2df14cdd82e7139c93026cd81ee5f81。

同一 103 个真实 token 的两个宽批实现跨臂选态逐位一致，192 项原数值判定中 83 项通过。与原生连续四步按绝对位置核对，L0 GDN/Conv3 逐位相同，L3 FA 的 Q8 行 K/V 从首深度即有差异，Q2 行一致。下一次必要的宽批整模运行同时捕获该层写前、写后；当前只据已留存的层定位。读证 ee494faf55df67775b1da31d07bafba52be50e5dac96db4501afdb6b96bed6f9。

### 2026-12-08 07:15 UTC，融合组件整模配对及 P128 数值否决

- 物理 4 的真实交织 KV 恢复组件以 19/19 逐流配对通过。旧/新流中位数为 1.22808/0.08436 ms，主机完成中位数为 1.3174/0.17317 ms。四卡 owner `WAQMwibb` 中四个 rank 都实际执行融合，6 项标志、32 条原生 D1、60 个候选草稿、真实游标及 34 路逐 token 输出通过。候选生产阶段由约 108.55–110.13 ms 降至 39.82–42.38 ms。该结果限于候选生产阶段，不能当作整模吞吐收益。
- P128 四卡 owner `sXwTEs6Z` 验证 BS32、124 行实际宽输入并完成 64 层前向。192 份已落盘完整层判定只有 71 通过、121 未通过。示例 L0 rank 1 的 BF16 reference 项有 1 个越界，误差峰值 0.0078125868，Delta 比率 0.00338575，高于冻结的 0.00303 门槛。
- 数值拒绝在 `layer_modes.py::prepare_selected` 转成未处理的 `ValueError`，EngineCore 因而死亡，32 个 SSE 收到 HTTP 500，raw34 为 0/34。独立 raw34 reader 不是失败源。拒绝后不能提交状态，也不能把已有的 123 个同前缀采样 token 当作完整 HTTP 正确性。下一步先证明可原子恢复原生 MTP1 并完成全34请求，再测优化收益；无法恢复时，逐层改进但保持数值门槛。
- 真实预充值的独立证据为 `PASS_ACTUAL_PUBLIC_PRECHARGE_ALL4_FUSED_PAID_DRAFT`。35 页目标租约映射至33页私有草稿子票有6个负例检查。生产端通过不代表目标票已正确提交。


### 2026-12-08 低成本止损与真实设备回执

- 将短程真实 NPU 配对设为整模前的止损门：数值、连续状态交接、回退安全、局部计时和可覆盖整模份额都要过；不通过即停止扩展，不花数天跑无法达到整模目标的方案。
- 物理作业 owner 和独立 reader 绑定到不同路径时，即使报告脚本退出，也不构成设备试验。启动前解析并哈希核对本轮 source/input/owner 路径；启动后要求每个 rank 的真实回执和物理设备信息，reader 只读取该不可覆盖 owner。
- yyp B15 Q4 双读出真实四卡组件的 4×19 交错配对：冻结数值及四个 FP32 状态通过；selector 中位设备耗时 3.3685 ms，对照 3.3273 ms，慢约 1.24%。这是组件筛选而非 BOLE+DeltaLog 或整模结论，当前应淘汰此读出分支。
- 两层预资格 BOLE 尾段上一轮因旧绝对 owner 路径失配而未打开设备；修复同一份实现与输入在 owner/guest/判定器的引用后，才允许用 MAIN 重做真实代表层短筛。


### 2026-12-08 BOLE 真机止损结果

- 单卡物理 NPU 5、真实 114 行/15 角色 BOLE 与原生配对：BOLE recurrence 0.24480 ms vs native 0.27442 ms（快约 10.8%），但总段 0.37986 ms vs 0.32766 ms（慢约 15.8%）；selected handoff 0.09086 ms 对 0.01902 ms，是主要额外成本。候选与原生 BF16 输出、FP32 多深度状态逐位一致；DeltaLog 判据通过，但冻结 BOLE BF16 仍有 1 个元素越界。该版需停止扩展；仅当融合交接/提交后的小型真机筛选通过原数值门且净耗时为正，才进入长程。

### 2026-12-08 yyp C32 候选激活核验

- 目标为 Qwen3.8-27B BF16、vLLM/vLLM-Ascend 0.30.0、TP4 物理 NPU 2–5、32K/512/BS32。真实 MAIN 与独立 reader 均退出 0；两组不重叠真实 NPU shadow pair 通过同一原生 34 路逐 token 角色和原 FP64/多步状态门，独立报告 `queue-BOLE-DeltaLog-Q2-page-table-reuse-C32.detached-130638Z/INDEPENDENT.json`，状态 `PASS_ACTUAL_TWO_SCOPE_STRICT_DISJOINT_PAIRS_SAME_ENGINE_RAW34`，SHA-256 `099f3c887afc9edd5cbc2662eb4fcc4bb82d9e945d5ebc4312296211edf04dcb`。这是数值/engine-shadow 证据，未归因设备流量或 E2E 延迟。
- 32/32 HTTP 请求各完成 512 tokens，但唯一整模 arm 是原生 MTP1 capacity acceptance，`candidate_activated=false`、`formal_comparison=false`。吞吐 125.8775989 tok/s，均值 TTFT 52569.06 ms、TPOT 137.341 ms、E2E 122750.25 ms；以上只能作为这次 native control/capacity 观测，不能计作 BOLE/DeltaLog 收益。结果 SHA-256 `011fa758f3627a3634222622f3d4fbd171f55b88f1532a93190a6c25cbad9751`。
- 根因：MAIN payload 调用 `lease_bridge.py r5 ... launch_actor.py --max-frames 3`，这是旁路短测；独立 HTTP 服务仍使用 `native-mtp1-capacity4096-util095`。服务日志无候选激活标记。旁路 shadow 与原生整模请求不能拼接成候选整模正确性或性能结果。完整不可覆盖运行及追加归因见 yyp `renewal-48h-20261206T132903Z.6dlzkvbe/HANDOFF_CONTINUE_20261208T1319Z.md` 和 `HANDOFF_CONTINUE_20261208T1320Z_ADDENDUM.md`。
- 当前租约已过 scheduler 的 `boottime_stop_seconds=5793608`（本次核验 `uptime=5793632.61`），物理 2–5 无运行进程。不得再启动设备任务，直到取得新窗口。下一轮先把候选接入实际 serving decode 路径，并由服务进程出具绑定候选 source hash、请求/位置、实际 action、全 rank 的激活票；先过冻结数值及长程门，再跑匹配原生 MTP1 的候选整模臂。三轮 +15% 吞吐目标保持不变。
### 2026-12-08 C32 服务插件接入源代码审计

- 在固定镜像源码中确认 vLLM 0.30.0 的 `load_general_plugins()` 按 `vllm.general_plugins` entry point 加载插件；`VLLM_PLUGINS` 是 allowlist。V1 worker 在构造 NPUWorker 前会调用该加载器。目标机已有候选插件包 `/home/chicaihong/ascend/qwen36-bole-migration.WWGkYAlr/v030-layer0-b32-continuous-active.Fhbvj5Mu`，entry point 名 `bole030_layer0_b32`，入口为 `bole030_layer0_b32:register`。其插件文件 SHA-256 `e0d4495bcdad1d980ca433211738fae6adf1f7ee1850a4e455acdd0a61e05c27`，entry-point 文件 SHA-256 `88ad0fe60b0f09701f5ac400f4f2efa1439c78eb5137452903543645c5239273`。
- 注册函数需要同时满足 `VLLM_PLUGINS=bole030_layer0_b32`、`BOLE030_LAYER0_B32_MODE=shadow`、唯一绝对输出根目录、冻结输入包哈希和容器内 `ASCEND_RT_VISIBLE_DEVICES=0,1,2,3`。安装 hook 在真实 `NPUWorker.load_model` 返回后核验 TP4、同步 eager、Qwen3.8/64 层、原生 MTP1 等条件，再覆盖实际层实例的 `_forward_core`，并绑定 vLLM 0.30 / Ascend GDN 与 drafter 等源哈希。插件加载成功本身仍不算候选接管；必须由同一 HTTP worker 的 rank 收据证明调用、请求、位置、路线、候选/原生分流和状态读回。
- 这是源代码级发现，不是本次服务激活或 NPU 运行证据。先前 MAIN 短程旁路 `launch_actor.py --max-frames 3` 与原生 HTTP 服务彼此独立，不能替代 general-plugin 在实际服务启动环境加载。下次有效窗口应先在 exact image 下验证 Python entry-point 可见性和插件 source hash，再通过 MAIN 启动真实服务、核对四 rank 均报告 hook/install，并以实际纯解码窗口产生接管；mixed prefill 仍走 native MTP1。最先跑冻结短程/长程数值和状态门，随后才进入相同负载的配对整模。
- 同一轮源码审计看到候选的 `Layer0Continuous` 严格要求 B32、纯解码、两个 token/请求、当前真实原生草稿绑定，且候选事务保持原七路数值门、跨 rank fallback 和状态写回读证。不要放宽门槛，也不要在未证实插件进入 HTTP worker 前运行 shadow sidecar。
- 过期租约仍由 `boottime_stop_seconds=5793608` 硬截止；任何新设备执行须先有新的有效窗口和 MAIN 授权。

### 2026-12-16 14:08 UTC · HYPIC 提交状态与 BOLE 整模缺口复核

- 维护分支 `work/qwen36-yyp-maintainer-resume-20261202` 的远端与目标机工作区均为提交 `666b8bb103a6ce2f8aaaa498e07bcbc0c6a4dbf8`，工作区干净；该提交已推送成功，包含此前 HYPIC graph-route 经验台账，但不等于 HYPIC 当前实验已最终封板。
- 当前 HYPIC GSM8K candidate 仍由 MAIN 持有 TP4 物理 NPU 2–5：`main_admit.py` 与 `hypic_quality_eval.py` 仍存活，`quality-graph-c1-cand/gsm8k.c1-graph-cand.jsonl` 已写到 840/1319，最后已写行正确；尚无该 candidate 的 summary 或 exit 回执。既有 `quality_gate_graph_result.json` 的 1319 行 graph-full 对照为 native 1271/1319、candidate 1266/1319、差值 -0.379075 pp，verdict `gate_fail`，不可写成无损通过。
- 目标 Qwen3.8 配置的 `text_config` 明确为 64 层，其中 48 层 `linear_attention`、16 层 full attention。当前 BOLE v030 candidate 的入口明确记录 `full_model_bole=false`、`attached_linear_layers=1`、`attached_layer_indices=[0]`；源码虽检查全部 48 个 GDN 层，但只把已证明的 layer 0 投影和 owner-safe 连续路径安装到实际 worker，未证明后续层的 hidden-state/投影衔接。因此它不是整模 BOLE 接管。
- 当前 NPU 2–5 的显存和 AICore 进程属于上述 HYPIC 任务；本窗口不得叠加 BOLE。下一有效 BOLE 窗口必须先在 exact vLLM/vLLM-Ascend 0.30.0 镜像中取得四 rank 插件安装票，再逐层证明 48 个 GDN 的连续 owner/state 路径；在此之前不得用 layer-0 或 HYPIC 结果声称 Qwen3.8 整模收益。

### 2026-12-16 14:25 UTC · HYPIC 评测停在第 920 条（仍存活）

- 同一 MAIN 作业 `hypic-qc-gsm8k-graph-c1-cand-v1` 和 `hypic_quality_eval.py` 仍存活，TP4 物理 NPU 2–5 未释放。候选文件 `quality-graph-c1-cand/gsm8k.c1-graph-cand.jsonl` 为 920 行，即已完成索引 0–919，最后一行 `correct=true`；文件 mtime 为 14:21:43 UTC。
- 14:25:36 UTC 复核时评测进程处于 `futex_wait_queue`，HTTP 服务 `/health` 与 `/v1/models` 均返回 200；没有 summary、candidate exit 或独立终态文件。该状态是正在等待单个请求，不是已完成或可判定失败，禁止重启或把部分结果写成 HYPIC 完成。
- CPU 侧源码审计再次确认 BOLE v030 入口为 `Layer0Continuous`：`attach()` 要求 `layer_idx==0` 且安装 drafter；`install()` 虽核对 48 个 GDN 层，只实例化 layer 0，入口仍明确 `full_model_bole=false`、`attached_linear_layers=1`。后续 47 个线性层的 hidden-state、projection、共享连续帧与独立 state-owner 仍未证明；当前 HYPIC 占卡期间不做设备激活。

### 2026-12-16 14:36 UTC · yyp peer 暂时脱离 AWMCP

- 原 yyp peer `lgw_2825d301c1d24dcfb57ff30fda632028` 已从 AWMCP 拓扑消失；重复 `a_status`/`a_exec` 均返回可重试的 `target_unavailable`，不能据此判定 HYPIC 作业已退出。
- 该 peer 最后可靠回执为 HYPIC candidate `quality-graph-c1-cand/gsm8k.c1-graph-cand.jsonl` 已写到 `940/1319`（最后索引 939，`correct=true`），此前进程和服务均存活；最终 summary、exit 和四卡释放状态仍未核实。
- 交叉检查的 `crc910_01/mb`、`crc_npu_sh_01/mb` 和 `ch310/mb` 均不是同一工作区：主机名、用户目录或 `/home/chicaihong/ascend/qwen36-resume.61jWrLqC` 均不匹配。禁止切换到这些节点冒充原作业或重新启动实验。

### 2026-12-17 目标恢复后的 CPU 路线复核

- 目标恢复为 active 后，原 yyp peer 仍缺失；本轮没有设备授权或可验证目标机，不启动任何 NPU 作业。
- 本地交接中已有一条更接近最终目标的全层基线：v030 C1 V6 实际在同一 Qwen3.8/vLLM-Ascend 栈完成两条 32K→160 原始 SSE，四 rank 每请求 79 个树步骤、每步 48 层，候选 GDN 实际执行 30,336 次且 armed 原生递推为 0；原 FP64/FA 判据及逐 token 输出通过，回执 `v030-c1-v6-real-replacement-independent.rsWmN2Ew/INDEPENDENT.json`（SHA-256 `5e9b510e7fb8a35b6e76a4293ece7ca0373ea6de50a460cf87b57b75bd39773d`）。该证据不是当前 B32/512 正式性能结果，但证明“全层连续接管闭包”已有可复用起点。
- 因此恢复目标机后的首选路线是恢复并核对这份全层 C1 V6 source/owner/state 绑定，再在 Qwen3.8-27B 32K/512/BS32 下做最小长程复验；不要把当前 `Layer0Continuous`（`full_model_bole=false`、1/48 层）简单复制到后 47 层。

### 2026-12-17 yyp 恢复后的 HYPIC 最终回执

- 原 yyp peer `lgw_2825d301c1d24dcfb57ff30fda632028` 已恢复，`a_status` 返回 `routeDecision=peer_direct`、目标主机为 `chicaihong`；`main_admit.py`、`hypic_quality_eval.py`、vLLM worker 均已退出。物理 NPU 2–5 均显示无运行进程，当前只剩约 2.88 GiB/卡的基线 HBM 占用。
- HYPIC candidate 的最终文件已闭合：`execution-20261202T131927Z/continuation-48h-20261215T074500Z/quality-graph-c1-cand/gsm8k.c1-graph-cand.summary.json`，1319/1319 请求完成、`correct=1268`、准确率 `96.13343442001516%`，细节 SHA-256 `13d2faecbd74a9fda35b45f070e6544f9d902cbf40dba4110eb7e18dfe6e2e49`。这证明 HYPIC 运行收尾，不证明无损通过。
- 配对门禁的权威结果仍是同目录 `quality_gate_graph_result.json`（创建于 `2026-12-15T15:00:36Z`）：native `1271/1319`、candidate `1266/1319`，差值 `-0.37907505686125853 pp`，95% CI 下界 `-1.00396583275462 pp`，`verdict=gate_fail`。最终 candidate summary 的 1268 与门禁中的 1266 属于不同阶段制品，不能混用；正式结论按门禁文件保留为失败。
- 本次没有启动 BOLE 或新的 NPU 实验；恢复后下一步仍须先取得新的有效独占窗口，再核对全层 C1 V6 的 source/owner/state 绑定并做 Qwen3.8-27B 32K/512/BS32 长程复验。
