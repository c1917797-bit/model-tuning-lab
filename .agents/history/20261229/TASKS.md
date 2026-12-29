# 昇腾推理任务台账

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

## 维护记录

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

[S193 双档 MMLU 068 与 64K 自由排批](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER193.md)和[回执](../../experiments/exp-20261225-tokenweave-mmlu-068-burst.yaml)。先核对 071 两档和终态，再接续原 MMLU 队列。S193 已自然释放，不能为取得活动记录重复启动同一轮。先用有入场差异的独立样本检验新增请求数和原本相同请求是否退化。

[S192 排批对照与 MMLU 062](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER192.md)和[回执](../../experiments/exp-20261225-tokenweave-mmlu-062-admission.yaml)。先核 MAIN 与原控制器。32K 自然容量对照未获准入，返回 75，需确认无 owner 后才可接续。不得重复运行 C32、C64、D64 或复用诊断成绩。

[S191 64K 原生重现 28 条变化](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER191.md)和[回执](../../experiments/exp-20261224-tokenweave-q64-controlled-mmlu.yaml)。保留 029 全量队列。32K C 尚需单独重算 3260 和 3245。若有同预填充形状异常，优先追踪具体执行差异。受控结果不替换自由评测。

[S190 第二步排批与末行退化](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER190.md)和[回执](../../experiments/exp-20261224-tokenweave-mmlu-026-second-step.yaml)。保留 026。优先核对第 2、4 包的第二步新请求数和后续行数。首步相同不足以判定排批一致，64K 两包均未直写仍有退化。按原队列接续 029。

[S189 逐批检查相同形状下的分歧](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER189.md)和[回执](../../experiments/exp-20261224-tokenweave-sealed-cohorts.yaml)。等待第 026 组封存，先看新结果里的 geometry.same、unknown 和评分损失。按同档原生对照，保持现有队列。

[S188 第 023 组先核排批再复查回答](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER188.md)和[回执](../../experiments/exp-20261224-tokenweave-mmlu-023-shape-first.yaml)。统一版 32K 为 768/768、64K 为 716/768 题逐 token 相同。保留第 2504 题风险，继续查同形状差异。

[S187 全目录核对与第 023 组原生对照](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER187.md)和[回执](../../experiments/exp-20261224-tokenweave-catalog-paired-prefix.yaml)。全目录 439 包输入一致。只统计连续封存配对，按版本分列。照现有轮转节奏有超时风险。

[S186 MMLU 变化题评分覆盖](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER186.md)和[回执](../../experiments/exp-20261224-tokenweave-paired-parser-coverage.yaml)。按已封存的组运行 pair186.py，先确认原对变错及截断，冻结与诊断成绩分列。新旧版本分别统计。

[S185 预填充分块与第 2504 题](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER185.md)和[回执](../../experiments/exp-20261224-tokenweave-prefill-admission-020-023.yaml)。023 的 32K A 冻结 13/384，未解析 364，未计入配对。核对 64K A 及两档 B 的入场、形状和逐题变化。

[S184 交付版 MMLU 020 四组复查](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER184.md)和[回执](../../experiments/exp-20261224-tokenweave-unified-mmlu-020.yaml)。保留 0.1 前 896 题及 0.2.0 的 384 题独立归属，继续同档 023。累计覆盖每档 1,280/14,042，不能作同一版本全量。

[S183 统一包计时入口与原生格式复查](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER183.md)和[回执](../../experiments/exp-20261224-tokenweave-unified-paired-entry-native-mmlu.yaml)。两档原生 020 答案已有 28 条不同，全部在第 4 批。保留各自 A。先做同档 A/B 配对，不以跨档差异抵消原对变错。

[S182 64K 受控原生重算](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER182.md)和[回执](../../experiments/exp-20261224-tokenweave-q64-recompute-release.yaml)。同输入与容量控制可重现 64K 的全部 25 条差异。复用有效回执，不再重复 A/B/C 诊断。完成 020 两档配对并复查评分缺失。

[S181 统一版 64K 自由长程](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER181.md)和[回执](../../experiments/exp-20261224-tokenweave-q64-release-free.yaml)。核对 25 条差异能否在原生重现，尤其是 request-08 和 request-23。不要把 924 块和 892 块混作同一容量，不得把受控结果当作自由通过。

[S180 统一版精度接续](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER180.md)和[回执](../../experiments/exp-20261224-tokenweave-unified-mmlu-continuation.yaml)。先核对 64K 长程终态和 020 双档 A/B，保留分版本分母，不重复旧版。未完成正式三轮或无损验收。

[S179 32K 原生重算](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER179.md)和[回执](../../experiments/exp-20261224-tokenweave-q32-release-recompute.yaml)。先查 64K 第 017 组及 tw174-check.GVFrpp0E，已闭合 32K 不重复生成。

[S178 交付件代码复核](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER178.md)和[回执](../../experiments/exp-20261224-tokenweave-release-code-audit.yaml)。复核 S170 第 017 组及 S177 两条作业，分别记录实测版本。

[S177 64K 验证时限](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER177.md)和[回执](../../experiments/exp-20261224-tokenweave-q64-verification-clock.yaml)。复核 tw176-control.kg8vZY0o/32.log、tw174-check.GVFrpp0E/64.log 及启动标识，按新目录验收。

[S176 统一版 32K 长程](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER176.md)和[回执](../../experiments/exp-20261224-tokenweave-release-q32-long.yaml)。先查 64K 的 retry64.log 和 tw176-control.rr9pvPQm 的 32.log、进程及作业目录，按同一组输出核对。

[S175 长程交接](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER175.md)和[回执](../../experiments/exp-20261224-tokenweave-long-admission.yaml)。按原作业回读四秩、状态及完整输出。先确认是否已有模型目录，避免超时后重复启动。

[S174 统一版 64K 与分组差异](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER174.md)和[回执](../../experiments/exp-20261224-tokenweave-release-split.yaml)。重读两档独立长程验证及逐 token 首差，单列 014 组的末行诊断损失。冻结协议未改，正式均 0/3。

[S173 交付版实机核对](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER173.md)和[回执](../../experiments/exp-20261224-tokenweave-release-quality.yaml)。分别复核统一版 64K 与旧版 014 批，禁止跨包拼接。两档正式仍 0/3。

[S172 初次批量分歧](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER172.md)和[回执](../../experiments/exp-20261224-tokenweave-wave-admission.yaml)。先按实际预填充形状和混合步接管情况核对第 014 组输出。冻结评分首批 127 条未解析，诊断不可顶替。保留正式无损要求。

[S171 单插件双档](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER171.md)和[回执](../../experiments/exp-20261224-tokenweave-unified-plugin.yaml)。用户入口见 [安装目录](../../../projects/qwen36-paper-portfolio/plugin/q38_weave/README.md)，测试和报告单列。按 S170 先查精度控制器。

[S170 MMLU 批量评测](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER170.md)和[回执](../../experiments/exp-20261224-tokenweave-mmlu-batch.yaml)。全量输入及分组重解码已核验。等待首轮真实批量结果，原单并发保留。

[S169 配对入口的窗口校验](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER169.md)和[回执](../../experiments/exp-20261224-tokenweave-paired-owner-clock.yaml)。原精度作业不重启。独立证明、长程和自由调度问题仍待解决。当前窗口用于精度续跑，预检不代表正式调度或计时。

[S168 恢复判分与续跑](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER168.md)和[回执](../../experiments/exp-20261224-tokenweave-recover-mmlu-scoring.yaml)。续期第 015 批已有两个有效配对。下一批 016。分开核对两档，沿用 S165 连续复核。64K 只在评分进程初始化一次，token 数来自传输记录并用每题长度复查。

[S167 混合批末行核对](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER167.md)和[回执](../../experiments/exp-20261224-tokenweave-mixed-answer-format.yaml)。背景样本不并入正式分母。两档继续第 015 批，严禁以字母相同替代逐 token 无损。

[S165 双档 MMLU 前 256 题](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER165.md)和[回执](../../experiments/exp-20261224-tokenweave-mmlu-dual-window.yaml)。两档继续第 015 片，各剩 13,786 题。保留冻结首行评分，末行结果独立列示。单并发无混合预填充命中，不能认定 BS32 无损。

[S166 独立插件交付](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER166.md)和[回执](../../experiments/exp-20261224-tokenweave-plugin-distribution.yaml)。只需按档位选择对应包，避免混装。继续 S164 的 MMLU 和后续交付验证，归档不改变原始结果和审批窗口。

[S163–164 两档 HumanEval 与续期](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER164.md)和[回执](../../experiments/exp-20261224-tokenweave-humaneval-and-renewal.yaml)。新窗口 2026-12-24 09:03:02 至 12-26 09:03:02 UTC，yyp 2–5 卡依旧 MAIN 共享轮转。先查身份与 terminal/failure，再看首个实际 owner。32K 下一片 014 或 015 取决于真实回执，64K 为 015。不得重复启动。

[S162 双档 GSM8K 全量](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER162.md)和[回执](../../experiments/exp-20261224-tokenweave-q32-gsm8k-complete.yaml)。继续核对 32K HumanEval 第 011、012 片及有余量的 MMLU，不重跑已通过的 GSM8K。原评分不变，保留 64K MMLU 第 015 片断点。三轮启动和评分入口已接好，待独立无损证据与实际 MAIN 联调。

[S161 精度队列交接](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER161.md)和[回执](../../experiments/exp-20261224-tokenweave-q32-quality-handoff.yaml)。只核验当前精度与交付。核对 32K 008–010 配对，核实 S158 结束后是否已按 MAIN 接续 011–012 HumanEval 和有余量的 013–014 MMLU。前序异常或超时先查已运行的组，禁止重复提交。冻结逐题判分和多轮要求不改。

[S160 双档部署预检和精度](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER160.md)和[回执](../../experiments/exp-20261224-tokenweave-paired-preflight.yaml)。沿用 MAIN 检查 32K 第 8–10 片。下一轮授权后确认 64K 第 15 片及 32K 其余任务断点。维持冻结计分。真实长程和逐题精度通过后方可接入正式三轮采集，不以旧诊断充数。

[S159 MMLU 首片与混合批](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER159.md)和[回执](../../experiments/exp-20261224-tokenweave-mmlu-first-pair.yaml)。继续按 MAIN 核查 32K GSM8K 第 7 片与 64K MMLU 第 14 片。冻结评分、自由调度差异、长程与三轮正式仍分开核验。32K 8003 号首差也在无直写的 64K 短题组出现，勿据此放行。

[S158 64K HumanEval 全量配对](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER158.md)和[回执](../../experiments/exp-20261224-tokenweave-q64-humaneval-complete.yaml)。继续 32K GSM8K 第 6 片及 64K MMLU 第 13 片。检查新队列终态，不能把旧 failure.json 当成新失败。单列混合批与自由调度差异。未完成的任务精度、逐 token 和各三轮正式配对仍须核验。

[S157 64K 部署 GSM8K 全量完成](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER157.md)和[回执](../../experiments/exp-20261223-tokenweave-q64-gsm8k-complete.yaml)。检查 64K HumanEval 的 128、36 题两片独立隔离判分，32K 继续从题号 512 配对。保留 S154 原判和换块复核、自由调度分歧及两档 0/3。按原窗口执行，未完留存断点。

[S156 两档精度与 32K 状态复核](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER156.md)和[回执](../../experiments/exp-20261223-tokenweave-q32-state-quality.yaml)。接续现有精度队列，核验 32K 第三片和 64K 第十片。按原门槛分别核对自由调度和同序结果。保留 S154 原判与 S62 换块复核，不为原生同样的重置重跑。正式三轮与无损均未完成。

[S155 原生重现 64K 全部 27 条分歧](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER155.md)和[回执](../../experiments/exp-20261223-tokenweave-q64-order-result.yaml)。保留两档精度队列，核验 32K 第二片及 64K 第九片。检查 tw154-state.TZ3lGMOJ（2458742 / 709756641）两组状态和缓存写回，查原终态后再行动。受控结果不替换自由调度结果，继续按双档 10% 无损交付。

[S153–154 双档精度与状态控制](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER154.md)和[回执](../../experiments/exp-20261223-tokenweave-full-and-state-controls.yaml)。继续两档全量精度并查 Q64 第八片。按次序核验 S153 的 27 条分歧及 S154 的长程采样、缓存写回。未取得实际配对前不得计作无损或正式通过。

[S151–152 双档精度与 Q32 原生独立重算](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER152.md)和[回执](../../experiments/exp-20261223-tokenweave-q32-full-and-native-control.yaml)。按原 PID 与启动标识查两档全量和分片回执。不要重投队列或重复十条输出重放。下一项是核实实际交付版同批次状态，原自由结果独立列出。无损后做两档三轮配对。

[S150 双档候选包与 Q32 精度](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER150.md)和[回执](../../experiments/exp-20261223-tokenweave-wheel-smoke.yaml)。继续 Q64 原队列第七片配对，Q32 全量需独立核验。优先核实混合批无损、MMLU 未解析和自由调度长程差异，保留原始判分。通过后各做三轮正式配对，不追加无关提速实验。

[S148 跨批次首差与第五批](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER148.md)和[回执](../../experiments/exp-20261223-tokenweave-cross-batch-prefix.yaml)。按原目录继续 part-005 及以后配对，GSM8K 尚余 679 题。精度按原分母和解析规则。跨批次结果仅用于定位，不得改配原生基线。

[S146–147 精度与混合覆盖](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER147.md)及[回执](../../experiments/exp-20261223-tokenweave-serial-and-background-coverage.yaml)。继续 part-004 及以后的原始逐题配对。检查未解析与截断。52 道历史 BS32 背景题仅作单独诊断，不计入 smoke 或全量。

[S145 评分解析覆盖](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER145.md)和[回执](../../experiments/exp-20261223-tokenweave-parser-coverage.yaml)。继续按原目录完成 GSM8K、HumanEval、MMLU。每组区分未解析、有效错误、超时及截断。分母和评分不变，保留原任务截止。

[S144 GSM8K 累计 256 题](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER144.md)及[回执](../../experiments/exp-20261223-tokenweave-ordered-score-rollup.yaml)。全量目录 15,525 题中已配对 256 题，保持单并发与冻结请求。检查 part-002 及以后连续分片的 owner、计分和首个待验题号。原机使用 cohort144.py 传入实际完成的连续分片数汇总。原始截止和共享轮转不变。

[S143 GSM8K 首片配对](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER143.md)及[回执](../../experiments/exp-20261223-tokenweave-serial-pair-000.yaml)。全量目录已逐题配对 128/15,525。检查 part-001 的 A 与 B 服务、评分及队列，保留实际截止时间和每片冷启动边界。原机可运行 `bash "$F/recheck143.sh" "$D"` 复判首片。其余精度和长程状态继续单列。

[S142 精度队列与原生前半片](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER142.md)及[回执](../../experiments/exp-20261223-tokenweave-ordered-quality-queue.yaml)。123 片共 15,525 题的请求已核对。先读 S141 双组评分和常驻证明，再按目录逐片检查调度、退出与原对变错。若窗口不足或评分异常，保留首个未完成分片。无损与正式性能另判。

[S141 全量精度首片](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER141.md)及[回执](../../experiments/exp-20261223-tokenweave-serial-gsm8k-000.yaml)。先完成本片原生与插件的逐题复核。原对变错逐条记录，按原目录接续剩余 GSM8K、受限 HumanEval、MMLU 分片。不要改成 BS32 评测或更换首行规则。保留混合路径单独诊断。

[S137–140 混合精度小样本与投影筛选](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER137.md)及[回执](../../experiments/exp-20261223-tokenweave-long-background-and-down.yaml)。保留小批原生 GateUp，停止更换配对权重和仅调整 Down。复用现有响应区分调度与算法差异。后续用完整混合批的 Attention、GDN、MLP 与通信总时间筛选，保持独立插件、原数值门槛和自由调度判定。

[S136 双档单轮阶段达标及精度小样本](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER136.md)及[回执](../../experiments/exp-20261223-tokenweave-mixed-quality.yaml)。用户确认两档单轮吞吐超过 10% 即完成这一阶段。32K +10.55%、64K +15.60%，距各自 +30% 仍需省 16.765 / 41.506 秒，正式均 0/3。64K 部署首次在精度小样本命中混合投影，6 题原对变错 0，逐 token 全等 4/6，MMLU 两组均 0/2，VTC 直写 0。下一步核对 S137 长背景下四秩实际命中，分开报告逐题回退、自由输出、全量精度和正式配对。保留混合预填充计算的优化主线。

[S135 原生重现九条分歧](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER135.md)及[回执](../../experiments/exp-20261223-tokenweave-native-order-reconstruction.yaml)。32K 一次受控原生重放与 S130 自由 B 的主测 16,384 个输出、329 步汇总批形及 32 条包宽均一致。原始自由 A/B 仍为 23/32，缺 B 的逐请求工作进程状态。停止为这九条反复重排或单测尾段。下一项改混合预填充主计算，先核算覆盖和整段预算，以实装同版本同调度长程状态核验配合自由原始协议，不在正式服务注入排位。

[S130–134 整模停滞核账与三条请求定位](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER130.md)及[回执](../../experiments/exp-20261223-tokenweave-day-and-critical-path.yaml)。历史单轮 +10.55% / +15.60%，还需省 16.765 / 41.506 秒，自由计时全等 22/32、5/32。正式各 0/3，无损未过。窗口内 102 个四卡作业，带观察器诊断用时占 86.56%，无观察器整模计时仅 1 次。新 32K 验证为 23/32，九条首差都早于 v2 回执形状能影响的第 453 位。S131 逐位 2,272 项通过但速度 0/4。停止单独调整切点和通信。用原生生成检验入场排位能否重现三条新分叉，仍独立保留原始判定。新性能分支须看混合 MLP、Attention、GDN、通信的整段耗时。

[S127–129 非齐长解码与投影复测](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER127.md)及[回执](../../experiments/exp-20261223-tokenweave-ragged-projection.yaml)。32K 非齐长纯解码实际使用 512 次 v2 返回。对 A69、R72 的 16,384 个输出、434,688 项写回和 20 号请求全部 512 个采样位置均一致。原 A60 与候选及两份原生各异 4,131 项状态，仍保留拒绝。两组投影 4,544 项逐位全等。每秩全量保留副本预计多用 8.39 GiB，不能直接装入服务。预取编译失败，另两种完整 K 循环有位差且慢。接续先核原始同时放行的非齐长路由，再验证分带投影的单份权重方案与保护高度，按完整周期测净值。

[S124–126 混合四层周期与非齐长解码](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER124.md)及[回执](../../experiments/exp-20261223-tokenweave-cycle-fia.yaml)。32K 诊断的主测 16,384 个输出 ID 和混合步 34,816 项活动状态均一致。全程状态异 4,131 项，首差第 805 步。第 822 步第 3、11 层 v2 旁路 64/64 全等，B123 与 B126 在第 16 层分开。无损未过。单流 HHK 在不同层窗口平均少 0.493 ms。即使归约与归一化免费，按乐观假设每周期仍差 6.708 ms。下一项把混合 MLP 与 Attention、GDN、通信一起计时，同时核对第 15 至 16 层和更早完整图，保持 BA 行序。

[S121–123 混合 GDN 与长程状态](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER121.md)及[回执](../../experiments/exp-20261223-tokenweave-head-layout.yaml)。32K 诊断的 16,384 个主测 ID 和 68 个接管步的 34,816 项活动状态摘要全等。全程与原生仍有 4,131 项不同，首差在第 805 步。新旧插件首次在第 822 步第 4 层卷积分开。无损未过。单流 HHK 仅保留诊断。停止按头双流和按整请求重排。下一步同时检查非齐长解码的原生数值波动与混合四层周期实测，保留 BA 原序。

[S117–120 四卡投影和注意力](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER117.md)及[回执](../../experiments/exp-20261223-tokenweave-bands-and-collectives.yaml)。非等宽三片加 GateUp 分列逐位通过，墙钟 48/48 胜出，四帧只有一帧达到双时钟幅度。独立通信组为 0/4。第 11 槽拆分后四秩共 272/272 次偏离，拒绝接入。根据 S98 的乐观估计，混合四层周期仍需省 9.778、9.728 ms。停止单独调切点，先量化真实 Attention、GDN、投影和通信可重叠时长，保留 S109 与 S116 自由调度反例。

[S114、S116 两次 64K 原生重复](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER116.md)及[回执](../../experiments/exp-20261223-tokenweave-ready-native-pair.yaml)。32 条实际写出顺序逐项相同，工作进程入场名次仅 25/32 相同。第 605 步同为 7,176 行但新成员不同，提示首位置 18/32 归约变化，整条输出仅 5/32 全等。两次均无候选，不能计入插件收益。停止客户端调参。32K 继续保留 S109 融合注意力首差，64K 分别检查入场、实际同批上下文、分块起点、归约与输出。两档以整段净时间与无损判定选路。

[S109–115 原生注意力与排批](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER109.md)及[回执](../../experiments/exp-20261223-tokenweave-fia-path-and-ready.yaml)。32K 同批 16,384 个输出全等，20 号请求最后 18 位状态仍异。第 822 步第 3 层原生 FIA 在物理卡 4 的第 22、23 行产生差异，重算能复现差异传入四秩 GDN 输入。保留原始 FIA 返回后下游链复算全等。停止限核、单独请求 PyTorch 确定性和 896 行查询分段。64K 继续核对新客户端两次独立原生的首批、投影、状态与实收输出。32K 不用重复投票或参考值选路，性能以混合四层周期最慢秩净时间为准。

[S102–108 混合批与自由入场](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER102.md)及[回执](../../experiments/exp-20261223-tokenweave-mixed-ssm-and-arrival.yaml)。32K 同批主测 16,384 个输出全等，状态仍有差异。混合批 213,312 个可观察的跨步选中行全等，192 个缺证。三份候选第 822 步第 4 层已经分开。64K 两次原生也只有 4/32 整条全等。停止 GateUp 分列和套接字分块。数值定位取自然非齐长批第 3 层注意力真实输入、返回和第 4 层接收。性能实验保留三片和 BA 原序，混合批每四层仍需省 9.778 和 9.728 毫秒。

[S97–101 逐头接管与混合批归约](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER97.md)及[回执](../../experiments/exp-20261223-tokenweave-heads-and-zones.yaml)。32K 四秩共 512 次逐头接管，主测 16,384 个输出与同批原生一致。第 579 步 SSM 已有差异，20 号请求末 18 位隐藏态和 logits 与两份原生均不同。分区归约整段逐位通过，墙钟 0/48。暂停逐头扩面和逐链恢复残差。混合 SSM 按活动行、采纳和下一读复核。64K 单独查第 569 步入场。保持三片和 BA 原序。即使尾段追平近邻，混合批每四层仍需省 9.778 和 9.728 毫秒。

[S90–96 五方状态、ALT 和 FLUX](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER90.md)及[回执](../../experiments/exp-20261223-tokenweave-axis-flux-and-five-runs.yaml)。第 805、807、812 步只有 A60 的对应状态不同。第 822 步开始有持续差异，20 号请求末 18 位的隐藏态和 logits 在五份记录中各不相同。保留三片、BA 原序和外部 QK 归一化，停止转置 NZ、两种聚合融合和 910B4 当前 FLA prepare 尝试。下一项量化含单行解码的非 FLA 整层开销与混合主计算的组合预算，按 S72、S91 和 S71 分开处理两档自由调度。

[S86–89 双通信组、混合预填充顺序和 FIA v2](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER88.md)及[回执](../../experiments/exp-20261223-tokenweave-lanes-and-fia-v2.yaml)。FIA v2 在四秩均偏离原始输出。额外通信组加提前 GateUp 通过 2,272 项逐位检查，但墙钟只赢 1/48 对，组初始化后每卡空闲显存少 74 MiB。在保留六次归约和片序的 42 种主流交错中，另 40 种均未通过四帧时序筛选。停止这组排列。按 S73 预算查 MLP 和 Attention/GDN 主计算，保留原始 BA 与 S79、S71 两类分歧。

[S82–85 注意力稳定性与 CODA](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER84.md)及[回执](../../experiments/exp-20261223-tokenweave-heads-and-coda.yaml)。同帧原生 55/34,816 次输出有差异，单头 0/34,816 但耗时约六倍。折叠六种都偏离。CODA 三种融合输出不符且慢。32K 四帧 29,324 行无可复用的 MLP 输入。停掉以上变体，保留三片、原始 BA 与完整几何。按 S73 预算只筛选可改变整模准入或净收益结论的完整混合段方案。保留 S79 和 S71 两类独立分歧。

[S81 三片与四片](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER81.md)及[回执](../../experiments/exp-20261223-tokenweave-four-piece.yaml)。S38 同权重布局下，四片通过 2,272 项逐位检查，但四帧 48 对双时钟全慢。保留三片。停止仅调整切片数。下一轮按 S73 同一四层周期核对投影、通信与 Attention/GDN 联合收益。先保留原始 BA 顺序和完整形状，另查 S79 状态与 64K 请求集合首差。

[S78–80 解码尾段与混合预填充](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER80.md)及[回执](../../experiments/exp-20261223-tokenweave-tail-replay.yaml)。32K 观察器下输出 32/32 相同，第 805 步第 46 层 SSM 先异。单卡回放 3,840 项对齐，单行省约 296 微秒，混合 96 次均慢。停止混合 FLA 独立回放。按 S38 相同常驻权重，比较 TokenWeave 三片与四片完整投影及通信，先检查真帧逐项和最慢秩时钟。

[S75–77 注意力与通信](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER77.md)及[回执](../../experiments/exp-20261222-tokenweave-fia-and-sum.yaml)。四卡同帧回放，原生 33/34,816 次与采集值不同，限核后 39/34,816 次。四种补齐共 1,088/1,088 次不同。HTTP 发送绑核未固定到达顺序。Q32 四帧拆分 SUM 与 AddNorm 的独立估算增量均为零。停止补行、限核、发包绑核和单独拆流。优先找能在原始 BA 行序和完整注意力形状下，同时降低核心计算及通信或解码开销的新机制。保留两档自由调度检查。

[S71 常驻实测](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER71.md)、[S72 等容量对照](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER72.md)、[S73 整段预算](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER73.md)。64K 第 569 步请求集合先变，5/32 完全一致。保留观察器源码不一致的拒绝与离线复核。32K 等容量对照 849 步，输出 32/32 全等，有效页表相同，物理卡 4 第 11 层两行 FIA 仍异。停止块数扫描。只在影响准入时查 FIA 执行依赖，性能按 S73 联合筛选，停止单独改拼接与外围搬运。

[S70 混合预填充预算](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER70.md)与[复算回执](../../experiments/exp-20261222-tokenweave-joint-budget.yaml)。保留双流与原通信耗时时，32K 每四层只优化投影和激活至多可省 12.222 ms，仍需 16.436 ms。64K 需 10.136 ms，S71 已用当前常驻版本复核，S73 已联合评估投影、跨卡通信及 Attention/GDN 整段。无新增性能或精度计分。

本表保留该工作区已知的长期目标、未完成事项和已关闭分支。状态取自 2026-12-20 本轮现场与历史回执。进入新会话先核对 [交接](HANDOFF.md) 和最新回执，运行中标记须与同一作业的进程、启动标识或调度记录相符。台账不授予设备使用权。

| ID | 任务 | 状态 | 最新证据或暂停原因 | 下一步和恢复条件 |
|---|---|---|---|---|
| TARGET | 两档整模加速与任务精度 | 0.2.0 已正式交付，两档性能与任务精度达标 | [现行目标](INFERENCE_GOAL.md) · [交付与复核](../../../projects/qwen36-paper-portfolio/reports/Q38_WEAVE_020_RELEASE.md) · [历史单轮记录](../../INFERENCE_HISTORY_20261223.md) | 两档最终目标为三轮正式配对整模输出吞吐增益中位数各 ≥10%，且各档各任务精度相对损失 <1%。保留全部原判。只用同一 wheel 的证据。 |
| Q32 | 32K 输入、512 输出、BS32 | 0.2.0 正式 3/3，中位 +11.57% | [三轮](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER206.md) · [全量](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER227.md) | 任务精度达标，MMLU 相对损失 0.26339%，原对变未判 5 条，自由全等 71/96。保留差异。 |
| Q64 | 64K 输入、512 输出、BS32 | 0.2.0 正式 3/3，中位 +15.50% | [三轮](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER206.md) · [全量](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER227.md) · [0.2.1 单列](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER254.md) | 任务精度达标，MMLU 相对损失 −0.08787%，原对变未判 2 条，自由全等 14/96。保留差异。 |
| H-LONG | HYPIC 自动前缀长回答 | 八路固定成员通过 | [自然到达复核](../../../projects/hypic-paper-ascend-20261209/reports/HYPIC_FREE_030.md) 在线分离预填充及放行后重排行，两轮跨服务 15912/15912，A/A、B/B 各 8/8 | 双臂都改了执行条件。尚须验证不同成员、错峰及部署栈，保留无改动 A 对照 |
| H-WHEEL | 独立安装和多前缀 | 试验版 | [安装与约束](../../../projects/hypic-paper-ascend-20261209/HYPIC_AUTO_QUICKSTART.md) dev4 保留显式原生切块设置 | 独立 wheel 不安装诊断调度器，尚须处理部署基线 MTP1 与 APC 共存 |
| H-PAPER | 论文与参考报告复现 | 部分完成 | [共享前缀三轮](../../../projects/hypic-paper-ascend-20261209/reports/HYPIC_AUTOMATIC_PREFIX_030.md) 热前缀 +38.06%，完整序列 45/120 | 单独保留跨位置、非连续片段和边界修复问题，不能拿热前缀的吞吐代表完整论文或无损 |
| H-DEPLOY | HYPIC 原生 MTP1 与 APC 对照 | 有序通过，自由未过 | [混合批实测](../../../projects/qwen36-paper-portfolio/tools/mixed_q38_20261218/README.md) 同时放行计量仅 20/32 全等，首差 12 条均在纯解码且槽位变化。与有序组相同的 7 次 BA 整帧回退 | Q32 前缀外无跨样本 32-token 连续重复。保留自由调度问题，只在可复用工作量或新因果证据充分时重开 |
| MIXED | 混合批 Attention 与 GDN | 组件通过，整模未过 | [工程对照](../../../projects/qwen36-paper-portfolio/tools/mixed_q38_20261218/README.md) FIA v2 顺序反转，停止。GDN 固定布局局部耗时降低 10.19%，单独有序 34/34，同时放行计量 21/32，吞吐单轮 +1.11% | [叠加两片 ALT](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/MIXED21.md) 15,552 次逐位通过，跨服务计时 21/32，较 ALT 单轮低 0.30%，暂停扩大。[VTC 混合输出](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/INVARIANCE22.md)首版未命中，修订后 13,440 次全部通过，自由核验 20/32，单加直写 +9.21%，叠加直传 +9.76%。64K 组合 +11.01%，第 302 步新增 18+896 行，原判保留。25 种验证布局的保护模块已绑定，[本轮复核](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER23.md)未覆盖直写为零。32K 连续拆分未带来净收益。同分块异排位的 16 个首层 O 输入差异已向上游追踪。[首层分段干预](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER24.md)发现 GDN 改序的 24 次 BA 重建均失败。普通层四帧通过。HyperParallel 四帧局部提速，峰值多 12.28–14.44 MiB，未过预设门槛。[XY-Serve](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/smooth25.md)三臂 3,408 项通过，最优局部节省 0.089–0.137 ms。直接写回有 67,233 个不等元素，拒绝。单卡连续拼接 48 对局部计时更快。[连续写出与采样分差](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER26.md)中四卡整段两次核对通过。C 在相同 4 帧上的墙钟胜对数为 45/48 和 48/48，峰值持平。逐片复制四帧全慢，延迟第三片归约转移开销且裸段净负，都淘汰。新 C 在 32K、64K 单轮比父版高 0.72%、1.95%，尚无因果归因。[自由调度双向核查](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER27.md)中，首片缩小 384 行四帧快 0.081–0.104 ms，未过 0.261 ms。缩小 768/1152 行与合并 GateUp 均未过双钟和峰值门槛，保留 C。[GateUp 通信实验](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER28.md)强制等待 0/48，权重转置 43/48 但节省不足，保留重叠。第三片延后提交净省不足。NZ 初筛四帧通过，2,272 项逐位核对，墙钟省 0.378–0.418 ms。独立留出四帧各 12/12，整段省 0.349–0.367 ms。形状复核 3,888 项通过。 |
| HA-NPU | GDN 布局动态规划 | §6 局部验证 | [布局规划](../../../projects/qwen36-paper-portfolio/tools/ha_npu_20261218/README.md) 37 个留出样本比固定布局慢 2.33% | 只按留出和固定布局对照判断增量，未实现完整片上融合 |
| TW | TokenWeave 双流流水 | 轻量版单轮 +3.46% 和 +3.70%，叠加 ALT 后 +5.17% 和 +5.87% | [双流与行排位实验](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/MEMORY.md) 降低预留和投影峰值，原生同一行跨区移动也会在 all-reduce 出现位差 | [ALT](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/ALT.md) 实跑 62 条内部残差连接。[三片、掩码与自由调度](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/MIXED21.md) 32K 预填充省 1.52 秒，纯解码多用 1.41 秒。原生返回首差的分差漂移提前至前 3 个 token，查预填充末尾。64K 三片较两片混合步合计少 7.79 秒。零命中自由首差 request-23，另两条首发 logits 相同但解码分歧。strict 原位不等，保留 true。原生四秩 BF16 归约树在 31 组留存排位预测全同，新增 7,312 行反例，K=64 公式在四个新宽度 8/8 通过。[本轮复核](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER23.md)两次原生换序同样出现 29 处归约首变和 288 处上游位差。真实候选的 345 个切分采样均保留分区签名。扩大前两片仅 1/4 形状符合下一轮留出条件，维持原切点。[省去残差拼接](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/INVARIANCE22.md)四帧 48/48 对更快，32K 整模比三片少 2.87 秒，纯解码波动占 1.59 秒。合并 Q、跨流恢复、权重预取未提速。另查[可叠加项](../../../projects/qwen36-paper-portfolio/TOKENWEAVE_COMPLEMENTS.md)。[首层分段干预](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER24.md)固定物理高度 8064 时仍有 27/176 个跨排位 BA 不等，分别复现两侧仅 24/176。[连续状态与同序复验](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER25.md)固定总高仍在物理行 2,688 发生切换。检查合成归约分区和原生布局的冲突。[连续写出与采样分差](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER26.md)保留 BA 原行序。原生同布局与自由调度分开，同序 26 号第 479 位出现隐态首差，第 19 层 O 输入差异未稳定复现，不能归因。自由阶段聚焦 32K 20 号与 64K 13 号。[自由调度双向核查](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER27.md)中，32K 20 号第 280 位候选替代序列由新原生自由观测完整复现，两边所选 token 均为本侧原始最高分。64K 13 号首层 BA 干预只改排位复现 400 个不同字。保留 C 和 BA 原始行序。 |
| SPC | Sparse Prefix Caching 多深度选点 | 已完成离线筛选 | [既有离线回放](../../../projects/sparse-prefix-ascend/ALIGNED_030.md) 依赖顺序。[目标输入核算](../../../projects/sparse-prefix-ascend/APC_HEADROOM_030.md) Q32 上在原生 APC 后最多多省 1.54% 预填充行 | 不单独启动此配置三轮测速。保留真实多前缀负载的选点研究 |
| PPAS | P-PAS 压力下的预填充预算 | 本参数停止扩测 | [原生图与单插件单轮](../../../projects/qwen36-paper-portfolio/tools/q38_monthly_20261218/README.md) 在原生 MTP1 与 APC 上，吞吐 132.28 → 129.21，计量 25/32 完全一致 | 混合批从 70 增至 117 步，未减少总输入行。改测混合步实际成本，保持原生图 A |
| BOLE | BOLE 递推替代与动态调度 | 待恢复 | [接管和失败记录](../../workstreams/qwen36-damp-ascend-20261006/YYP_REPLAY_20261213.md) 曾有数值拒绝与部分接管 | 新实现先查同输入下真实替代比例、连续状态和设备耗时。保持原门槛，混合预填充走原生，复用已证实的 A |
| DELTA | DeltaLog 独立数值路径 | 等待新实现 | [N16 下界](../../workstreams/qwen36-damp-ascend-20261006/YYP_REPLAY_20261213.md) 0.00307437 超过 0.00303 | 仅在累积或状态实现有实质变化后比较第一处分歧。保持原返回类型和参考判据 |
| BD | BOLE 与 DeltaLog 联合接管 | 待恢复 | [逐版本复核](../../workstreams/qwen36-damp-ascend-20261006/YYP_REPLAY_20261213.md) 旧轻量版第 490 个 token 与其他版本失败分列 | 按具体版本定位首个分歧状态，严格版作正对照。通过长程且有增量空间再做配对 |
| GDN | 独立 GDN 图回放 | 已归档 | [独立结果](../../../projects/gdn-layer-replay-ascend-20261217/README.md) 三轮吞吐中位 +10.43%，未达到 15% | 有新的性能假设再恢复，单独记录，不归到 HYPIC |
| CARDS | yyp 资源轮转与跨会话协调 | 持续约束 | [调度入口](../../workstreams/qwen36-damp-ascend-20261006/yyp-device-admission/main_admit.py) 其他会话的算子优化独立负责 | 每次重新核对授权、时间与物理卡 2–5。共享组锁与物理卡锁，TP4 互斥轮转。结束释放，保留外部作业 |
| SKILL | 维护者技能与验证交接 | 持续约束 | [维护者规则](../../../AGENTS.md) 代码、报告和证据路径分开 | 每阶段更新成功和失败经验、当前版本、回执和下一步，验证后推送。原始张量、密钥和私有材料留原机 |
| BOLE-TIMER | 旧 BOLE 窗口到期提醒 | 已取消 | 用户已要求删除，历史卡片曾显示已删除 | 不从旧任务或旧窗口恢复定时器 |

## 接续约定

1. 新目标新增一行。变更只更新关联行，保留上轮失败和已关闭分支。只有明确取消才标取消。遇到插问先答，再接回仍在做的工作。
2. 准备、已排队、运行中、暂停、结束待验收、验收通过分开。只有实时句柄和进程能证明当前在跑。超时先按句柄查终态，不重复提交。
3. 每次阶段切换、提交或接续时检查所有未完成行有没有下一步。可并行的离线工作先开展。暂停原因解除就恢复，资源冲突时说明排队顺序。更新表格后运行 `python3 -B scripts/check-task-ledger.py`。
4. 新写算子时先按用户指定检查 `kernel-target-driven-rsi` 是否可用。不同论文和独立通用优化逐项计量。已有基线只在输入、栈、运行参数、负载、采样与计时口径一致且证据可核时复用。
