# Qwen3.8-27B 论文优化目标

## 跨周接续

用户明确的交付要求为单一独立 monkeypatch wheel。用户安装原版 vLLM 和 vLLM-Ascend 0.30.0 后只需安装该 wheel，在原启动配置的 `VLLM_PLUGINS` 名单中追加 `q38_weave` 即可。两档共用一个入口，随服务配置选档。不得依赖实验仓、额外的源码路径、框架补丁包、旁路服务或诊断扩展。用户安装、启用、四秩实际命中、恢复原生均需可复核。代码、安装说明和验证报告分开保留。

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

## 历史验收标准

2026-12-27 用户再次确认。两档最终目标为三轮正式配对整模输出吞吐增益中位数各 ≥10% 且精度无损。10% 同时是单档精度启动线。仅用户明确修订时改变终验。旧会话、定时任务和历史复核中的门槛不能覆盖现行目标。

2026-12-23 用户修订最终验收目标。Q32 和 Q64 分别要求三轮正式 A/B 配对整模输出吞吐增益中位数 ≥10%，且精度无损。两档独立判定，全部通过才完成。单档整模实测达到 10% 即可启动该部署的任务精度评测。单轮达线不计作三轮通过，数值、状态与无损要求保持不变。旧记录中的 30% 终验、15% 精度启动线和时间差仅供历史复核。本次不延长设备授权。

## 2026-12-23 本周目标复核

[历史双档 10% 无损验收](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER149.md)和[回执](../../experiments/exp-20261223-tokenweave-ten-percent.yaml)。2026-12-23 用户修订，两档各三轮正式配对吞吐增益中位数 ≥10%，且精度无损。精度启动线同为 10%。下方各阶段旧目标和当时时间差只作历史记录。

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

[S193 双档 MMLU 068 与 64K 自由排批](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER193.md)和[回执](../../experiments/exp-20261225-tokenweave-mmlu-068-burst.yaml)。统一版各 6,528 题，32K 与 64K 分别 106、415 条 ID 变化。新增 64K 诊断的 128 题均与 A 一致，收包逻辑未证实触发，不作无损验收。

[S192 排批对照与 MMLU 062](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER192.md)和[回执](../../experiments/exp-20261225-tokenweave-mmlu-062-admission.yaml)。统一版至 062 每档 5,760 题，冻结总分未降，末行诊断有 1、2 题明确原对变错。自由无损未通过。

[S191 64K 原生重现 28 条变化](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER191.md)和[回执](../../experiments/exp-20261224-tokenweave-q64-controlled-mmlu.yaml)。使用相同预填充步骤和 KV 池，原生独立生成的 128 题全部逐 token 等于 B，包括 3206 末行错误。保留自由 A/B 和原判分，无损仍待验。

[S190 第二步排批与末行退化](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER190.md)和[回执](../../experiments/exp-20261224-tokenweave-mmlu-026-second-step.yaml)。第 026 组 32K、64K 分别 368、356 题逐 token 全等，分母均为 384。末行诊断 3260、3206 各有一道明确原对变错，冻结首行同分不能证明无损。

[S189 逐批检查相同形状下的分歧](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER189.md)和[回执](../../experiments/exp-20261224-tokenweave-sealed-cohorts.yaml)。已有 46 包匹配，1,472 次对照逐 token 全等，另 2 包变化 52 条。相同聚合形状不能证明实际行序或状态。

[S188 第 023 组先核排批再复查回答](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER188.md)和[回执](../../experiments/exp-20261224-tokenweave-mmlu-023-shape-first.yaml)。共同的聚合形状重现 32K 原生回答。64K 与本档原生仍有 24 条差异。

[S187 全目录核对与第 023 组原生对照](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER187.md)和[回执](../../experiments/exp-20261224-tokenweave-catalog-paired-prefix.yaml)。023 两档原生在第 6 包已有 24 条不同。按同档对照验收，先查是否同形状仍有分歧。

[S186 MMLU 变化题评分覆盖](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER186.md)和[回执](../../experiments/exp-20261224-tokenweave-paired-parser-coverage.yaml)。第 020 组 64K 的 28 条变化全部首行未解析。末行 23 条选项相同，2 条双截断，2 条未解析变正确，2504 正确变截断。保留风险。

[S185 预填充分块与第 2504 题](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER185.md)和[回执](../../experiments/exp-20261224-tokenweave-prefill-admission-020-023.yaml)。按输入行序预测 2504 在 B 的 2,507 行步完成预填充。24 条差异并未移动结束步，不能只修四道题。

[S184 交付版 MMLU 020 四组复查](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER184.md)和[回执](../../experiments/exp-20261224-tokenweave-unified-mmlu-020.yaml)。32K 384/384 整条一致，64K 356/384。冻结无原对变错，末行诊断有 1 条因截断失分。保留自由调度缺项。

[S183 统一包计时入口与原生格式复查](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER183.md)和[回执](../../experiments/exp-20261224-tokenweave-unified-paired-entry-native-mmlu.yaml)。0.2.0 三轮配置仅做离线预检。两档 020 原生均有 383/384 题无法按首行解析，诊断不能替代原判。

[S182 64K 受控原生重算](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER182.md)和[回执](../../experiments/exp-20261224-tokenweave-q64-recompute-release.yaml)。两档统一版与受控原生均为 32/32 全等。自由 A/B 仍为 24/32 和 7/32。正式轮次各 0/3。

[S181 统一版 64K 自由长程](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER181.md)和[回执](../../experiments/exp-20261224-tokenweave-q64-release-free.yaml)。271 步投影核对通过。自由对照 7/32 全等，首个 token 即不同的有两条。两档都未取得无损和正式配对结论。

[S180 统一版精度接续](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER180.md)和[回执](../../experiments/exp-20261224-tokenweave-unified-mmlu-continuation.yaml)。旧版 MMLU 前 896 题封存，两档均从第 897 题只跑统一版候选和未覆盖的原生对照。旧版单轮收益不外推至其他部署。

[S179 32K 原生重算](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER179.md)和[回执](../../experiments/exp-20261224-tokenweave-q32-release-recompute.yaml)。原生独立重现全部 8 条差异，B/C 32/32。保留自由 A/B 24/32 和工作进程状态的证据边界。

[S178 交付件代码复核](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER178.md)和[回执](../../experiments/exp-20261224-tokenweave-release-code-audit.yaml)。按两档配置展开后，核心计算定义与旧版相同。复用有效证据，保留未闭合门槛。

[S177 64K 验证时限](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER177.md)和[回执](../../experiments/exp-20261224-tokenweave-q64-verification-clock.yaml)。交付版 64K 长程 18 条完整、14 条超时。保留失败，正式两档 0/3。

[S176 统一版 32K 长程](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER176.md)和[回执](../../experiments/exp-20261224-tokenweave-release-q32-long.yaml)。四秩局部检查通过，自由逐 token 24/32。两档正式仍为 0/3。

[S175 长程交接](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER175.md)和[回执](../../experiments/exp-20261224-tokenweave-long-admission.yaml)。交付版两档只做长程诊断，正式各 0/3。

[S174 统一版 64K 与分组差异](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER174.md)和[回执](../../experiments/exp-20261224-tokenweave-release-split.yaml)。同一交付包的 128 题实机诊断，32K 128/128、64K 90/128 整条 ID 一致。分开保留正式门槛及自由调度失败。

[S173 交付版实机核对](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER173.md)和[回执](../../experiments/exp-20261224-tokenweave-release-quality.yaml)。0.2.0 在 32K 服务 128 题输出与原生一致，任务全量未验。保留两档原有门槛和旧版结果。

[S172 初次批量分歧](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER172.md)和[回执](../../experiments/exp-20261224-tokenweave-wave-admission.yaml)。批量首 128 题两档分别 128 和 107 条全等。64K 的 21 条分歧集中在一批，无 VTC 直写或符合投影门槛的混合步。正式各 0/3。

[S171 单插件双档](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER171.md)和[回执](../../experiments/exp-20261224-tokenweave-unified-plugin.yaml)。0.2.0 在安装栈完成两档入口检查，历史收益不转记。正式仍各 0/3。

[S170 MMLU 批量评测](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER170.md)和[回执](../../experiments/exp-20261224-tokenweave-mmlu-batch.yaml)。批量精度单独从首题配对，冻结判分，原单并发单列。两档正式仍 0/3。

[S169 配对入口的窗口校验](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER169.md)和[回执](../../experiments/exp-20261224-tokenweave-paired-owner-clock.yaml)。离线确认 12 份部署、旧窗口到期和未准入拒绝。保持原始输入与部署，未签发候选证明，两档正式均 0/3。

[S168 恢复判分与续跑](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER168.md)和[回执](../../experiments/exp-20261224-tokenweave-recover-mmlu-scoring.yaml)。32K 和 64K 各完成 384/14,042 题，原生与插件的 147,434 个输出 token 均全等，冻结首行各答对 26 题，355 题未解析。单并发尚未证明混合批无损。

[S167 混合批末行核对](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER167.md)和[回执](../../experiments/exp-20261224-tokenweave-mixed-answer-format.yaml)。四批中双方末行均可解析的 MMLU 请求没有不同选项。S57 背景题 12015 仍有一侧解析失败，冻结得分不变，保留逐 token 分歧。

[S165 双档 MMLU 前 256 题](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER165.md)和[回执](../../experiments/exp-20261224-tokenweave-mmlu-dual-window.yaml)。两档各完成 256/14,042 题，每档原生和插件均答对 6 题，248 题未解析，117,139 个输出 token 全等。末行诊断不计分。两档正式配对仍为 0/3。

[S166 独立插件交付](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER166.md)和[回执](../../experiments/exp-20261224-tokenweave-plugin-distribution.yaml)。用已有 Git 源码重建 32K 和 64K 两份 wheel，整包哈希均与 yyp 实测版本一致。仅归档代码，双档 ≥10% 且无损的正式验证继续沿用 S164。

[S163–164 两档 HumanEval 与续期](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER164.md)和[回执](../../experiments/exp-20261224-tokenweave-humaneval-and-renewal.yaml)。两档 GSM8K 均 1,249/1,319，HumanEval 均 160/164，原生与插件逐题无退化。MMLU 未完成。BS32 自由全等 22/32、5/32，正式各 0/3。两档目标仍为各三轮吞吐增益中位数 ≥10% 且无损。

[S162 双档 GSM8K 全量](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER162.md)和[回执](../../experiments/exp-20261224-tokenweave-q32-gsm8k-complete.yaml)。32K 与 64K 各自原生、插件均答对 1,249/1,319，94.69%，每档 486,489 个输出 token 全等、原对变错 0。单并发未覆盖混合批。历史单轮 +10.55% / +15.60%，BS32 自由全等 22/32、5/32，正式各 0/3。

[S161 精度队列交接](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER161.md)和[回执](../../experiments/exp-20261224-tokenweave-q32-quality-handoff.yaml)。两档各 ≥10% 且无损。只推进交付核验。历史单轮 +10.55% 和 +15.60%，正式各 0/3。32K GSM8K 已配对 1,024 题，64K GSM8K 和 HumanEval 完整配对。MMLU 原计分有大量未解析项，不能以分数相同代替全量无损。

[S160 双档部署预检和精度](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER160.md)和[回执](../../experiments/exp-20261224-tokenweave-paired-preflight.yaml)。32K GSM8K 两组 968/1,024，64K MMLU 冻结首行 6/256、末行诊断 214/256，输出均全等。全量未完成，旧 eager 记录不可用作解码图证明。当前真实三轮各 0/3，原无损要求保持。

[S159 MMLU 首片与混合批](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER159.md)和[回执](../../experiments/exp-20261224-tokenweave-mmlu-first-pair.yaml)。64K 首批 128 道 MMLU 两组 84,566 个输出 token 全等，冻结首行评分均 0，127 题未解析。末行诊断均 114/128，不计入验收。32K GSM8K 均 847/896。原 10% 无损及逐题门槛保持，正式各 0/3。

[S158 64K HumanEval 全量配对](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER158.md)和[回执](../../experiments/exp-20261224-tokenweave-q64-humaneval-complete.yaml)。两组均 160/164，42,138 个输出 token 全等。64K GSM8K 1,249/1,319，32K GSM8K 727/768，均无原对变错。单并发未触发混合预填充。历史单轮 +10.55% 和 +15.60%，正式仍各 0/3。

[S157 64K 部署 GSM8K 全量完成](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER157.md)和[回执](../../experiments/exp-20261223-tokenweave-q64-gsm8k-complete.yaml)。原生和插件均答对 1,249/1,319，486,489 个输出 token 全等。32K 双方 488/512，均无原对变错。仅为单并发原题长度。两档历史计时复算 +10.55%、+15.60%，正式仍 0/3。

[S156 两档精度与 32K 状态复核](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER156.md)和[回执](../../experiments/exp-20261223-tokenweave-q32-state-quality.yaml)。32K 同序 17,408 个采样位置、434,688 份活动写回摘要全部一致。原始深度标记仍为假，两侧各 136 次变化均有换块证据。两档自由全等仍 22/32、5/32。单轮 +10.55%、+15.60%，正式均 0/3。

[S155 原生重现 64K 全部 27 条分歧](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER155.md)和[回执](../../experiments/exp-20261223-tokenweave-q64-order-result.yaml)。同序同容量原生重算与 64K 计时插件 32/32 全等，942 步几何一致。两档受控输出均 32/32，自由仍 22/32、5/32。单轮 +10.55%、+15.60%，正式均 0/3。

[S153–154 双档精度与状态控制](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER154.md)和[回执](../../experiments/exp-20261223-tokenweave-full-and-state-controls.yaml)。Q32 首片 122/128，Q64 前七片 847/896，均无原对变错。单并发未验证混合路径。两档单轮 +10.55%、+15.60%，正式均 0/3。

[S151–152 双档精度与 Q32 原生独立重算](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER152.md)和[回执](../../experiments/exp-20261223-tokenweave-q32-full-and-native-control.yaml)。Q32 交付版与按首包顺序重算的原生 32/32 逐 token 一致，十条首差全部重现。保留自由 22/32，未证明内部状态。Q64 GSM8K 两组 847/896，无原对变错。正式均 0/3。

[S150 双档候选包与 Q32 精度](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER150.md)和[回执](../../experiments/exp-20261223-tokenweave-wheel-smoke.yaml)。单轮 Q32 +10.55%、Q64 +15.60%，按 10% 计算余量 0.558、19.087 秒，正式均 0/3。Q32 插件实际命中，6 道计分题无原对变错，3 道输出不同。Q64 单并发 GSM8K 两组均 727/768，全量及长程无损未通过终验。

[S148 跨批次首差与第五批](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER148.md)和[回执](../../experiments/exp-20261223-tokenweave-cross-batch-prefix.yaml)。GSM8K 前 640 题两组都是 609 对、234,924 个输出 ID 全等。原生也出现 MMLU 1484 号第 187 步的两种选择，610 步未解释。历史单轮 +10.55% / +15.60%，还需省 16.765 / 41.506 秒，自由全等 22/32、5/32，正式各 0/3。

[S146–147 精度与混合覆盖](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER147.md)及[回执](../../experiments/exp-20261223-tokenweave-serial-and-background-coverage.yaml)。GSM8K 前 512 题双方 488 对、188,527 个输出 ID 全等，单并发未触发混合投影与 VTC。历史单轮 +10.55% / +15.60%，还需省 16.765 / 41.506 秒，自由全等 22/32、5/32。正式每档 0/3。

[S145 评分解析覆盖](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER145.md)和[回执](../../experiments/exp-20261223-tokenweave-parser-coverage.yaml)。GSM8K 前 256 对两臂均 244 对、10 道提取后答错、2 道截断且未解析。14,042 道 MMLU 的合成判分自检不计入精度。两档历史单轮 +10.55% / +15.60%，还需省 16.765 / 41.506 秒，自由全等 22/32、5/32。正式各 0/3。

[S144 GSM8K 累计 256 题](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER144.md)及[回执](../../experiments/exp-20261223-tokenweave-ordered-score-rollup.yaml)。两组均 244/256，93,437 个输出 token 全等，原对变错 0。单并发未覆盖混合预填充。历史 32K、64K 单轮 +10.55% / +15.60%，还需省 16.765 / 41.506 秒，自由全等 22/32、5/32。正式各 0/3。

[S143 GSM8K 首片配对](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER143.md)及[回执](../../experiments/exp-20261223-tokenweave-serial-pair-000.yaml)。64K 部署的单并发首片 122/128 对 122/128，原对变错 0，49,517 个输出 token 全等，未覆盖混合预填充。两档历史单轮 +10.55% / +15.60%，还需省 16.765 / 41.506 秒，自由全等 22/32、5/32。正式各 0/3。

[S142 精度队列与原生前半片](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER142.md)及[回执](../../experiments/exp-20261223-tokenweave-ordered-quality-queue.yaml)。32K、64K 历史单轮 +10.55%、+15.60%，还需省 16.765、41.506 秒，自由全等 22/32、5/32，正式各 0/3。64K 部署进入精度。GSM8K 原生首片前 64 题 62/64，无配对判定。保持原始三任务计分与性能条件。

[S141 全量精度首片](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER141.md)及[回执](../../experiments/exp-20261223-tokenweave-serial-gsm8k-000.yaml)。两档单轮 +10.55% / +15.60%，还需省 16.765 / 41.506 秒，自由全等 22/32、5/32，正式各 0/3。按已过 15% 的 64K 部署推进冻结三任务精度。GSM8K 首片 0–127 已启动，未完成 15,525 题。

[S137–140 混合精度小样本与投影筛选](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER137.md)及[回执](../../experiments/exp-20261223-tokenweave-long-background-and-down.yaml)。32K 和 64K 单轮 +10.55% / +15.60% 的阶段已完成，距 +30% 还要省 16.765 / 41.506 秒，自由计时全等 22/32、5/32。正式均 0/3。64K 部署计分六题与 26 条长背景同批，VTC 四秩直写合计 1,728 次。计分题 5/6 全等，原对变错 0，MMLU 两边 0/2。尚未证明无损。

[S136 双档单轮阶段达标及精度小样本](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER136.md)及[回执](../../experiments/exp-20261223-tokenweave-mixed-quality.yaml)。用户确认两档单轮吞吐超过 10% 即完成这一阶段。32K +10.55%、64K +15.60%，距各自 +30% 仍需省 16.765 / 41.506 秒，正式均 0/3。64K 部署首次在精度小样本命中混合投影，6 题原对变错 0，逐 token 全等 4/6，MMLU 两组均 0/2，VTC 直写 0。原有 15% 精度启动条件、原数值门槛及两档各三轮中位数至少 +30% 且无损的终验不变。

[S135 原生重现九条分歧](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER135.md)及[回执](../../experiments/exp-20261223-tokenweave-native-order-reconstruction.yaml)。32K 一次受控原生重放与 S130 自由 B 的主测 16,384 个输出、329 步汇总批形及 32 条包宽均一致。原始自由 A/B 仍为 23/32，缺 B 的逐请求工作进程状态。没有新增计时和无损结论。两档历史单轮 +10.55% / +15.60%，还需省 16.765 / 41.506 秒，正式各 0/3。

[S130–134 整模停滞核账与三条请求定位](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER130.md)及[回执](../../experiments/exp-20261223-tokenweave-day-and-critical-path.yaml)。历史单轮 +10.55% / +15.60%，还需省 16.765 / 41.506 秒，自由计时全等 22/32、5/32。正式各 0/3，无损未过。窗口内 102 个四卡作业，带观察器诊断用时占 86.56%，无观察器整模计时仅 1 次。新 32K 验证为 23/32，九条首差都早于 v2 回执形状能影响的第 453 位。按原始协议分别报告。原生重复也会分歧，不能从 A/B 失败中扣除 A/A。

[S127–129 非齐长解码与投影复测](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER127.md)及[回执](../../experiments/exp-20261223-tokenweave-ragged-projection.yaml)。32K 非齐长纯解码实际使用 512 次 v2 返回。对 A69、R72 的 16,384 个输出、434,688 项写回和 20 号请求全部 512 个采样位置均一致。原 A60 与候选及两份原生各异 4,131 项状态，仍保留拒绝。两档历史单轮为 +10.55%、+15.60%，还需省 16.765、41.506 秒，自由计时全等 22/32、5/32。正式各 0/3。

[S124–126 混合四层周期与非齐长解码](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER124.md)及[回执](../../experiments/exp-20261223-tokenweave-cycle-fia.yaml)。32K 诊断的主测 16,384 个输出 ID 和混合步 34,816 项活动状态均一致。全程状态异 4,131 项，首差第 805 步。第 822 步第 3、11 层 v2 旁路 64/64 全等，B123 与 B126 在第 16 层分开。无损未过。32K、64K 历史单轮仍为 +10.55%、+15.60%，还需省 16.765、41.506 秒，自由计时全等 22/32、5/32。正式各 0/3。

[S121–123 混合 GDN 与长程状态](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER121.md)及[回执](../../experiments/exp-20261223-tokenweave-head-layout.yaml)。32K 诊断的 16,384 个主测 ID 和 68 个接管步的 34,816 项活动状态摘要全等。全程与原生仍有 4,131 项不同，首差在第 805 步。新旧插件首次在第 822 步第 4 层卷积分开。无损未过。32K、64K 历史单轮仍为 +10.55%、+15.60%，还需省 16.765、41.506 秒，自由计时全等 22/32、5/32。正式各 0/3。

[S117–120 四卡投影和注意力](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER117.md)及[回执](../../experiments/exp-20261223-tokenweave-bands-and-collectives.yaml)。非等宽三片加 GateUp 分列逐位通过，墙钟 48/48 胜出，四帧只有一帧达到双时钟幅度。独立通信组为 0/4。第 11 槽拆分后四秩共 272/272 次偏离，拒绝接入。32K、64K 历史单轮仍为 +10.55%、+15.60%，还需省 16.765、41.506 秒，自由计时全等 22/32、5/32。正式各 0/3。

[S114、S116 两次 64K 原生重复](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER116.md)及[回执](../../experiments/exp-20261223-tokenweave-ready-native-pair.yaml)。32 条实际写出顺序逐项相同，工作进程入场名次仅 25/32 相同。第 605 步同为 7,176 行但新成员不同，提示首位置 18/32 归约变化，整条输出仅 5/32 全等。两次均无候选，不能计入插件收益。32K、64K 历史单轮仍为 +10.55%、+15.60%，还需省 16.765、41.506 秒，自由计时全等 22/32、5/32。正式各 0/3。

[S109–115 原生注意力与排批](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER109.md)及[回执](../../experiments/exp-20261223-tokenweave-fia-path-and-ready.yaml)。32K 同批 16,384 个输出全等，20 号请求最后 18 位状态仍异。第 822 步第 3 层原生 FIA 在物理卡 4 的第 22、23 行产生差异，重算能复现差异传入四秩 GDN 输入。保留原始 FIA 返回后下游链复算全等。32K、64K 历史单轮仍为 +10.55%、+15.60%，还需省 16.765、41.506 秒，自由计时全等 22/32、5/32。正式各 0/3。

[S102–108 混合批与自由入场](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER102.md)及[回执](../../experiments/exp-20261223-tokenweave-mixed-ssm-and-arrival.yaml)。32K 同批主测 16,384 个输出全等，状态仍有差异。混合批 213,312 个可观察的跨步选中行全等，192 个缺证。三份候选第 822 步第 4 层已经分开。64K 两次原生也只有 4/32 整条全等。两档保留历史单轮 +10.55%、+15.60%，还需省 16.765、41.506 秒，自由计时仍为 22/32、5/32。正式均 0/3。

[S97–101 逐头接管与混合批归约](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER97.md)及[回执](../../experiments/exp-20261223-tokenweave-heads-and-zones.yaml)。32K 四秩共 512 次逐头接管，主测 16,384 个输出与同批原生一致。第 579 步 SSM 已有差异，20 号请求末 18 位隐藏态和 logits 与两份原生均不同。分区归约整段逐位通过，墙钟 0/48。保留两档历史单轮 +10.55%、+15.60%，还需省 16.765、41.506 秒，自由计时 22/32、5/32 全等。无损未过，正式各 0/3。

[S90–96 五方状态、ALT 和 FLUX](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER90.md)及[回执](../../experiments/exp-20261223-tokenweave-axis-flux-and-five-runs.yaml)。第 805、807、812 步只有 A60 的对应状态不同。第 822 步开始有持续差异，20 号请求末 18 位的隐藏态和 logits 在五份记录中各不相同。S90、S92、S93 未过筛。该版 FLA 归一化的 prepare 只支持 Ascend 950。两档历史单轮 +10.55%、+15.60%，还需省 16.765、41.506 秒，自由调度 22/32、5/32 全等。无损未过，正式各 0/3。

[S86–89 双通信组、混合预填充顺序和 FIA v2](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER88.md)及[回执](../../experiments/exp-20261223-tokenweave-lanes-and-fia-v2.yaml)。FIA v2 在四秩均偏离原始输出。额外通信组加提前 GateUp 通过 2,272 项逐位检查，但墙钟只赢 1/48 对，组初始化后每卡空闲显存少 74 MiB。保留三片。两档历史单轮 +10.55%、+15.60%，还需省 16.765、41.506 秒，自由调度 22/32、5/32 全等。无损未过，正式各 0/3。

[S82–85 注意力稳定性与 CODA](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER84.md)及[回执](../../experiments/exp-20261223-tokenweave-heads-and-coda.yaml)。同帧原生 55/34,816 次输出有差异，单头 0/34,816 但耗时约六倍。折叠六种都偏离。CODA 三种融合输出不符且慢。32K 四帧 29,324 行无可复用的 MLP 输入。两档最佳历史单轮 +10.55%、+15.60%，还需省 16.765、41.506 秒，自由调度 22/32、5/32 全等。无损未过，正式各 0/3。

[S81 三片与四片](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER81.md)及[回执](../../experiments/exp-20261223-tokenweave-four-piece.yaml)。S38 同权重布局下，四片通过 2,272 项逐位检查，但四帧 48 对双时钟全慢。保留三片。32K 和 64K 历史单轮 +10.55% 和 +15.60%，还需省 16.765 和 41.506 秒。自由调度 22/32、5/32 全等，状态未过，两档正式均 0/3。

[S78–80 解码尾段与混合预填充](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER80.md)及[回执](../../experiments/exp-20261223-tokenweave-tail-replay.yaml)。32K 观察器下输出 32/32 相同，第 805 步第 46 层 SSM 先异。单卡回放 3,840 项对齐，单行省约 296 微秒，混合 96 次均慢。两档自由调度单轮仍为 +10.55% 和 +15.60%，还需省 16.765 和 41.506 秒，自由全等 22/32、5/32。正式均 0/3。

[S75–77 注意力与通信](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER77.md)及[回执](../../experiments/exp-20261222-tokenweave-fia-and-sum.yaml)。四卡同帧回放，原生 33/34,816 次与采集值不同，限核后 39/34,816 次。四种补齐共 1,088/1,088 次不同。HTTP 发送绑核未固定到达顺序。Q32 四帧拆分 SUM 与 AddNorm 的独立估算增量均为零。整模单轮仍为 32K +10.55%、64K +15.60%，还需分别省 16.765 和 41.506 秒。自由调度 22/32、5/32，无损未过，正式各 0/3。

[S71 常驻实测](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER71.md)、[S72 等容量对照](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER72.md)、[S73 整段预算](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER73.md)。64K 第 569 步请求集合先变，5/32 完全一致。保留观察器源码不一致的拒绝与离线复核。32K 等容量对照 849 步，输出 32/32 全等，有效页表相同，物理卡 4 第 11 层两行 FIA 仍异。两档无损未过，正式均 0/3。固定通信依赖时，投影单项两档均无法达标。

[S70 混合预填充预算](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER70.md)与[复算回执](../../experiments/exp-20261222-tokenweave-joint-budget.yaml)。保留双流与原通信耗时时，32K 每四层只优化投影和激活至多可省 12.222 ms，仍需 16.436 ms。64K 需 10.136 ms，S71 已用当前常驻版本复核，S73 已联合评估投影、跨卡通信及 Attention/GDN 整段。无新增性能或精度计分。

在当前会话启用长期目标。仓库继续保留跨会话验收依据。开始、切换路线和阶段收尾都更新这张表，核对最新回执，优先报告整模数据。下表更新至 64K 的 [S38 单轮](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER53.md)，32K 保留[无诊断钩子的单轮历史结果](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER26.md)，仅用于估算差距。[本轮核查与排除项](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER31.md)和[完整混合周期诊断](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER32.md)不计入整模成绩。

| 档位 | A → B 输出 token/s | 单轮增益 | 10% 目标 token/s | 单轮墙钟余量 | 自由调度输出全等 | 三轮正式配对 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32K | 132.2829 → 146.2354 | 10.55% | 145.51 | 0.558 秒 | 22/32 | 0/3 |
| 64K | 37.8175 → 43.7179 | 15.60% | 41.60 | 19.087 秒 | 5/32 | 0/3 |

墙钟余量按 A 的原始秒数除以 1.10 再减 B 的原始秒数计算。显示值经舍入，判定用未舍入的配对增益。两档单轮均已触发精度评测，两档均未证明无损。32K 与 64K 的服务上下文及插件不同，须分别核验。优先解决自由调度差异、长程状态和实际混合批覆盖。保留所有原始拒绝，不能把受控重放计入正式配对。

12 月 22 日再次核对，两档无新正式成绩。32K 同序观察中，16 个混合步的设备区间用时下降 16.06%，两臂 16,384 个输出 ID 相同，20 号末 7 位内部状态不等。若只靠这段填补整轮差距，按 68 步各 15 个周期估算，每周期还需节省 16.44 ms。64K 在 87 个原生局部结果相同的采样位置中，有 31 处归约结果随分区变化。两档都须另验自由放行。

[12 月 22 日四卡复核](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER33.md)。两档成绩与上表相同。全量投影布局虽在 96 对局部计时中都更快，小批数值检查有 520 项不等。替换注意力与修改 GDN 拼接也未过各自门槛。以上三种变体停止进入整模。后续切换论文或实现时，先写清它能消除哪一项数值阻塞，或如何缩短两档整轮时间。

[12 月 22 日归约复核](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER34.md)。两档整模基线、单轮结果与剩余时间未变。64K 32 条首行归约端点已通过四卡复现，27 条原生间差异保留。通信等价替代已通过真帧逐位检查，但四帧计时均未过线。32K 在既有调度时长不变的假设下，仅消除归约与归一化用时约能省 2.09 秒。优先核对 64K 的混合计算预算，按两档可实现的整模净收益决定下一项。

[12 月 22 日 64K 自由调度复核](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER35.md)。两档历史整模成绩保持不变。本次候选增加八个时点的分层时钟，6/32 条输出全等，首步隐藏态仅 1/32 相同。22 号首层 12 个锚点相同但首步隐藏态已不同。优先向前核查预填充。固定其他时长的估算中，归约和归一化用时降为零也只能分别节约 2.09 和 8.21 秒。下一项需实测覆盖投影、注意力与 GDN 的完整混合周期，保留自由调度及第 506 位的失败。

[12 月 22 日整段和长程复核](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER36.md)。两档无新增正式成绩，维持表内原判。64K 按需转换 GateUp 权重的 8 步均慢，停止该方向。32K 第 506 位的私有 Q 与掩码复制均未过逐位门槛。保留 C 与 BA 行序。当时计划覆盖联合路径，按历史命中数估算，仅靠该段追到 30% 时每步还需净省约 246.5 和 183.6 ms。仅在复核历史单轮时运行 `python -B projects/qwen36-paper-portfolio/tools/tokenweave_20261218/goal36.py` 。yyp 加 `--target "$D"` 可对照原始报告。后来的正式配对另计，禁止用旧快照覆盖新证据。

[12 月 22 日选择性权重和同批注意力](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER37.md)。两档整模成绩、差距和正式轮数未变。64K 选择性常驻的 8 个混合步平均节省 27.30 ms，取历史 269 步等幅改善仍缺约 42.03 秒。先验证新部署的全部 173 个改动权重及长程和自由调度，再决定能否计时。32K 保护后第 506–512 位与两个同序原生对照对齐，仍有 6 次原始计算差异。保留失败，勿将单次同序恢复作为无损验收。

[64K 独立重算与整模预算](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER38.md)已启动，现场进展见[整段计时筛选和 64K 现场复核](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER39.md)。选择性常驻的 8 步样本尚不能更新整模成绩。仅提前 Q 交接即使按最乐观的样本推算，32K 和 64K 也只能分别节省约 4.43 和 18.35 秒。两档共 12 个四层周期中，同形跨片时间的独立敏感度均以 MLP 为首。优先看 MLP 与通信共跑的整段实测，不能把时长推演或观测校验计为吞吐。64K 269 步独立重算通过，实测输出仅 5/32 全等。01 与旧验证相同，23 首 token 新分歧。查 paper39、relay38 和 MAIN，先核实放行和首个采样状态，保留失败。

[64K 三臂复核与门控交叉](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER40.md)和[回执](../../experiments/exp-20261222-tokenweave-layer0.yaml)已归档。relay38 已结束，四卡释放。自由 A/B 4/32，同序原生 R/B 32/32、全 1,490 步和 17,408 处采样对齐，原生 A/R 也为 4/32。保留自由失败和 BA 原序，禁止将 R 替换 A。下一步核对 KV 和 GDN 实际状态写入、自由放行稳定性与混合整段开销。

[混合投影与真实缓存](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER41.md)和[回执](../../experiments/exp-20261222-tokenweave-cache-and-joint.yaml)记录两项合并均 0/4 帧达标。

[计算通信重叠与缓存复核](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER43.md)和[回执](../../experiments/exp-20261222-tokenweave-contention-and-replay.yaml)记录串行和预取各 0/48 胜出。64K 首 1,140 步状态一致，随后原生多命中 64,512 行，原判定拒绝，计时未启动。

[自由调度和四卡融合](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER47.md)及[回执](../../experiments/exp-20261222-tokenweave-free-and-fusion.yaml)记录 32K 对称客户端下 32/32 输出相同，request-20 第 495 位起隐藏态及 logits 各 18 处差异。64K 受控重算 22 项通过，容量仍差一块。四卡融合 0/128 逐位通过。旧帧扩样原生偏差 45/34,816，额外返回 LSE 为 0/34,816。

[64K 关闭观测单轮](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER53.md)和[回执](../../experiments/exp-20261222-tokenweave-pool-and-drift.yaml)已复判。S38 自然容量 37.8175 → 43.7179 token/s，+15.60%，TTFT、TPOT、E2E 降低 14.10%、15.91%、14.72%。相对旧 B +2.10%。自由 5/32，正式 0/3，还差 41.506 秒。32K 的 LSE 方案仍有 18 处差异，停用。不要重跑 tw53-m1 或 tw57-q1。[小样本和 32K 长程](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER57.md)与[回执](../../experiments/exp-20261222-tokenweave-smoke-and-q32.yaml)。64K 首个输出在 request-01 分叉，原生之间也有归约后差异。三项小样本原生与候选分别为 GSM8K 2/2、HumanEval 2/2、MMLU 0/2，32 条中 16 条 ID 全等。只覆盖常驻与回退。32K [S58](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER57.md) 完成，68 步投影、70 步 VTC 校验通过，自由仅 19/32。原始服务 0，HTTP 2，覆盖 0，控制器 1。独立复判已完成，四卡释放。[S59–S62](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER59.md)及[回执](../../experiments/exp-20261222-tokenweave-state-and-issue.yaml)记录 20 号第 280 位替代分支也见于原生。S59 对称入场三组 32/32 输出相同，末 18 位隐藏态和 logits 三方各异。S60 原生对原生也在第 495 位起分叉，原始 136 项深度失败已逐项核到块迁移。S61 四卡投影链 47/48 对变快，0/4 帧达到 0.261 ms，停用。[S62–S66](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER63.md)与[回执](../../experiments/exp-20261222-tokenweave-bridge-and-cache.yaml)。S62 复用原生 A，对称主测输出 32/32 相同，但第 495 位状态分歧仍在。S63 发现第 822 步起连续写入差异，跨流提前 BA 四帧均未过筛。[S64 完整复判及 S67–68](../../../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER67.md)与[回执](../../experiments/exp-20261222-tokenweave-row-and-stream.yaml)。两次原生也在第 495 位起漂移。第 822 步四秩第 4 层仅新原生不同，第 12 层各组互异。保留未过判定，优先查第 3、11 层边界，不重复原 A/B。副流限核双钟 48/48 更快，四帧均低于门槛，停止单独推广。两档混合批仍需分别缩短 22.31%、13.70% 才能独力补足缺口。仅提前 O 预算不足，优先核实 MLP、通信及 Attention/GDN 完整周期。保留原门槛，暂无新计时。

近期重点是混合预填充的完整注意力、GDN、投影和归约。保持 BA 原始行序，原生 MTP 校验不能因论文插件额外拆批换序。将已有单点均变慢的 O 投影实现继续保留在实验目录。每阶段自然退出释放卡，现场配额或授权变化时先更新调度记录。

## 上周原始窗口

生效时间为 2026-12-18 13:52 UTC 至 2026-12-20 16:00 UTC，按北京时间本周日 12 月 20 日结束为截止，截止点不含。按用户最新指令将原月度目标缩短为本周，沿用起点、证据与门槛。有效期内新论文筛选、已有路线接续和性能验收均默认读取本页。用户不用重复指定。新指令只覆盖明确改变的字段，更新本页和[台账](TASKS.md)，历史结果按各自旧协议保留。到期复盘两个目标的真实达成度，保留未完成事项。本文不延长设备租约，不启动定时任务。

## 两档分别验收

| ID | 模型 | 每请求输入 token | 每请求固定输出 token | 同时放行数 | 整模输出吞吐增益下限 | 质量要求 |
|---|---|---:|---:|---:|---:|---|
| Q32 | Qwen3.8-27B | 32768 | 512 | 32 | 10% | 各任务精度相对损失 <1% |
| Q64 | Qwen3.8-27B | 65536 | 512 | 32 | 10% | 各任务精度相对损失 <1% |

K 按 1024 计算。每档 32 条请求同时放行，每条固定输出 512 个 token。两档各自对照、各自达标，禁止取两档平均。单轮整模吞吐提升 ≥10% 触发该部署的 GSM8K、HumanEval、MMLU smoke 和 full。两档最终目标为三轮正式配对整模输出吞吐增益中位数各 ≥10%，且各档各任务精度相对损失 <1%。历史论文和热前缀实验不自动计入。

## 每次启动和交接

- 开始工作先读[台账](TASKS.md)与[交接](HANDOFF.md)，执行 `python3 -B scripts/check-task-ledger.py`。输出当前有效目标和两档参数。接任务、换会话、换机或换论文时继续未完成项目。先核对主机、授权、实时卡况、容量与既有证据，不因新增问题中止其它工作。
- 长期以两档整模结果和精度为准。中期先用端到端时间分解筛掉上限不足的单点改动。固定有效输出量时，吞吐提升 10% 要求墙钟时间至少缩短 9.09%。可叠加的改动按组合实测，不相加各自百分比。短期每次只推进能改变下一步决定的实验。
- 使用 yyp 物理 2–5 时遵守当时有效的共享调度、分阶段释放及外部作业保护规则。新设备和新窗口须核对权限。没有设备时准备代码、校验、输入摘要和容量方案，避免重复原有失败。

## 共同协议

1. 延用已确认的部署基线。Qwen3.8-27B BF16，已安装的 vLLM 和 vLLM-Ascend 0.30.0，原生 MTP1 和已启用的通用优化，包括 APC 和解码图。A 不加载候选。B 只多一个独立算法插件。若候选尚不兼容则记录差距。单独的论文复现、去掉 MTP 或 APC、改变分块或刻意预热的试验单列为诊断。
2. 每档固定相同的模型、分词器、输入顺序和内容、前缀重叠分布、采样、请求释放方式、并行度、内存预算、预热与缓存状态。先过原始数值和长程逐 token 判据。允许同调度原生逐项比对，原生须独立重算。另列自由调度结果，不能以受控回放取代正式计时。没有真实命中或接管时只记旁路。
3. 每档三轮正式 A/B 配对，关闭 profiling 与诊断钩子。32 条请求同时释放，计时从统一放行到最后一条完整结束。每轮输出吞吐为全部有效输出 token 数除以该轮墙钟秒数。任何失败、提前结束或长度不符均不计为有效轮。报告抢占、重算、实际并行和缓存命中。修复期间可复用已核实的同条件 A，不能把一轮复制成三轮。
4. 每轮列出 A、B 吞吐、TTFT、TPOT、E2E、绝对差与相对变化。吞吐增益按 B/A−1，时延改善按 1−B/A。每档以三轮配对吞吐增益的中位数判定，未经四舍五入须达到 0.10。不要用首 token、单算子、纯解码或单轮最好值替代。若没有完整配对，在台账标明缺少的轮次和阻塞。
5. 原数值门槛保持。按[测评规则](../../skills/ascend-benchmark-evidence/SKILL.md#无损与性能分开判定)逐项核对状态与输出。GSM8K、HumanEval、MMLU 先 smoke 后 full，思考关闭，max_tokens=2048，正常 EOS。每档每项单独按冻结评分和完整分母计算相对损失，严格小于 1% 才通过。另列百分点差、原对变错或未判清单、辅助评分和覆盖率。缺项不得判为通过。

## 容量预检与当时状态（2026-12-18）

- 2026-12-18 在 yyp 实读模型配置 SHA-256 为 `191e0af232104ed8b65258cf3fb2b842e288008baca7633c11b82a1ac7203aab`，原生最大长度 262144，权重 55562855904 字节。16 个完整注意力层、4 个 KV 头、维度 256。BF16 K/V 在 TP4 均分后每卡每 token 需 16 KiB，未含其他状态、草稿、页对齐、工作区和模型本身。以下是无前缀复用、全部驻留的估算，不能当作实测或假定 32 路放行都必须同时驻留。
- Q32 每条至少容纳 33280 个 token。32 条全驻留的注意力 KV 每卡约 16.25 GiB。先核对目标栈的可用 KV 与原生共享量、抢占及排队。预检时尚无三轮结果。后续轮次见上方 S337–338。
- Q64 每条至少容纳 66048 个 token，在模型原生上下文范围内。32 条全驻留的注意力 KV 每卡约 32.25 GiB，超过单张 910B4 的 32 GiB。先用实际输入测共享与调度成本，必要时两组共同采用经验证无损的内存方案。保持 32 路同时放行，记录实际排队、抢占与峰值驻留数。预检时尚无三轮结果。后续轮次见上方 S337–338。
- [此前的长程诊断](../../../projects/hypic-paper-ascend-20261209/reports/HYPIC_LONG_DIAG_030.md) 的服务上限为 40960，未开原生 APC 和 MTP1。两档都须重新按实际需要配置，禁止以改小输入、输出或并发填补容量缺口。

## 首次取舍的计算依据（历史 30% 版本，不用于当前验收）

[32K 历史原生 A1](../../../projects/hypic-paper-ascend-20261209/reports/HYPIC_BS32_ORDER_AND_BUDGET.md) 单轮墙钟 152.492 秒。只用于估算方向。在有效输出量相同的前提下，提速 30% 要求墙钟上限约为 117.302 秒，净省约 35.19 秒。若其它时间不变，只改满批 64 行解码的 41.752 秒，需要这部分缩短 84.28%。若只改含预填充的 90.982 秒，需要该段缩短 38.68%。优先定位预填充、混合批与调度成本，并检查可叠加的解码改动。新版本必须用自己的 A 重新计算。

以历史 APC 实际跳过的 16128 个 token 为假设，若 32 路的这段 KV 理想共享且只存一份，按 `(32 × 每条总长度 − 31 × 16128) × 16 KiB` 计算，Q32、Q64 的注意力 KV 分别约为每卡 8.62、24.62 GiB。Q64 加上权重后仍超过 32 GiB。该假设不代表新输入有同样的共同前缀，不为达标特制额外重叠。报告两种输入的真实重叠和实际共享。
