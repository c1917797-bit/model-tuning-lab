# 昇腾推理任务台账

[现行双档 10% 无损验收](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER149.md)和[回执](experiments/exp-20261223-tokenweave-ten-percent.yaml)。以最新阶段为准，历史轮次、失败和命令仅供复核。

[S217 同序原生逐条重现 38 条差异](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER217.md)和[回执](experiments/exp-20261227-tokenweave-native-coverage.yaml)。第 071、122 组的控制已闭合，选择分片上的 38 条自由差异均由同序原生重现，保留无损拒绝。优先核实 tw209-serial.TRU5Lrmx，GSM8K 32K 已复核 768 题，64K 已复核 640 题。仅补缺项，不重复控制或 S206 计时。

[S216 原生计算复现第 122 组的全部差异](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER216.md)和[回执](experiments/exp-20261227-tokenweave-native-boundary.yaml)。同序原生完整重现 B 的 19 条、D 的 20 条变化。两个原生对照只改变一个请求的入批步次，另八个请求的输出发生变化，保留自由拒绝。GSM8K 前 512 题两档均逐 token 一致。优先核实 tw209-serial.TRU5Lrmx 和 tw216-native.yQs0VOVt 的第 071 组对照。

[S215 两档失分分片实验收尾](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER215.md)和[回执](experiments/exp-20261227-tokenweave-free-64.yaml)。GSM8K 前 384 条两档原生与插件均正确 366 条，全序列一致。S212 已终止并复核，额外钩子在 64K 两个选定分片全等，32K 仍有失分。保留正式拒绝。优先核实 tw209-serial.TRU5Lrmx 和 tw215-native.mrwEzs3X 的原机终态及控制回执。

[S214 五个 32K 分片自由实验及整段核对](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER214.md)和[回执](experiments/exp-20261227-tokenweave-free-32.yaml)。GSM8K 两档各完成前 256 条独立复核。实验 D 在选出的 1,626 条中将与原生不同的序列从 147 条降至 38 条，保留新增失分，无损仍拒绝。优先核实 S209 及 S212 末组 64K 第 116 组。修正 cross213.py 的第 071 组来源。

[S213 排批跨组反例及 GSM8K 首片](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER213.md)和[回执](experiments/exp-20261227-tokenweave-free-cross.yaml)。两档 GSM8K 各 128 题全等。独立实验 D 在 32K 第 014 组全等，第 122 组仅 70/90，新增第 15478 题失分，拒绝合入。继续核实 S209 及 S212 后三组，见 cross213.py。保留正式计时和无损拒绝。

[S212 双档 HumanEval 与排批诊断](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER212.md)和[回执](experiments/exp-20261226-tokenweave-human-and-idle.yaml)。0.2.0 两档 HumanEval 均与原生同为 160/164，逐 token 全等。GSM8K 继续核实 tw209-serial.TRU5Lrmx。另加实验钩子的第 017 组两档各 384 条全等，核实 tw212-burst.DpDhqtQl 其余五组。保留 S211 全量拒绝和 S206 计时，不将实验收益归入正式包。

[S211 统一版 MMLU 双档全量复判](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER211.md)和[回执](experiments/exp-20261226-tokenweave-mmlu-final.yaml)。两档各 14,042 题完成，S200 和 S202 均已结束。32K 冻结正确 1,139 → 1,136，64K 为 1,138 → 1,139，首行仅约 9.2% 可判。七次原对变未判，自由无损未通过。S209 正在补单并发 HumanEval、GSM8K 的 B，S211 按 MAIN 轮转诊断第 2122 题及全组自由分歧。先核对两队列进程身份、终态和原始证据，勿重跑正式计时。

[S209 与 S210 两档统一版任务精度接续](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER209.md)和[回执](experiments/exp-20261226-tokenweave-serial-fill.yaml)。优先核实 S200 的第 017 组及 S202 的独立全量复判。已复核每档 13,658/14,042，32K 新增第 1731 题原对变未判。S208 三组 858 条同序全部逐 token 一致，自由分歧仍保留。S210 接续复核第 014 组。S209 等待原统一版 MMLU 补测结束，之后只补单并发 HumanEval、GSM8K 的 B，检查原机身份与终态，勿重复启动。

[S208 统一版补测与 64K 三轮原生复核](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER208.md)和[回执](experiments/exp-20261226-tokenweave-order-64.yaml)。S195 原目录已闭合并保留拒绝，优先检查 S200 补测、S202 独立检查和 S208 三组受控验证，勿重启 S195。统一版 32K、64K 分别已复核 13,274、13,146 题，32K 新增第 15468 题原对变未判。两档正式计时已经通过，受控原生复现全部 107 个分歧请求轮次，自由无损未通过。

[S207 自由排批与独立原生复核](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER207.md)和[回执](experiments/exp-20261226-tokenweave-order-32.yaml)。统一版 MMLU 各 13,056/14,042，三条原对变未判仍保留。先检查 S195 尾包、S200 旧题补测及 S202 独立检查，再读 S206、S207 诊断终态。32K 三轮同序原生完整复现 25 个分歧请求轮次，自由 A/B 仍只有 71/96 条全等。双档正式计时已结束，不追加计时。

[S206 双档三轮正式性能通过](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER206.md)和[回执](experiments/exp-20261226-tokenweave-both-formal.yaml)。32K、64K 吞吐增益中位数 +11.57%、+15.50%。保留所有正式轮，不重跑。第 116 组后统一版各 12,672/14,042，32K 第 9134、14719 及 64K 第 14735 题原对变未判。先核对 S195、S200、S205 和 S206 的原机回执，S202 计时已结束，独立复核仍等待全量。

[S205 32K 三轮正式吞吐通过](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER205.md)和[回执](experiments/exp-20261226-tokenweave-q32-r3.yaml)。32K 吞吐增益中位数 +11.57%，64K 两轮 +15.50%、+15.61%。第 113 组后 MMLU 统一版每档 12,288/14,042。第 9134 题仍拒绝。S205 控制器仅在 S202 两档计时结束后按 MAIN 逐段穿插，不重复启动。

[S204 32K 正式第二轮](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER204.md)和[回执](experiments/exp-20261226-tokenweave-q32-r2.yaml)。32K 前两轮 +11.69%、+9.84%，第三轮需达到 10%。64K 第二轮 A 已封存，现有控制器继续。保留第 9134 题拒绝及自由差异。

[S203 首轮正式 A/B](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER203.md)和[回执](experiments/exp-20261226-tokenweave-formal-r1.yaml)。32K +11.69%，64K +15.50%，各 1/3。自由逐条相同 21/32 和 6/32，保留第 9134 题拒绝。第 110 组后统一版各 11,904/14,042。S195、S200、S202 按原队列继续。

[S202 两档三轮正式计时与全量自动复核](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER202.md)和[回执](experiments/exp-20261226-tokenweave-paired-admission.yaml)。先核对 S195、S200、S202 的原机身份与回执。统一版截至第 107 组每档 11,520/14,042，32K 第 9134 题拒绝仍在。按同调度原生逐项重算通过计时准入，两档正式轮转已启动。原生重复、自由 A/B 和受控长程分别判定。禁止重复启动已在运行的队列。

[S201 统一插件两档整模诊断](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER201.md)和[回执](experiments/exp-20261226-tokenweave-measure-pair.yaml)。32K +11.41%、64K +15.08%，各一次对封存 A。自由全等 20/32 和 3/32，受控原生重算均 32/32。三轮正式仍各 0/3。第 101 组后各 11,648/14,042，继续 S195 后接 S200。保留第 9134 题拒绝，避免重复跑原始诊断。

[S199–200 双档端到端交付与全量补齐](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER199.md)和[回执](experiments/exp-20261226-tokenweave-unified-coverage-098.yaml)。yyp 物理 2–5 经 MAIN 轮转，最晚目标机 UTC 2026-12-28 10:24:24 收口。第 098 组后各 11,264/14,042，统一版 10,368。优先核对 S195、S200 和两项统一版自由长程诊断的终态。保留第 9134 题拒绝，旧版前 896 题仅补统一版 B。正式仍各 0/3。

[S198 受控插件 384 题逐 token 全等](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER198.md)和[回执](experiments/exp-20261225-tokenweave-071-controlled-verify.yaml)。原始自由 A/B 21 条、补收诊断 D 的 18 条仍保留。首条立即执行再尽量装满，三包均匹配原 B，不能据此签署无损。按 S194、S195 接续全量 MMLU，保留 9134 拒绝，不重复跑这组。

[S197 原生复测与第 077 组](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER197.md)和[回执](experiments/exp-20261225-tokenweave-native-stability-077.yaml)。两档已配对各 8,576/14,042，含旧版 896。原生同配置复测自身有 16 条变化，完整重现诊断 D 的 14/18 条差异。其余 4 条在 8939 包内。保留所有原始拒绝，优先完成全量 MMLU，S194、S195 按原窗口交接。

[S196 第 071 组独立诊断](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER196.md)和[回执](experiments/exp-20261225-tokenweave-free071-activity.yaml)。32K 分歧从 21 条变为 18 条，实际补收发生在另一包，无损仍拒绝。保留 S194 原队列和 S195 独立续期，不把重复诊断计入覆盖。优先核对后续同形状分歧。

[S195 接续 48 小时](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER195.md)和[回执](experiments/exp-20261225-tokenweave-next-window.yaml)。yyp 物理 2–5 卡依 MAIN 共享轮转。用户将截止时间从北京时间 2026-12-26 17:03:02 续至 2026-12-28 17:03:02。先核对 S194 和 S195 两份身份、终态与缺项。保留第 9134 题拒绝，优先完成 MMLU。

[S194 第 071 组冻结回退](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER194.md)和[回执](experiments/exp-20261225-tokenweave-mmlu-071-first-rejection.yaml)。32K 第 9134 题从答对变为首行未判，第 9242 题反向变化。原始无损判定拒绝。复核 071 后只接续尚缺的 MMLU 题目，核对 tw194-tail.zBLXxjqe 的身份、终态和现有 2–5 卡授权。不得重复启动。

[S193 双档 MMLU 068 与 64K 自由排批](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER193.md)和[回执](experiments/exp-20261225-tokenweave-mmlu-068-burst.yaml)。先核对 071 两档和终态，再接续原 MMLU 队列。S193 已自然释放，不能为取得活动记录重复启动同一轮。先用有入场差异的独立样本检验新增请求数和原本相同请求是否退化。

[S192 排批对照与 MMLU 062](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER192.md)和[回执](experiments/exp-20261225-tokenweave-mmlu-062-admission.yaml)。先核 MAIN 与原控制器。32K 自然容量对照未获准入，返回 75，需确认无 owner 后才可接续。不得重复运行 C32、C64、D64 或复用诊断成绩。

[S191 64K 原生重现 28 条变化](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER191.md)和[回执](experiments/exp-20261224-tokenweave-q64-controlled-mmlu.yaml)。保留 029 全量队列。32K C 尚需单独重算 3260 和 3245。若有同预填充形状异常，优先追踪具体执行差异。受控结果不替换自由评测。

[S190 第二步排批与末行退化](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER190.md)和[回执](experiments/exp-20261224-tokenweave-mmlu-026-second-step.yaml)。保留 026。优先核对第 2、4 包的第二步新请求数和后续行数。首步相同不足以判定排批一致，64K 两包均未直写仍有退化。按原队列接续 029。

[S189 逐批检查相同形状下的分歧](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER189.md)和[回执](experiments/exp-20261224-tokenweave-sealed-cohorts.yaml)。等待第 026 组封存，先看新结果里的 geometry.same、unknown 和评分损失。按同档原生对照，保持现有队列。

[S188 第 023 组先核排批再复查回答](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER188.md)和[回执](experiments/exp-20261224-tokenweave-mmlu-023-shape-first.yaml)。统一版 32K 为 768/768、64K 为 716/768 题逐 token 相同。保留第 2504 题风险，继续查同形状差异。

[S187 全目录核对与第 023 组原生对照](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER187.md)和[回执](experiments/exp-20261224-tokenweave-catalog-paired-prefix.yaml)。全目录 439 包输入一致。只统计连续封存配对，按版本分列。照现有轮转节奏有超时风险。

[S186 MMLU 变化题评分覆盖](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER186.md)和[回执](experiments/exp-20261224-tokenweave-paired-parser-coverage.yaml)。按已封存的组运行 pair186.py，先确认原对变错及截断，冻结与诊断成绩分列。新旧版本分别统计。

[S185 预填充分块与第 2504 题](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER185.md)和[回执](experiments/exp-20261224-tokenweave-prefill-admission-020-023.yaml)。023 的 32K A 冻结 13/384，未解析 364，未计入配对。核对 64K A 及两档 B 的入场、形状和逐题变化。

[S184 交付版 MMLU 020 四组复查](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER184.md)和[回执](experiments/exp-20261224-tokenweave-unified-mmlu-020.yaml)。保留 0.1 前 896 题及 0.2.0 的 384 题独立归属，继续同档 023。累计覆盖每档 1,280/14,042，不能作同一版本全量。

[S183 统一包计时入口与原生格式复查](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER183.md)和[回执](experiments/exp-20261224-tokenweave-unified-paired-entry-native-mmlu.yaml)。两档原生 020 答案已有 28 条不同，全部在第 4 批。保留各自 A。先做同档 A/B 配对，不以跨档差异抵消原对变错。

[S182 64K 受控原生重算](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER182.md)和[回执](experiments/exp-20261224-tokenweave-q64-recompute-release.yaml)。同输入与容量控制可重现 64K 的全部 25 条差异。复用有效回执，不再重复 A/B/C 诊断。完成 020 两档配对并复查评分缺失。

[S181 统一版 64K 自由长程](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER181.md)和[回执](experiments/exp-20261224-tokenweave-q64-release-free.yaml)。核对 25 条差异能否在原生重现，尤其是 request-08 和 request-23。不要把 924 块和 892 块混作同一容量，不得把受控结果当作自由通过。

[S180 统一版精度接续](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER180.md)和[回执](experiments/exp-20261224-tokenweave-unified-mmlu-continuation.yaml)。先核对 64K 长程终态和 020 双档 A/B，保留分版本分母，不重复旧版。未完成正式三轮或无损验收。

[S179 32K 原生重算](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER179.md)和[回执](experiments/exp-20261224-tokenweave-q32-release-recompute.yaml)。先查 64K 第 017 组及 tw174-check.GVFrpp0E，已闭合 32K 不重复生成。

[S178 交付件代码复核](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER178.md)和[回执](experiments/exp-20261224-tokenweave-release-code-audit.yaml)。复核 S170 第 017 组及 S177 两条作业，分别记录实测版本。

[S177 64K 验证时限](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER177.md)和[回执](experiments/exp-20261224-tokenweave-q64-verification-clock.yaml)。复核 tw176-control.kg8vZY0o/32.log、tw174-check.GVFrpp0E/64.log 及启动标识，按新目录验收。

[S176 统一版 32K 长程](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER176.md)和[回执](experiments/exp-20261224-tokenweave-release-q32-long.yaml)。先查 64K 的 retry64.log 和 tw176-control.rr9pvPQm 的 32.log、进程及作业目录，按同一组输出核对。

[S175 长程交接](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER175.md)和[回执](experiments/exp-20261224-tokenweave-long-admission.yaml)。按原作业回读四秩、状态及完整输出。先确认是否已有模型目录，避免超时后重复启动。

[S174 统一版 64K 与分组差异](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER174.md)和[回执](experiments/exp-20261224-tokenweave-release-split.yaml)。重读两档独立长程验证及逐 token 首差，单列 014 组的末行诊断损失。冻结协议未改，正式均 0/3。

[S173 交付版实机核对](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER173.md)和[回执](experiments/exp-20261224-tokenweave-release-quality.yaml)。分别复核统一版 64K 与旧版 014 批，禁止跨包拼接。两档正式仍 0/3。

[S172 初次批量分歧](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER172.md)和[回执](experiments/exp-20261224-tokenweave-wave-admission.yaml)。先按实际预填充形状和混合步接管情况核对第 014 组输出。冻结评分首批 127 条未解析，诊断不可顶替。保留正式无损要求。

[S171 单插件双档](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER171.md)和[回执](experiments/exp-20261224-tokenweave-unified-plugin.yaml)。用户入口见 [安装目录](../projects/qwen36-paper-portfolio/plugin/q38_weave/README.md)，测试和报告单列。按 S170 先查精度控制器。

[S170 MMLU 批量评测](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER170.md)和[回执](experiments/exp-20261224-tokenweave-mmlu-batch.yaml)。全量输入及分组重解码已核验。等待首轮真实批量结果，原单并发保留。

[S169 配对入口的窗口校验](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER169.md)和[回执](experiments/exp-20261224-tokenweave-paired-owner-clock.yaml)。原精度作业不重启。独立证明、长程和自由调度问题仍待解决。当前窗口用于精度续跑，预检不代表正式调度或计时。

[S168 恢复判分与续跑](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER168.md)和[回执](experiments/exp-20261224-tokenweave-recover-mmlu-scoring.yaml)。续期第 015 批已有两个有效配对。下一批 016。分开核对两档，沿用 S165 连续复核。64K 只在评分进程初始化一次，token 数来自传输记录并用每题长度复查。

[S167 混合批末行核对](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER167.md)和[回执](experiments/exp-20261224-tokenweave-mixed-answer-format.yaml)。背景样本不并入正式分母。两档继续第 015 批，严禁以字母相同替代逐 token 无损。

[S165 双档 MMLU 前 256 题](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER165.md)和[回执](experiments/exp-20261224-tokenweave-mmlu-dual-window.yaml)。两档继续第 015 片，各剩 13,786 题。保留冻结首行评分，末行结果独立列示。单并发无混合预填充命中，不能认定 BS32 无损。

[S166 独立插件交付](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER166.md)和[回执](experiments/exp-20261224-tokenweave-plugin-distribution.yaml)。只需按档位选择对应包，避免混装。继续 S164 的 MMLU 和后续交付验证，归档不改变原始结果和审批窗口。

[S163–164 两档 HumanEval 与续期](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER164.md)和[回执](experiments/exp-20261224-tokenweave-humaneval-and-renewal.yaml)。新窗口 2026-12-24 09:03:02 至 12-26 09:03:02 UTC，yyp 2–5 卡依旧 MAIN 共享轮转。先查身份与 terminal/failure，再看首个实际 owner。32K 下一片 014 或 015 取决于真实回执，64K 为 015。不得重复启动。

[S162 双档 GSM8K 全量](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER162.md)和[回执](experiments/exp-20261224-tokenweave-q32-gsm8k-complete.yaml)。继续核对 32K HumanEval 第 011、012 片及有余量的 MMLU，不重跑已通过的 GSM8K。原评分不变，保留 64K MMLU 第 015 片断点。三轮启动和评分入口已接好，待独立无损证据与实际 MAIN 联调。

[S161 精度队列交接](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER161.md)和[回执](experiments/exp-20261224-tokenweave-q32-quality-handoff.yaml)。只核验当前精度与交付。核对 32K 008–010 配对，核实 S158 结束后是否已按 MAIN 接续 011–012 HumanEval 和有余量的 013–014 MMLU。前序异常或超时先查已运行的组，禁止重复提交。冻结逐题判分和多轮要求不改。

[S160 双档部署预检和精度](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER160.md)和[回执](experiments/exp-20261224-tokenweave-paired-preflight.yaml)。沿用 MAIN 检查 32K 第 8–10 片。下一轮授权后确认 64K 第 15 片及 32K 其余任务断点。维持冻结计分。真实长程和逐题精度通过后方可接入正式三轮采集，不以旧诊断充数。

[S159 MMLU 首片与混合批](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER159.md)和[回执](experiments/exp-20261224-tokenweave-mmlu-first-pair.yaml)。继续按 MAIN 核查 32K GSM8K 第 7 片与 64K MMLU 第 14 片。冻结评分、自由调度差异、长程与三轮正式仍分开核验。32K 8003 号首差也在无直写的 64K 短题组出现，勿据此放行。

[S158 64K HumanEval 全量配对](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER158.md)和[回执](experiments/exp-20261224-tokenweave-q64-humaneval-complete.yaml)。继续 32K GSM8K 第 6 片及 64K MMLU 第 13 片。检查新队列终态，不能把旧 failure.json 当成新失败。单列混合批与自由调度差异。未完成的任务精度、逐 token 和各三轮正式配对仍须核验。

[S157 64K 部署 GSM8K 全量完成](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER157.md)和[回执](experiments/exp-20261223-tokenweave-q64-gsm8k-complete.yaml)。检查 64K HumanEval 的 128、36 题两片独立隔离判分，32K 继续从题号 512 配对。保留 S154 原判和换块复核、自由调度分歧及两档 0/3。按原窗口执行，未完留存断点。

[S156 两档精度与 32K 状态复核](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER156.md)和[回执](experiments/exp-20261223-tokenweave-q32-state-quality.yaml)。接续现有精度队列，核验 32K 第三片和 64K 第十片。按原门槛分别核对自由调度和同序结果。保留 S154 原判与 S62 换块复核，不为原生同样的重置重跑。正式三轮与无损均未完成。

[S155 原生重现 64K 全部 27 条分歧](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER155.md)和[回执](experiments/exp-20261223-tokenweave-q64-order-result.yaml)。保留两档精度队列，核验 32K 第二片及 64K 第九片。检查 tw154-state.TZ3lGMOJ（2458742 / 709756641）两组状态和缓存写回，查原终态后再行动。受控结果不替换自由调度结果，继续按双档 10% 无损交付。

[S153–154 双档精度与状态控制](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER154.md)和[回执](experiments/exp-20261223-tokenweave-full-and-state-controls.yaml)。继续两档全量精度并查 Q64 第八片。按次序核验 S153 的 27 条分歧及 S154 的长程采样、缓存写回。未取得实际配对前不得计作无损或正式通过。

[S151–152 双档精度与 Q32 原生独立重算](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER152.md)和[回执](experiments/exp-20261223-tokenweave-q32-full-and-native-control.yaml)。按原 PID 与启动标识查两档全量和分片回执。不要重投队列或重复十条输出重放。下一项是核实实际交付版同批次状态，原自由结果独立列出。无损后做两档三轮配对。

[S150 双档候选包与 Q32 精度](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER150.md)和[回执](experiments/exp-20261223-tokenweave-wheel-smoke.yaml)。继续 Q64 原队列第七片配对，Q32 全量需独立核验。优先核实混合批无损、MMLU 未解析和自由调度长程差异，保留原始判分。通过后各做三轮正式配对，不追加无关提速实验。

[S148 跨批次首差与第五批](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER148.md)和[回执](experiments/exp-20261223-tokenweave-cross-batch-prefix.yaml)。按原目录继续 part-005 及以后配对，GSM8K 尚余 679 题。精度按原分母和解析规则。跨批次结果仅用于定位，不得改配原生基线。

[S146–147 精度与混合覆盖](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER147.md)及[回执](experiments/exp-20261223-tokenweave-serial-and-background-coverage.yaml)。继续 part-004 及以后的原始逐题配对。检查未解析与截断。52 道历史 BS32 背景题仅作单独诊断，不计入 smoke 或全量。

[S145 评分解析覆盖](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER145.md)和[回执](experiments/exp-20261223-tokenweave-parser-coverage.yaml)。继续按原目录完成 GSM8K、HumanEval、MMLU。每组区分未解析、有效错误、超时及截断。分母和评分不变，保留原任务截止。

[S144 GSM8K 累计 256 题](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER144.md)及[回执](experiments/exp-20261223-tokenweave-ordered-score-rollup.yaml)。全量目录 15,525 题中已配对 256 题，保持单并发与冻结请求。检查 part-002 及以后连续分片的 owner、计分和首个待验题号。原机使用 cohort144.py 传入实际完成的连续分片数汇总。原始截止和共享轮转不变。

[S143 GSM8K 首片配对](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER143.md)及[回执](experiments/exp-20261223-tokenweave-serial-pair-000.yaml)。全量目录已逐题配对 128/15,525。检查 part-001 的 A 与 B 服务、评分及队列，保留实际截止时间和每片冷启动边界。原机可运行 `bash "$F/recheck143.sh" "$D"` 复判首片。其余精度和长程状态继续单列。

[S142 精度队列与原生前半片](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER142.md)及[回执](experiments/exp-20261223-tokenweave-ordered-quality-queue.yaml)。123 片共 15,525 题的请求已核对。先读 S141 双组评分和常驻证明，再按目录逐片检查调度、退出与原对变错。若窗口不足或评分异常，保留首个未完成分片。无损与正式性能另判。

[S141 全量精度首片](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER141.md)及[回执](experiments/exp-20261223-tokenweave-serial-gsm8k-000.yaml)。先完成本片原生与插件的逐题复核。原对变错逐条记录，按原目录接续剩余 GSM8K、受限 HumanEval、MMLU 分片。不要改成 BS32 评测或更换首行规则。保留混合路径单独诊断。

[S137–140 混合精度小样本与投影筛选](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER137.md)及[回执](experiments/exp-20261223-tokenweave-long-background-and-down.yaml)。保留小批原生 GateUp，停止更换配对权重和仅调整 Down。复用现有响应区分调度与算法差异。后续用完整混合批的 Attention、GDN、MLP 与通信总时间筛选，保持独立插件、原数值门槛和自由调度判定。

[S136 双档单轮阶段达标及精度小样本](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER136.md)及[回执](experiments/exp-20261223-tokenweave-mixed-quality.yaml)。用户确认两档单轮吞吐超过 10% 即完成这一阶段。32K +10.55%、64K +15.60%，距各自 +30% 仍需省 16.765 / 41.506 秒，正式均 0/3。64K 部署首次在精度小样本命中混合投影，6 题原对变错 0，逐 token 全等 4/6，MMLU 两组均 0/2，VTC 直写 0。下一步核对 S137 长背景下四秩实际命中，分开报告逐题回退、自由输出、全量精度和正式配对。保留混合预填充计算的优化主线。

[S135 原生重现九条分歧](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER135.md)及[回执](experiments/exp-20261223-tokenweave-native-order-reconstruction.yaml)。32K 一次受控原生重放与 S130 自由 B 的主测 16,384 个输出、329 步汇总批形及 32 条包宽均一致。原始自由 A/B 仍为 23/32，缺 B 的逐请求工作进程状态。停止为这九条反复重排或单测尾段。下一项改混合预填充主计算，先核算覆盖和整段预算，以实装同版本同调度长程状态核验配合自由原始协议，不在正式服务注入排位。

[S130–134 整模停滞核账与三条请求定位](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER130.md)及[回执](experiments/exp-20261223-tokenweave-day-and-critical-path.yaml)。历史单轮 +10.55% / +15.60%，还需省 16.765 / 41.506 秒，自由计时全等 22/32、5/32。正式各 0/3，无损未过。窗口内 102 个四卡作业，带观察器诊断用时占 86.56%，无观察器整模计时仅 1 次。新 32K 验证为 23/32，九条首差都早于 v2 回执形状能影响的第 453 位。S131 逐位 2,272 项通过但速度 0/4。停止单独调整切点和通信。用原生生成检验入场排位能否重现三条新分叉，仍独立保留原始判定。新性能分支须看混合 MLP、Attention、GDN、通信的整段耗时。

[S127–129 非齐长解码与投影复测](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER127.md)及[回执](experiments/exp-20261223-tokenweave-ragged-projection.yaml)。32K 非齐长纯解码实际使用 512 次 v2 返回。对 A69、R72 的 16,384 个输出、434,688 项写回和 20 号请求全部 512 个采样位置均一致。原 A60 与候选及两份原生各异 4,131 项状态，仍保留拒绝。两组投影 4,544 项逐位全等。每秩全量保留副本预计多用 8.39 GiB，不能直接装入服务。预取编译失败，另两种完整 K 循环有位差且慢。接续先核原始同时放行的非齐长路由，再验证分带投影的单份权重方案与保护高度，按完整周期测净值。

[S124–126 混合四层周期与非齐长解码](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER124.md)及[回执](experiments/exp-20261223-tokenweave-cycle-fia.yaml)。32K 诊断的主测 16,384 个输出 ID 和混合步 34,816 项活动状态均一致。全程状态异 4,131 项，首差第 805 步。第 822 步第 3、11 层 v2 旁路 64/64 全等，B123 与 B126 在第 16 层分开。无损未过。单流 HHK 在不同层窗口平均少 0.493 ms。即使归约与归一化免费，按乐观假设每周期仍差 6.708 ms。下一项把混合 MLP 与 Attention、GDN、通信一起计时，同时核对第 15 至 16 层和更早完整图，保持 BA 行序。

[S121–123 混合 GDN 与长程状态](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER121.md)及[回执](experiments/exp-20261223-tokenweave-head-layout.yaml)。32K 诊断的 16,384 个主测 ID 和 68 个接管步的 34,816 项活动状态摘要全等。全程与原生仍有 4,131 项不同，首差在第 805 步。新旧插件首次在第 822 步第 4 层卷积分开。无损未过。单流 HHK 仅保留诊断。停止按头双流和按整请求重排。下一步同时检查非齐长解码的原生数值波动与混合四层周期实测，保留 BA 原序。

[S117–120 四卡投影和注意力](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER117.md)及[回执](experiments/exp-20261223-tokenweave-bands-and-collectives.yaml)。非等宽三片加 GateUp 分列逐位通过，墙钟 48/48 胜出，四帧只有一帧达到双时钟幅度。独立通信组为 0/4。第 11 槽拆分后四秩共 272/272 次偏离，拒绝接入。根据 S98 的乐观估计，混合四层周期仍需省 9.778、9.728 ms。停止单独调切点，先量化真实 Attention、GDN、投影和通信可重叠时长，保留 S109 与 S116 自由调度反例。

[S114、S116 两次 64K 原生重复](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER116.md)及[回执](experiments/exp-20261223-tokenweave-ready-native-pair.yaml)。32 条实际写出顺序逐项相同，工作进程入场名次仅 25/32 相同。第 605 步同为 7,176 行但新成员不同，提示首位置 18/32 归约变化，整条输出仅 5/32 全等。两次均无候选，不能计入插件收益。停止客户端调参。32K 继续保留 S109 融合注意力首差，64K 分别检查入场、实际同批上下文、分块起点、归约与输出。两档以整段净时间与无损判定选路。

[S109–115 原生注意力与排批](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER109.md)及[回执](experiments/exp-20261223-tokenweave-fia-path-and-ready.yaml)。32K 同批 16,384 个输出全等，20 号请求最后 18 位状态仍异。第 822 步第 3 层原生 FIA 在物理卡 4 的第 22、23 行产生差异，重算能复现差异传入四秩 GDN 输入。保留原始 FIA 返回后下游链复算全等。停止限核、单独请求 PyTorch 确定性和 896 行查询分段。64K 继续核对新客户端两次独立原生的首批、投影、状态与实收输出。32K 不用重复投票或参考值选路，性能以混合四层周期最慢秩净时间为准。

[S102–108 混合批与自由入场](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER102.md)及[回执](experiments/exp-20261223-tokenweave-mixed-ssm-and-arrival.yaml)。32K 同批主测 16,384 个输出全等，状态仍有差异。混合批 213,312 个可观察的跨步选中行全等，192 个缺证。三份候选第 822 步第 4 层已经分开。64K 两次原生也只有 4/32 整条全等。停止 GateUp 分列和套接字分块。数值定位取自然非齐长批第 3 层注意力真实输入、返回和第 4 层接收。性能实验保留三片和 BA 原序，混合批每四层仍需省 9.778 和 9.728 毫秒。

[S97–101 逐头接管与混合批归约](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER97.md)及[回执](experiments/exp-20261223-tokenweave-heads-and-zones.yaml)。32K 四秩共 512 次逐头接管，主测 16,384 个输出与同批原生一致。第 579 步 SSM 已有差异，20 号请求末 18 位隐藏态和 logits 与两份原生均不同。分区归约整段逐位通过，墙钟 0/48。暂停逐头扩面和逐链恢复残差。混合 SSM 按活动行、采纳和下一读复核。64K 单独查第 569 步入场。保持三片和 BA 原序。即使尾段追平近邻，混合批每四层仍需省 9.778 和 9.728 毫秒。

[S90–96 五方状态、ALT 和 FLUX](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER90.md)及[回执](experiments/exp-20261223-tokenweave-axis-flux-and-five-runs.yaml)。第 805、807、812 步只有 A60 的对应状态不同。第 822 步开始有持续差异，20 号请求末 18 位的隐藏态和 logits 在五份记录中各不相同。保留三片、BA 原序和外部 QK 归一化，停止转置 NZ、两种聚合融合和 910B4 当前 FLA prepare 尝试。下一项量化含单行解码的非 FLA 整层开销与混合主计算的组合预算，按 S72、S91 和 S71 分开处理两档自由调度。

[S86–89 双通信组、混合预填充顺序和 FIA v2](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER88.md)及[回执](experiments/exp-20261223-tokenweave-lanes-and-fia-v2.yaml)。FIA v2 在四秩均偏离原始输出。额外通信组加提前 GateUp 通过 2,272 项逐位检查，但墙钟只赢 1/48 对，组初始化后每卡空闲显存少 74 MiB。在保留六次归约和片序的 42 种主流交错中，另 40 种均未通过四帧时序筛选。停止这组排列。按 S73 预算查 MLP 和 Attention/GDN 主计算，保留原始 BA 与 S79、S71 两类分歧。

[S82–85 注意力稳定性与 CODA](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER84.md)及[回执](experiments/exp-20261223-tokenweave-heads-and-coda.yaml)。同帧原生 55/34,816 次输出有差异，单头 0/34,816 但耗时约六倍。折叠六种都偏离。CODA 三种融合输出不符且慢。32K 四帧 29,324 行无可复用的 MLP 输入。停掉以上变体，保留三片、原始 BA 与完整几何。按 S73 预算只筛选可改变整模准入或净收益结论的完整混合段方案。保留 S79 和 S71 两类独立分歧。

[S81 三片与四片](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER81.md)及[回执](experiments/exp-20261223-tokenweave-four-piece.yaml)。S38 同权重布局下，四片通过 2,272 项逐位检查，但四帧 48 对双时钟全慢。保留三片。停止仅调整切片数。下一轮按 S73 同一四层周期核对投影、通信与 Attention/GDN 联合收益。先保留原始 BA 顺序和完整形状，另查 S79 状态与 64K 请求集合首差。

[S78–80 解码尾段与混合预填充](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER80.md)及[回执](experiments/exp-20261223-tokenweave-tail-replay.yaml)。32K 观察器下输出 32/32 相同，第 805 步第 46 层 SSM 先异。单卡回放 3,840 项对齐，单行省约 296 微秒，混合 96 次均慢。停止混合 FLA 独立回放。按 S38 相同常驻权重，比较 TokenWeave 三片与四片完整投影及通信，先检查真帧逐项和最慢秩时钟。

[S75–77 注意力与通信](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER77.md)及[回执](experiments/exp-20261222-tokenweave-fia-and-sum.yaml)。四卡同帧回放，原生 33/34,816 次与采集值不同，限核后 39/34,816 次。四种补齐共 1,088/1,088 次不同。HTTP 发送绑核未固定到达顺序。Q32 四帧拆分 SUM 与 AddNorm 的独立估算增量均为零。停止补行、限核、发包绑核和单独拆流。优先找能在原始 BA 行序和完整注意力形状下，同时降低核心计算及通信或解码开销的新机制。保留两档自由调度检查。

[S71 常驻实测](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER71.md)、[S72 等容量对照](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER72.md)、[S73 整段预算](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER73.md)。64K 第 569 步请求集合先变，5/32 完全一致。保留观察器源码不一致的拒绝与离线复核。32K 等容量对照 849 步，输出 32/32 全等，有效页表相同，物理卡 4 第 11 层两行 FIA 仍异。停止块数扫描。只在影响准入时查 FIA 执行依赖，性能按 S73 联合筛选，停止单独改拼接与外围搬运。

[S70 混合预填充预算](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER70.md)与[复算回执](experiments/exp-20261222-tokenweave-joint-budget.yaml)。保留双流与原通信耗时时，32K 每四层只优化投影和激活至多可省 12.222 ms，仍需 16.436 ms。64K 需 10.136 ms，S71 已用当前常驻版本复核，S73 已联合评估投影、跨卡通信及 Attention/GDN 整段。无新增性能或精度计分。

本表保留该工作区已知的长期目标、未完成事项和已关闭分支。状态取自 2026-12-20 本轮现场与历史回执。进入新会话先核对 [交接](HANDOFF.md) 和最新回执，运行中标记须与同一作业的进程、启动标识或调度记录相符。台账不授予设备使用权。

| ID | 任务 | 状态 | 最新证据或暂停原因 | 下一步和恢复条件 |
|---|---|---|---|---|
| TARGET | 两档整模无损加速 | 跨周继续 | [上周目标与跨周接续](INFERENCE_GOAL.md)，Qwen3.8-27B、vLLM-Ascend 0.30.0 原生 MTP1，两档尚未达标 | 各自做三轮正式配对，各自吞吐增益中位数 ≥10% 且精度无损。单轮 ≥10% 启动该部署的任务精度评测 |
| Q32 | 32K 输入、512 输出、BS32 | 连续拼接单轮 +10.55%，单轮达线，终验未过 | [原生 A](../projects/qwen36-paper-portfolio/tools/q38_monthly_20261218/README.md) 132.28 → [两片 + ALT](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/ALT.md) 139.12 → [三片 + ALT](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/MIXED21.md) 139.36 → [残差直传](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/INVARIANCE22.md) 142.84 → 直传加直写 145.20 token/s | 独立启动 Q32 精度，核验自由 22/32 和长程状态。三轮正式均待验收。以下为修订前的历史进展。直传输入和原生同输入重算各 51,408 项通过，合并 13,440 项通过，组合自由计时 22/32，复用原生实到顺序独立生成 32/32、全部 16,384 个输出位置一致。独立原生重跑 20/32，预连 19/32，两片共同入队 32/32。[本轮复核](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER23.md)中，TASO 拆分 80,640 项逐位通过，单轮 144.83（+9.49%），较上轮 −0.25%，自由计时 25/32，不扩大。保留上轮组合，到 +30% 还需节省 17.568 秒。正式配对 0/3，下游精度未测。[首层分段干预](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER24.md)的普通注意力专用路径，核验 51,408 项投影与 13,440 次直写通过，自由核验 19/32。[连续状态与同序复验](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER25.md)中，原生独立重跑 32/32 通过，父版本同序 32/32。普通层省重排同序仅 31/32，26 号第 487 个输出不同。停用该改动，查替代 token 分差与隐藏状态。[连续写出与采样分差](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER26.md)记录 C 的 51,408 项投影输入与边界各自通过、13,440 次直写通过，自由核验 23/32。P 与普通层同序复核互换结果，26 号第 479 位出现首个可见隐藏状态差异，第 487 位一侧平局。C 同序 32/32，自由计时 22/32，146.24 token/s，距目标还差 16.765 秒，正式 0/3。自由 20 号第 280 位优先复核。[自由调度双向核查](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER27.md)中，自由观测 19/32。20 号在 280 位同草稿不同决定，首个输出的隐藏态已不同。独立原生按 C 顺序与 C 全程 32/32，与自由原生仅 19/32。尾块 574 行的 QKV/Z 对偏移敏感。历史原生 26 号第 487 位仍不同。[原生端点](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER28.md)两臂分别 32/32，跨顺序 19/32。574、7700 行均无填充，QKV/Z 异、BA 同。26 号本次原生 HTTP 对齐，但 4 处注意力复调不稳。[第 823 步](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER28.md)卡 3 第 55 层首见原生投影变化。单换权重同序 32/32。组合 32/32、11 类事件分别 16,384/16,384 全等，仅同序。NZ 组合自由 25/32，按其入场顺序的原生重现全部 1,444 位差异。与新版同序输出 32/32，20 号 506–512 位隐藏态和 logits 异。同序两次原生全等。针对 13 请求槽 11 单独验证布局与原组合。[第 506 位分解](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER29.md)，原生带探针也会漂移，GateUp 同输入全等。首次分页观测两臂各 14/16 层，重查视图。省恢复未达到双时钟门槛。[论文归因与历史筛选](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PORTFOLIO29.md)。 [原文 §5 试验](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER30.md)， [第 824 步完整批次](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER31.md)。原批次复用 Q 和掩码的 pinc31 一次严格同序通过，64 处输入版本和执行依赖核对成功。自由调度仍未通过。 保留原生整批与 BA，O 投影两法均未达标。[整段计时与原生归约](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER32.md)中两观察组所有生成 ID 相同，20 号末 7 位内部状态有差，区间减时 16.06% 不计入整模。[本轮](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER33.md)拒绝全量 gdqo、批次不变 FIA 与 VTC 直拼。[固定归约输入](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER34.md)已复现 64K 首行分歧。分片归约修复数值但时间未过线。保留 C。[64K 自由诊断](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER35.md)复判 6/32 全等。22 号首步隐藏态不等。先查预填充，跨卡通信单项不足以补齐两档时间缺口。[64K 四卡和 32K 单卡复核](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER36.md)已归档。22 号首层重建仅归约后 32 行不同，同布局三片与整批全等。按需 NZ 八步全慢，停止推进。第 506 位复制 Q 和 Q 加掩码分别出现 1 和 2 次偏差，两种改法均停用。检查[整模差距](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/goal36.py)后，保留 C，联合优化混合预填充的投影、Attention、GDN 和通信，另验自由放行。[选择性权重和注意力复核](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER37.md)。64K 选择性常驻同序 32/32，9,900 项通过。8 步各缩短，平均省 27.30 ms，仅过整段初筛。32K 第 506 位整批保护后与 R、R2 的 20 号状态一致，原始 6 次偏差仍判失败。四卡已释放。先查 paper37.next 中的新部署并做独立 ND 重算，验证长程和自由调度，不能复用旧验证作为计时准入。[64K 独立重算与采样检查](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER38.md)已启动。按 paper38 的实际启动标识查 tw38-lv 和 relay38，不重发。自由调度和完整状态仍待核实。单独提前 Q 交接不足以覆盖两档缺口，下一步评估混合预填充整段。[整段计时筛选和 64K 现场复核](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER39.md)。64K 269 步独立重算通过，实测输出仅 5/32 全等。01 与旧验证相同，23 首 token 新分歧。查 paper39、relay38 和 MAIN，先核实放行和首个采样状态，保留失败。[64K 三臂复核与门控交叉](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER40.md)和[回执](experiments/exp-20261222-tokenweave-layer0.yaml)已归档。relay38 已结束，四卡释放。自由 A/B 4/32，同序原生 R/B 32/32、全 1,490 步和 17,408 处采样对齐，原生 A/R 也为 4/32。保留自由失败和 BA 原序，禁止将 R 替换 A。下一步核对 KV 和 GDN 实际状态写入、自由放行稳定性与混合整段开销。[混合投影与真实缓存](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER41.md)和[回执](experiments/exp-20261222-tokenweave-cache-and-joint.yaml)记录两项合并均 0/4 帧达标。[计算通信重叠与缓存复核](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER43.md)和[回执](experiments/exp-20261222-tokenweave-contention-and-replay.yaml)记录串行和预取各 0/48 胜出。64K 首 1,140 步状态一致，随后原生多命中 64,512 行，原判定拒绝，计时未启动。[自由调度和四卡融合](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER47.md)及[回执](experiments/exp-20261222-tokenweave-free-and-fusion.yaml)记录 32K 对称客户端下 32/32 输出相同，request-20 第 495 位起隐藏态及 logits 各 18 处差异。64K 受控重算 22 项通过，容量仍差一块。四卡融合 0/128 逐位通过。旧帧扩样原生偏差 45/34,816，额外返回 LSE 为 0/34,816。[容量对齐、路径及分支预算](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER53.md)和[回执](experiments/exp-20261222-tokenweave-pool-and-drift.yaml)记录 64K 受控原生重算 23/23 通过。32K 对称客户端下 LSE 四秩命中 64 次，20 号第 495 位起仍有 18 处差异，停用。原始自由观测的 13 条输出首差均早于补丁。64K 计时已结束，见 Q64 行。两档正式 0/3。32K [S58](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER57.md) 完成，68 步投影、70 步 VTC 校验通过，自由仅 19/32。原始服务 0，HTTP 2，覆盖 0，控制器 1。独立复判已完成，四卡释放。[S59–S62](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER59.md)及[回执](experiments/exp-20261222-tokenweave-state-and-issue.yaml)记录 20 号第 280 位替代分支也见于原生。S59 对称入场三组 32/32 输出相同，末 18 位隐藏态和 logits 三方各异。S60 原生对原生也在第 495 位起分叉，原始 136 项深度失败已逐项核到块迁移。S61 四卡投影链 47/48 对变快，0/4 帧达到 0.261 ms，停用。[S62–S66](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER63.md)与[回执](experiments/exp-20261222-tokenweave-bridge-and-cache.yaml)。S62 复用原生 A，对称主测输出 32/32 相同，但第 495 位状态分歧仍在。S63 发现第 822 步起连续写入差异，跨流提前 BA 四帧均未过筛。[S64 完整复判及 S67–68](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER67.md)与[回执](experiments/exp-20261222-tokenweave-row-and-stream.yaml)。两次原生也在第 495 位起漂移。第 822 步四秩第 4 层仅新原生不同，第 12 层各组互异。保留未过判定，优先查第 3、11 层边界，不重复原 A/B。副流限核双钟 48/48 更快，四帧均低于门槛，停止单独推广。两档混合批仍需分别缩短 22.31%、13.70% 才能独力补足缺口。仅提前 O 预算不足，优先核实 MLP、通信及 Attention/GDN 完整周期。保留原门槛，暂无新计时。 |
| Q64 | 64K 输入、512 输出、BS32 | S38 单轮 +15.60%，自由 5/32，单轮达线，终验未过 | [原生 A](../projects/sparse-prefix-ascend/APC_HEADROOM_030.md) 37.82 → [两片 + ALT](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/ALT.md) 40.04 → [三片 + ALT](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/MIXED21.md) 40.75 → 直传 41.18 → 直传加直写 41.98 → [本轮复核](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER23.md)带保护 42.00 → 连续拼接 42.82 token/s | 按原队列完成任务精度并核验自由 5/32 和长程状态。三轮正式均待验收。以下为修订前的历史进展。组合投影实际输入和原生重算各 204,120 项通过，直写 53,184 次通过。组合自由计时 5/32，18+896 行未覆盖，组合按原生实际入队顺序独立生成 32/32、首步 logits 32/32。独立原生重跑 4/32，[两片及三片共同入队均 32/32](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/INVARIANCE22.md)。原三片按对侧首次出现顺序生成，双向均 32/32 全等。新保护版直写 54,528 次核验，投影边界 206,388 项通过。两种未知形状在同序复验中共回退 384 次，32/32、全部 16,384 个输出事件与首层 408 处均相同。自由计时 3/32，原判保留。到 +30% 还需节省 56.824 秒。正式配对 0/3，下游精度未测。[首层分段干预](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER24.md)的 352 个 FLA 分段独立复算一致。15、28、30 号首个不同输出都是追加 token。原生投影重建把 BA 首差精确到提示行 2418、51949、248（从 0 开始），单换门控可解释 8 个分段。15 号尾段另受 QKV 和历史状态影响。64 行 BMM 跨排位稳定 176/176，但仅 26 段匹配两侧原生，未放行。[连续状态与同序复验](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER25.md)已定位 28 号提示位置 51,949（从零计）的单标量改变，影响同一头的后四段。首层跨序对齐 44/44，历史锁定在留出的 24 号提示位置 60,012 新增一处差异，未放行。只将合成类别用于筛查改序风险。[连续写出与采样分差](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER26.md)从带保护的 25 形状版本生成新插件，保留 BA 行序和未知形状原生回退，同输入与边界各 205,632 项通过，同序 32/32，自由验证 6/32、计时 5/32。对照 13 号第 27 位，正式 0/3。[自由调度双向核查](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER27.md)中，两组历史原生按序生成均与 13 号 C 计时的 512 位全等。新自由 2/32。13 号提示位 0 归约前相同，归约后不同。第 27 个输出原生平局、C 分差 0.125。同序原生与 C 全程 32/32、384 个位置相同。两次原生也仅 2/32。[GateUp NZ 组合](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER28.md)同序 32/32，全部 16,384 个输出与 11 类事件、首层抽检 408/408 全等，384 次保护回退。无新自由结论，正式 0/3。[64K 关闭观测单轮](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER53.md)和[回执](experiments/exp-20261222-tokenweave-pool-and-drift.yaml)已复判。S38 自然容量 37.8175 → 43.7179 token/s，+15.60%，TTFT、TPOT、E2E 降低 14.10%、15.91%、14.72%。相对旧 B +2.10%。自由 5/32，正式 0/3，还差 41.506 秒。32K 的 LSE 方案仍有 18 处差异，停用。不要重跑 tw53-m1 或 tw57-q1。[小样本和 32K 长程](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER57.md)与[回执](experiments/exp-20261222-tokenweave-smoke-and-q32.yaml)。64K 首个输出在 request-01 分叉，原生之间也有归约后差异。三项小样本原生与候选分别为 GSM8K 2/2、HumanEval 2/2、MMLU 0/2，32 条中 16 条 ID 全等。只覆盖常驻与回退。全量未验收。 |
| H-LONG | HYPIC 自动前缀长回答 | 八路固定成员通过 | [自然到达复核](../projects/hypic-paper-ascend-20261209/reports/HYPIC_FREE_030.md) 在线分离预填充及放行后重排行，两轮跨服务 15912/15912，A/A、B/B 各 8/8 | 双臂都改了执行条件。尚须验证不同成员、错峰及部署栈，保留无改动 A 对照 |
| H-WHEEL | 独立安装和多前缀 | 试验版 | [安装与约束](../projects/hypic-paper-ascend-20261209/HYPIC_AUTO_QUICKSTART.md) dev4 保留显式原生切块设置 | 独立 wheel 不安装诊断调度器，尚须处理部署基线 MTP1 与 APC 共存 |
| H-PAPER | 论文与参考报告复现 | 部分完成 | [共享前缀三轮](../projects/hypic-paper-ascend-20261209/reports/HYPIC_AUTOMATIC_PREFIX_030.md) 热前缀 +38.06%，完整序列 45/120 | 单独保留跨位置、非连续片段和边界修复问题，不能拿热前缀的吞吐代表完整论文或无损 |
| H-DEPLOY | HYPIC 原生 MTP1 与 APC 对照 | 有序通过，自由未过 | [混合批实测](../projects/qwen36-paper-portfolio/tools/mixed_q38_20261218/README.md) 同时放行计量仅 20/32 全等，首差 12 条均在纯解码且槽位变化。与有序组相同的 7 次 BA 整帧回退 | Q32 前缀外无跨样本 32-token 连续重复。保留自由调度问题，只在可复用工作量或新因果证据充分时重开 |
| MIXED | 混合批 Attention 与 GDN | 组件通过，整模未过 | [工程对照](../projects/qwen36-paper-portfolio/tools/mixed_q38_20261218/README.md) FIA v2 顺序反转，停止。GDN 固定布局局部耗时降低 10.19%，单独有序 34/34，同时放行计量 21/32，吞吐单轮 +1.11% | [叠加两片 ALT](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/MIXED21.md) 15,552 次逐位通过，跨服务计时 21/32，较 ALT 单轮低 0.30%，暂停扩大。[VTC 混合输出](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/INVARIANCE22.md)首版未命中，修订后 13,440 次全部通过，自由核验 20/32，单加直写 +9.21%，叠加直传 +9.76%。64K 组合 +11.01%，第 302 步新增 18+896 行，原判保留。25 种验证布局的保护模块已绑定，[本轮复核](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER23.md)未覆盖直写为零。32K 连续拆分未带来净收益。同分块异排位的 16 个首层 O 输入差异已向上游追踪。[首层分段干预](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER24.md)发现 GDN 改序的 24 次 BA 重建均失败。普通层四帧通过。HyperParallel 四帧局部提速，峰值多 12.28–14.44 MiB，未过预设门槛。[XY-Serve](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/smooth25.md)三臂 3,408 项通过，最优局部节省 0.089–0.137 ms。直接写回有 67,233 个不等元素，拒绝。单卡连续拼接 48 对局部计时更快。[连续写出与采样分差](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER26.md)中四卡整段两次核对通过。C 在相同 4 帧上的墙钟胜对数为 45/48 和 48/48，峰值持平。逐片复制四帧全慢，延迟第三片归约转移开销且裸段净负，都淘汰。新 C 在 32K、64K 单轮比父版高 0.72%、1.95%，尚无因果归因。[自由调度双向核查](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER27.md)中，首片缩小 384 行四帧快 0.081–0.104 ms，未过 0.261 ms。缩小 768/1152 行与合并 GateUp 均未过双钟和峰值门槛，保留 C。[GateUp 通信实验](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER28.md)强制等待 0/48，权重转置 43/48 但节省不足，保留重叠。第三片延后提交净省不足。NZ 初筛四帧通过，2,272 项逐位核对，墙钟省 0.378–0.418 ms。独立留出四帧各 12/12，整段省 0.349–0.367 ms。形状复核 3,888 项通过。 |
| HA-NPU | GDN 布局动态规划 | §6 局部验证 | [布局规划](../projects/qwen36-paper-portfolio/tools/ha_npu_20261218/README.md) 37 个留出样本比固定布局慢 2.33% | 只按留出和固定布局对照判断增量，未实现完整片上融合 |
| TW | TokenWeave 双流流水 | 轻量版单轮 +3.46% 和 +3.70%，叠加 ALT 后 +5.17% 和 +5.87% | [双流与行排位实验](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/MEMORY.md) 降低预留和投影峰值，原生同一行跨区移动也会在 all-reduce 出现位差 | [ALT](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/ALT.md) 实跑 62 条内部残差连接。[三片、掩码与自由调度](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/MIXED21.md) 32K 预填充省 1.52 秒，纯解码多用 1.41 秒。原生返回首差的分差漂移提前至前 3 个 token，查预填充末尾。64K 三片较两片混合步合计少 7.79 秒。零命中自由首差 request-23，另两条首发 logits 相同但解码分歧。strict 原位不等，保留 true。原生四秩 BF16 归约树在 31 组留存排位预测全同，新增 7,312 行反例，K=64 公式在四个新宽度 8/8 通过。[本轮复核](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER23.md)两次原生换序同样出现 29 处归约首变和 288 处上游位差。真实候选的 345 个切分采样均保留分区签名。扩大前两片仅 1/4 形状符合下一轮留出条件，维持原切点。[省去残差拼接](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/INVARIANCE22.md)四帧 48/48 对更快，32K 整模比三片少 2.87 秒，纯解码波动占 1.59 秒。合并 Q、跨流恢复、权重预取未提速。另查[可叠加项](../projects/qwen36-paper-portfolio/TOKENWEAVE_COMPLEMENTS.md)。[首层分段干预](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER24.md)固定物理高度 8064 时仍有 27/176 个跨排位 BA 不等，分别复现两侧仅 24/176。[连续状态与同序复验](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER25.md)固定总高仍在物理行 2,688 发生切换。检查合成归约分区和原生布局的冲突。[连续写出与采样分差](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER26.md)保留 BA 原行序。原生同布局与自由调度分开，同序 26 号第 479 位出现隐态首差，第 19 层 O 输入差异未稳定复现，不能归因。自由阶段聚焦 32K 20 号与 64K 13 号。[自由调度双向核查](../projects/qwen36-paper-portfolio/tools/tokenweave_20261218/PAPER27.md)中，32K 20 号第 280 位候选替代序列由新原生自由观测完整复现，两边所选 token 均为本侧原始最高分。64K 13 号首层 BA 干预只改排位复现 400 个不同字。保留 C 和 BA 原始行序。 |
| SPC | Sparse Prefix Caching 多深度选点 | 已完成离线筛选 | [既有离线回放](../projects/sparse-prefix-ascend/ALIGNED_030.md) 依赖顺序。[目标输入核算](../projects/sparse-prefix-ascend/APC_HEADROOM_030.md) Q32 上在原生 APC 后最多多省 1.54% 预填充行 | 不单独启动此配置三轮测速。保留真实多前缀负载的选点研究 |
| PPAS | P-PAS 压力下的预填充预算 | 本参数停止扩测 | [原生图与单插件单轮](../projects/qwen36-paper-portfolio/tools/q38_monthly_20261218/README.md) 在原生 MTP1 与 APC 上，吞吐 132.28 → 129.21，计量 25/32 完全一致 | 混合批从 70 增至 117 步，未减少总输入行。改测混合步实际成本，保持原生图 A |
| BOLE | BOLE 递推替代与动态调度 | 待恢复 | [接管和失败记录](workstreams/qwen36-damp-ascend-20261006/YYP_REPLAY_20261213.md) 曾有数值拒绝与部分接管 | 新实现先查同输入下真实替代比例、连续状态和设备耗时。保持原门槛，混合预填充走原生，复用已证实的 A |
| DELTA | DeltaLog 独立数值路径 | 等待新实现 | [N16 下界](workstreams/qwen36-damp-ascend-20261006/YYP_REPLAY_20261213.md) 0.00307437 超过 0.00303 | 仅在累积或状态实现有实质变化后比较第一处分歧。保持原返回类型和参考判据 |
| BD | BOLE 与 DeltaLog 联合接管 | 待恢复 | [逐版本复核](workstreams/qwen36-damp-ascend-20261006/YYP_REPLAY_20261213.md) 旧轻量版第 490 个 token 与其他版本失败分列 | 按具体版本定位首个分歧状态，严格版作正对照。通过长程且有增量空间再做配对 |
| GDN | 独立 GDN 图回放 | 已归档 | [独立结果](../projects/gdn-layer-replay-ascend-20261217/README.md) 三轮吞吐中位 +10.43%，未达到 15% | 有新的性能假设再恢复，单独记录，不归到 HYPIC |
| CARDS | yyp 资源轮转与跨会话协调 | 持续约束 | [调度入口](workstreams/qwen36-damp-ascend-20261006/yyp-device-admission/main_admit.py) 其他会话的算子优化独立负责 | 每次重新核对授权、时间与物理卡 2–5。共享组锁与物理卡锁，TP4 互斥轮转。结束释放，保留外部作业 |
| SKILL | 维护者技能与验证交接 | 持续约束 | [维护者规则](../AGENTS.md) 代码、报告和证据路径分开 | 每阶段更新成功和失败经验、当前版本、回执和下一步，验证后推送。原始张量、密钥和私有材料留原机 |
| BOLE-TIMER | 旧 BOLE 窗口到期提醒 | 已取消 | 用户已要求删除，历史卡片曾显示已删除 | 不从旧任务或旧窗口恢复定时器 |

## 接续约定

1. 新目标新增一行。变更只更新关联行，保留上轮失败和已关闭分支。只有明确取消才标取消。遇到插问先答，再接回仍在做的工作。
2. 准备、已排队、运行中、暂停、结束待验收、验收通过分开。只有实时句柄和进程能证明当前在跑。超时先按句柄查终态，不重复提交。
3. 每次阶段切换、提交或接续时检查所有未完成行有没有下一步。可并行的离线工作先开展。暂停原因解除就恢复，资源冲突时说明排队顺序。更新表格后运行 `python3 -B scripts/check-task-ledger.py`。
4. 新写算子时先按用户指定检查 `kernel-target-driven-rsi` 是否可用。不同论文和独立通用优化逐项计量。已有基线只在输入、栈、运行参数、负载、采样与计时口径一致且证据可核时复用。
