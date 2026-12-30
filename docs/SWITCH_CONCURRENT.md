# 用原始 357 行独立验证在线并发

本流程回答一个问题。在同时允许 1、5、8、16 条请求等待响应时，新优化版能否维持新原生版的结果并改善服务性能，随后能否超过老模型最优版。四档独立运行。一个请求结束就补下一条，最后自然排空。并发度只描述客户端在途请求数。引擎调度批量和[固定 Batch 四档](../benchmarks/query_rewrite/README.md)各有独立证据。

## 离线复现

在仓库根执行下面的命令。第一条读取真实文件、核对字节和行顺序、给出独立工作量。后两条只用本地测试数据、内存中的分块 HTTP 和临时私有账本。无需权重或服务。

~~~sh
python -B -X utf8 scripts/switch_loop.py joint rewrite concurrent inspect
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_concurrent_*_cases.py'
python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_rewrite_concurrent_cases.py'
~~~

[原有探针](../scripts/switch_probe.py)使用一道固定算术题和并发 1。[原有流式快筛](../scripts/switch_capture.py)要求 16 个有答案的样本。原始文件的 357 个答案为空，两条路径均保留原用途。新流程用行号和原始文件摘要区分 335 种提示词及其重复项。原文直接进入 completions，不再套模板、插入特殊 token、填充或去重。

| 核对项 | 默认工作量 |
| --- | --- |
| 前半段 | 每档先新原生版和新优化版，交错运行三轮，每臂每轮 357 条 |
| 后半段 | 前半段四档通过后，老模型最优版与新优化版重测，每档仍为三轮 |
| 预热 | 每次激活取与当前并发相同的前几行单独跑一次。关闭前缀缓存，预热耗时只进账本 |
| 全部完成时 | 48 次独立激活，17,136 条正式请求，另有 360 条预热请求。失败时保留实际进度 |

默认轮次取自冻结计划。以上是工作量，不能推算为卡时。正式服务测试前仍需完成[短样本、上游和插件验证](SWITCH_P0.md)。合并上游变化时另留官方、仅上游、上游加插件的对照。独立质量验收用干净服务和已授权题集，业务精度仍待标注。

## 计时边界与失败判定

- [客户端](../scripts/switch_concurrent_client.py)只接受受管进程提供的本机回环地址。只读模型列表和流式 completions 使用独立 HTTP 连接，无代理、重试和重定向。固定 seed 0、温度 0、自然停止、逐 token 事件和 usage。服务须提供原始输入 token ID 及输出 token ID。缺失、合并到无法区分的同一观测时刻、空文本、截断或非零缓存命中会阻断验收。未报告命中的次数单列，仍要求所有激活均已关闭缓存。
- [采集器](../scripts/switch_concurrent_capture.py)以单调时钟记录提交、首末生成 token 抵达及完整响应结束。首波同步，后续不等全组。按物理行复核输入 token 数、序列摘要与输出摘要。相同输入在新模型两臂及各轮之间必须稳定，老模型独立核对。禁止拿不同代模型的答案一致性替代质量评分。
- [指标](../scripts/switch_concurrent_metrics.py)按请求区间复算峰值并发。TTFT 取首 token 抵达减提交时间，TPOT 取首末 token 时间差除以输出 token 数减一，单 token 的 TPOT 留空。吞吐用整轮耗时，从最早提交到最后响应结束。逐轮报告请求数、长度、P50、P95、吞吐和最大最小比。按已冻结的固定批筛查规则检查每个可比指标的最大最小比不超过 1.10、逐轮中位数与合并吞吐和合并 P95 均无退化。分词器不同仅比较请求吞吐、TTFT 和端到端时延。等速只能说明没有观察到退化，还需按业务约定单独判断是否提速。
- [对照矩阵](../scripts/switch_rewrite_concurrent.py)分开保存每档结果。任何一档失败不得用另一档补偿。逐 Rank 峰值显存和从占用到释放的卡时单列。正式计时禁止 Profiling。诊断与复采另开独立轮次。测试夹具永不标记为线上通过。

## 先给完整验收留足预算

优先在[旧模型交接](SWITCH_ASCEND_HANDOFF.md)中向 `handoff.prepare` 传入提取后的镜像目录和已核定的三项时间限制。[配置生成器](../scripts/switch_concurrent_plan.py)复核双端文件清单、配置、分词器和实际胜出的旧端布局，在冻结新一轮筛选集之前生成 `concurrent_validation`。不复用原有报价。多种候选上下文共用一份未定价工单，以各自的 `max_model_len` 选取唯一模型卡摘要，再按各候选重新定价。缺少匹配项或企图沿用另一候选的审核时拒绝。短测、正式工单和派发都必须匹配同一组停止条件。

也可在候选定价前显式提供 `concurrent_validation`，预检后的路径为 `preflight.profiles.new.concurrent_validation`。必填字段为三臂模型卡摘要映射 `aliases`、单场上限 `session_s`、清理时间 `cleanup_s` 和单请求超时 `timeout_s`。生产计划还需绑定下文的 `source` 清单。自动工单写入 `stop_ids.old` 和 `stop_ids.new`。手工工单省略时仍须从两端实际分词审计和权重清单中还原。启用补丁时传入审核过的 `patch_sha256`。独立审核与嵌入计划的字段必须一致。旧的固定批计划仍可单独使用。

自动计划默认指定 `supervisor=builtin`，定价前核对新原生、旧最优和所有候选均为 DP1。多副本须在计划中指定 `supervisor=external` 并提供独立审核的运行器。前者在派发时传 `factory=None`，后者需显式传入可调用的工厂。已有手工计划未指定模式时保留兼容性。续跑不得换模式，已付记录仍可只读核账。

运行 `python -B -X utf8 scripts/switch_loop.py joint rewrite concurrent reserve "$PLAN"`，核对输出的 `concurrent_review_sha256` 和 `concurrent_reserve_ns`。预留按各场卡数乘单场上限求和，启动、预热与清理包含在上限内。例如测试夹具 48 场、每场 4 卡、每场上限 30 秒，合计预留 5,760 卡秒，实付以逐场结算为准。四段固定批的 `total_ns` 保持原口径。两步选点、赢家交接、复采和历史回放均保护独立预留，不能靠后段省下的费用掩盖早先的超支。

启用此配置后，四段固定批通过才进入[服务派发](../scripts/switch_concurrent_dispatch.py)。没有独立授权或仍有场次未完成时返回 `need_concurrent`。主周期保留已结算的前缀，不启动质量采集或写入正向反馈。通过完整服务重放才进入 `need_quality`，质量须另行授权。

## 在换模周期中接续

在受管宿主 `switch_ascend_host.run` 中传入 `concurrent=provider`。调度方提供的可信函数 `provider(request, *, write)` 在四段回放通过后接收子分配草案、父分配及账本末项摘要、最终任务摘要、时钟、上一笔服务授权摘要、服务进度、已付和剩余卡时。草案本身没有授权效力。以下示例由现场调度器确认授权。显式返回含有 `factory=None` 的配置时，生产宿主选择仓内实现。整个函数返回 `None` 时继续等待。

~~~python
def provider(request, *, write):
    approved = scheduler.resolve_service(request, write=write)
    if approved is None:
        return None
    return dict(
        grant=approved.grant,
        grant_sha256=approved.grant_sha256,
        head_sha256=approved.settled_head_sha256,
        factory=None,
        approve=scheduler.verify_session if write else None,
        sessions=1 if write else 0,
    )
~~~

- 第一次分配须有独立审核且无历史，`head_sha256` 为 `None`。调度方须从已核实的固定任务重新确认草案。`allocation_sha256` 由 [allocation](../scripts/switch_concurrent_link.py) 绑定父分配、最后四笔固定账和服务审核。子授权要求同卡、同机、同启动时钟、同锁目录，上限等于此前的完整预留，截止不能超过父授权。单次可仅派发一场。无授权保持等待。
- 调度方独立保存返回的 `concurrent_head_sha256` 和 `fixed_sha256`。重启后提交同一子授权及最新已结清服务头。已有历史时缺头、换头或跨任务复用均拒绝。`max_sections=0` 不派发测试。服务首错保留实付，不自动重试。若多场调用被撤销，已结清的独立记录可能领先父账，必须先从受信调度方找回并核对完整前缀。启动后失去释放证明须先处理遗留资源。
- [父账](../scripts/switch_ascend_settlement.py)用已核实的子账累计实付替换上次金额，重复读同一头不会再次收费。固定四段与服务原账保持独立。后续质量阶段按父账含服务实付的剩余额度判断。首次只读看到的额外费用在写入复核前不能解锁质量。
- 完成时封存原件位置、独立授权及账本末项摘要。重放必须重新读取原始记录。质量合同加入完整服务结果摘要，质量开始时间必须晚于最后释放，租约和释放凭证均不得复用。业务标签待验时只报告公共题集结果。修改源码或审核输入后重建合同，不沿用旧许可。
- [反馈](../scripts/switch_large_feedback.py)保留各臂各并发档指标比、原因、实付和结论。稳定对照下确认退化时返回 `concurrent_veto`，该配置进入暂缓列表。只出现截断、超时或对照不稳时返回 `review_concurrent`，保留失败记录并复查归因。两种情况下都不能推荐该候选。

## 受管执行和重放

1. 用原来的 `joint rewrite preflight` 核对三臂完整权重、分词器、配置和容量。生产输入要求 `--verify-weights` 及所有布局检查通过。先从获准的服务清单独立取得三臂模型卡摘要。每项为稳定字段 `id, root, parent, max_model_len` 的规范 JSON 摘要。模型卡只校验服务别名，权重及实际设置必须另由工作进程提供。
2. 已生成工单时用 `python -B -X utf8 scripts/switch_loop.py joint rewrite concurrent extract "$PLAN" > "$REVIEW"` 提取该布局的独立审核输入。将其摘要与 `reserve` 结果核对。提取输入不等于批准。手工流程如下。

   在私有目录准备审核输入。别名文件只存三臂名到摘要的映射。时间参数使用已批准的整数秒。命令行仅供离线检查、冻结与回放，没有发请求或启动服务的选项。

~~~sh
python -B -I -S scripts/switch_concurrent_source.py "$ROOTFS" > "$FRONTEND"
python -B -X utf8 scripts/switch_loop.py joint rewrite concurrent review "$PLAN" "$ALIASES" --frontend "$FRONTEND" --session-s "$SESSION" --cleanup-s "$CLEANUP" --timeout-s "$TIMEOUT" > "$REVIEW"
python -B -X utf8 scripts/switch_loop.py joint rewrite concurrent replay "$PLAN" "$REVIEW" "$GRANT" "$PRIVATE_ROOT" --grant-sha256 "$GRANT_PIN" --head-sha256 "$SETTLED_HEAD"
~~~

3. 授权后的调度方需为这一协议单独分配 [Meter](../scripts/switch_ascend_lease.py)，绑定审核摘要、真实硬件、卡列表、额度和到期时间。使用与其他用卡任务共享的独占锁目录。每场先预留完整的单场时间乘卡数。调度方必须另行核实交接、排他性、外部硬截止和撤销机制，服务启动、预热、正式请求与清理均在同一笔授权内。
4. 受信执行方调用 [run](../scripts/switch_concurrent_host.py)。`approve(grant_pin, job)` 复查实际独占和当轮许可。`factory(arm, sample_sha256, hard_deadline_ns)` 返回尚未启动的句柄。该句柄的 `start()`、`state()` 和 `release()` 必须从真实工作进程取得[激活和恢复记录](../scripts/switch_rewrite_engine.py)，并提供本机 `base_url` 与 `model`。授权方负责在 Python 失去响应时也能按时清理。禁止从预期计划反填工作进程观测。生产路径不接收外部发送函数。
5. 默认一次结算一场。用相同冻结输入和有效授权接续时，先逐笔还原账本并核对回执。受控请求失败保留已付成本，停止当前对照。若启动、释放或落账证据缺失则冻结该分配，独立核对后才能处置。离线重放使用调度方独立保存的授权和账本末项摘要，核验每一笔链条。私有账本、服务身份和逐请求记录均留在 Git 之外。

## 离线证据与回退

在基线 `5a748da45` 上，单题探针无法发出完整语料，快筛要求的参考标签也不存在。新增测试能在内存中把预热和全部 357 行原文经 HTTP 分块解析送至私有回放。合成时钟覆盖两组四档共 48 场，前段退化的反例在第 24 场停止。篡改重复行身份、输入 token、早期账目或释放记录都会阻断验收。最终释放跨过时限时保留实际卡时并拒绝通过。

## 核实被测服务和工作进程

版本 `switch-concurrent/v4` 保留 v3 的逐请求收发、Rank 快照和四种请求顺序，并增加生成配置文件摘要、核心采样参数及服务端输出复核。旧版回执保留在原提交中回放，不能改标签后沿用。旧的固定批、快筛及质量验收分别保留。

在只读解包的官方镜像上运行[库存工具](../scripts/switch_concurrent_source.py)。工具只读文件，不导入框架。下表在[镜像登记表](../configs/switch_ascend_images.json)的基础上同时校验引擎、输入处理、采样、参数解析、路由和应用初始化。两版已在只读解包目录重算。升级清单后必须重新审核，不接受仅绑定旧路由的输入。不能用这些公开摘要代替本轮现场检查。

| vLLM Ascend | 核对文件数 | 源码清单摘要 |
| --- | ---: | --- |
| 0.30.0 | 23 | `f8e5b8a672a76fc25da9e033cbe7a483db88d5e35baf3bc49f556c384534a479` |
| 0.23.0 | 19 | `b1a906c842def597591e710e95c737c52df4d1c2c8bc1adaaac70fe3836da6c8` |

### 生成何时停止

- 按权重清单核对 `generation_config.json` 摘要及各模型自身的 EOS 列表，拒绝越界、布尔值、重复和遗漏。同一新模型的原生版和优化版共用一份列表。固定批和并发都显式传入 `stop_token_ids`。旧端沿用自己的列表。
- 前端核实送入核心的实际参数，要求 `ignore_eos=False`、主 EOS 在集合内、显式列表与有效集合相符、无额外字符串停止条件、生成上限一致。引擎内部可以调整顺序。原始请求和回放仍保留审核时的列表顺序。
- 首次遇到合法结束符即须结束。客户端和服务端各自从收到的 token 流计算输出摘要、数量、终止原因和末 token，按响应字节摘要配对。回放即使看到另一枚合法 EOS，也会因输出证据不符而拒绝。服务端复核只取内容，延迟始终使用客户端到达时钟。

### 请求顺序与归因

按物理行关联应用接收、调用 `add_request_async`、该调用返回、最后一个响应块发送完成这四种顺序。每段必须各自构成完整排列，提交的输入 token 摘要须匹配实际响应和冻结分词结果。只在本场引擎实例临时安装观察器，正常结束和异常清理均需恢复。不得写出请求 ID 和提示词原文。

按对照臂、并发度和同一重复轮次比较正式段，预热另验。报告 `request_order` 中各阶段的位置差异数、首个差异及两侧顺序摘要。行号和位置从 0 开始。即便顺序相同，也不能据此断言设备实际排批相同。发生截断或答案漂移时保留失败，先复查无补丁原生端的顺序敏感性，再结合调度记录和逐层对照归因。中断时未封存的片段缺少完整顺序证据。

两版 completions 路由都支持首块返回 `prompt_token_ids`，后续返回增量 `token_ids` 和汇总 usage。两版的调度间隔默认是 1，实际启动后仍要回读。MTP、流式合并或传输缓冲若使一个观测包含多个生成 token，标为 `unsupported_stream`，不能插值。0.23.0 即使开启详情也会省略值为零的缓存命中数。0.30.0 可以显式返回零。保留缺报次数，另查实际缓存配置。

### 内置服务的适用范围

1. [宿主](../scripts/switch_ascend_host.py)在首场租约前检查三臂的版本、镜像、权重文件快照、物理卡映射、配置和模型卡。只支持同机 Linux、DP1、显式 TP 与 PP、mp 后端、权重完整驻留 NPU、关闭前缀缓存和异步调度。内置模型卡的 id 和 root 都用模型绝对路径，parent 留空，长度取实际设置。生成的计划与账本留在私有目录。需要多副本或其他服务布局时先拒绝此路径，不能悄悄改为单副本计分。
2. [进程管理器](../scripts/switch_concurrent_process.py)用 spawn 启动每场独立的进程组。现场入口须能由子进程重新导入，主函数须受 `if __name__ == "__main__"` 保护。补丁工厂须能序列化，所有进程均可导入同一版 scripts。父子分别监控硬截止，父进程失联也会中止。外部调度仍须独立保证截止和独占。
3. [应用](../scripts/switch_concurrent_app.py)在子进程中重新核对镜像和模型，调用相应版本的官方 AsyncLLM 和 OpenAI 应用入口。只在本机回环地址的动态端口、观察器启用期间处理模型列表和 completions。父进程负责实际发送与计时，子进程用原始文件重建请求，封存时交叉核对每行输入和流式摘要。只经控制管道传递行标识和摘要。服务内的请求和响应仍含原文，需在隔离环境运行。
4. [工作进程检查](../scripts/switch_concurrent_workers.py)通过真实引擎的异步 RPC，核对空闲状态、每个 Rank 的实际模型、设备、配置、进程和源码。先读取未修改状态，仅对获准的新优化臂应用同一补丁。正式计时前后复查。撤销补丁后读取峰值和恢复状态，等待服务、引擎、子进程退出及进程组释放。无法确认恢复或进程退出时拒绝签发成功回执，调度方应隔离该分配并核查残留。
5. 已有自管服务可继续传入可调用的 `factory`。必须提供同进程服务对象供仓内观察器核验。只有内置进程管理器使用跨进程观测，任意外部句柄提供的同名方法不生效。禁止跳过固定批对照、授权回调或单独的服务结算。

### 生产调用约定

- 每个臂都用新进程。授权的服务管理器提供已就绪的同进程 FastAPI `app`、`engine_client`、运行在服务线程的 `engine_loop`、已核实的 `model_path`、`base_url` 和 `model`。控制线程独立运行。模型卡、监听端口和一份手写的激活字典不足以放行。只支持已有适配器能回读的配置，目前须关闭异步调度与前缀缓存。异步 HTTP 和引擎的异步调度为不同设置。
- [前端核验](../scripts/switch_concurrent_frontend.py)读取实际引擎类及 completions 处理器的来源，复查源码清单与生效参数。仅生产受管会话在内存中临时包裹当前应用的中间件。使用[观察器](../scripts/switch_concurrent_observer.py)的单一启用开关，默认关闭。不抢读请求。按段在进程内临时保留 SSE 响应字节，每条最多 2 MiB，每段最多 357 条。正式计时结束后逐条解析并清空，失败时丢弃。回执不保存正文。采集有内存与复制成本，尚需真机量化。按 SSE 正文字节摘要把每次客户端实际观测与服务端请求体和响应体配对，允许乱序完成，拒绝遗漏、重复、串到其他服务及额外流量。预热和计时分别核对。退出时恢复原处理链，若发现外部替换，保留外部改动并拒绝通过。
- [异步 Rank 核验](../scripts/switch_concurrent_ranks.py)通过同一 AsyncLLM 的 `collective_rpc` 运行已有只读 `inspect_rank`。在发送前和收尾后各查一次。启动记录 `before_sha256` 要取自同一工作进程启用处理前的 `state_sha256`。逐 Rank 核对源码、进程、设备、时钟域、并行坐标、实际配置和补丁。两个快照的激活摘要应独立新鲜。指定补丁时，审核命令增加 `--patch-sha256`，只允许新优化臂启用。纯配置候选保持无补丁。快照不能证明物理卡独占，仍由现场调度方核对映射及外部截止。
- 首错诊断在停止单请求时钟后、补发下一条前执行。核对输入 ID、输出长度和同一模型的答案稳定性。回执保留阶段、出错请求摘要、已领取和已完成数。多条共同超时且无法唯一定位时不猜行号。在途请求只做取消和清理，不能追加样本或复用半轮成绩。

### 失败样例和回退

基线 `614bba572` 在固定批要求结束符集合为 `[2,3]` 时，并发路径没有发送该集合，可能把 `[22,4]` 和 `[3,2]` 均记成正常停止。前者末尾不合法，后者在首枚 EOS 后仍继续生成。现在两者都拒绝。用本页首组命令复现客户端、服务端和回放反例。另用 `python -B -X utf8 -m unittest discover -s tests/switch_extras -p 'switch_ascend_handoff_cases.py'` 检查旧端交接。

`switch_concurrent_plan_cases` 在本地临时分片上对全部 357 行分词，分别按 16,384 和 16,128 上下文复核可行性、模型卡、审核与预留。两个候选不能串用。交接测试只提供索引，模型读取在该测试中单独替换。以上均无设备成绩。

基线 `9dfcb0f69` 在固定四段后总是停留于 `need_concurrent`。按本页离线命令运行 `switch_concurrent_link_cases`、`switch_concurrent_dispatch_cases` 和 `switch_concurrent_gate_cases`。本地测试使用真实账本代码及内存服务，检查一次派发后的剩余 47 场、旧账头、重复结算、跨任务复用和异常释放。成功转入质量的分支使用隔离的核验替身，CPU 账本不能签发生产通过。这里没有真机得分或加速结论。

基线 `e02c512b6` 可把内嵌 30 秒的计划按 31 秒另行审核，且独立服务缺测时仍可能产生一条正向经验。修复后拒绝时限漂移，相同反例回放为零条正向经验，负向记录仍会阻止复用。离线用例见 `Reserved`、`ConcurrentSelection` 和 `ConcurrentBudget`。顺序反例只交换两条记录的提交位置，其余阶段顺序相同。回放应报告提交阶段两处不同，不能由此判定优化是否有害。

基线 `6c119cc21` 在并发 1、第 3 条正式输入 token 被替换时，仍会发完 357 条正式请求。修正后，含 1 条预热在内共调用 4 次，2 条正式完成，下一条停止，结算和回放均保留 `input_drift`。见 `test_bad_third_measured_input_stops_at_four_calls_including_warmup`。这只验证停止行为，不表示实测节省了相同比例的卡时。

基线 `66cb1a5ff` 仍须由外部实现整套服务工厂。上方命令中的 `switch_concurrent_factory_cases` 覆盖授权和三臂预检，`switch_concurrent_process_cases` 在本地实际创建子进程，验证 357 行摘要、父子超时和失败清理。`switch_concurrent_app_cases` 和 `switch_concurrent_workers_cases` 在 CPU 上使用引擎与服务替身验证启动、空闲、撤销、异常和退出。启动失败、关闭失败和无法核实的 Rank 均不能出具通过证明。

尚未在真实 Linux 设备上验收进程组、引擎、服务、授权交接或开销。必须先按短样本核实所有权、工作进程、服务清理和精度，再比较性能。回退时停止本任务派发，确认观察器已卸载、服务资源已结清，必要时撤回此项独立提交。保留旧回执及对应提交，不修改官方框架。
