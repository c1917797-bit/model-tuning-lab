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

## 受管执行和重放

1. 用原来的 `joint rewrite preflight` 核对三臂完整权重、分词器、配置和容量。生产输入要求 `--verify-weights` 及所有布局检查通过。先从获准的服务清单独立取得三臂模型卡摘要。每项为稳定字段 `id, root, parent, max_model_len` 的规范 JSON 摘要。模型卡只校验服务别名，权重及实际设置必须另由工作进程提供。
2. 在私有目录准备审核输入。别名文件只存三臂名到摘要的映射。时间参数使用已批准的整数秒。命令行仅供离线检查、冻结与回放，没有发请求或启动服务的选项。

~~~sh
python -B -X utf8 scripts/switch_loop.py joint rewrite concurrent review "$PLAN" "$ALIASES" --session-s "$SESSION" --cleanup-s "$CLEANUP" --timeout-s "$TIMEOUT" > "$REVIEW"
python -B -X utf8 scripts/switch_loop.py joint rewrite concurrent replay "$PLAN" "$REVIEW" "$GRANT" "$PRIVATE_ROOT" --grant-sha256 "$GRANT_PIN" --head-sha256 "$SETTLED_HEAD"
~~~

3. 授权后的调度方需为这一协议单独分配 [Meter](../scripts/switch_ascend_lease.py)，绑定审核摘要、真实硬件、卡列表、额度和到期时间。使用与其他用卡任务共享的独占锁目录。每场先预留完整的单场时间乘卡数。调度方必须另行核实交接、排他性、外部硬截止和撤销机制，服务启动、预热、正式请求与清理均在同一笔授权内。
4. 受信执行方调用 [run](../scripts/switch_concurrent_host.py)。`approve(grant_pin, job)` 复查实际独占和当轮许可。`factory(arm, sample_sha256, hard_deadline_ns)` 返回尚未启动的句柄。该句柄的 `start()`、`state()` 和 `release()` 必须从真实工作进程取得[激活和恢复记录](../scripts/switch_rewrite_engine.py)，并提供本机 `base_url` 与 `model`。授权方负责在 Python 失去响应时也能按时清理。禁止从预期计划反填工作进程观测。生产路径不接收外部发送函数。
5. 默认一次结算一场。用相同冻结输入和有效授权接续时，先逐笔还原账本并核对回执。受控请求失败保留已付成本，停止当前对照。若启动、释放或落账证据缺失则冻结该分配，独立核对后才能处置。离线重放使用调度方独立保存的授权和账本末项摘要，核验每一笔链条。私有账本、服务身份和逐请求记录均留在 Git 之外。

## 离线证据与回退

在基线 `5a748da45` 上，单题探针无法发出完整语料，快筛要求的参考标签也不存在。新增测试能在内存中把预热和全部 357 行原文经 HTTP 分块解析送至私有回放。合成时钟覆盖两组四档共 48 场，前段退化的反例在第 24 场停止。篡改重复行身份、输入 token、早期账目或释放记录都会阻断验收。最终释放跨过时限时保留实际卡时并拒绝通过。

尚待验证真实服务版本的 token 返回能力、实际工作进程与调度方接线、精度、吞吐、显存和可释放性。若服务只给文本片段，应保留不支持原因并另验逐 token 观测方式。新入口默认不执行，不修改运行时。回退时停止派发、核清已持有的资源并撤销本次独立提交，保留私有失败记录。原有固定批量、快筛及默认关闭的 Monkeypatch 不变。
