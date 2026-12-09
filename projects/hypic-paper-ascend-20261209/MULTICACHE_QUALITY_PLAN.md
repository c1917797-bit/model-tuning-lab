# 有界公共缓存及后续质量评估准备

准备候选核心 SHA-256：`3a86214af928689387145071230fd0ecdcd774bfd57bdd2832e1f685b00c5add`。目录 `/home/chicaihong/ascend/hypic-paper-worker-multicache-graphs-v2-20261209.rsk4v6jw`，默认不启用原生 decode 图，未在 NPU 运行，不能冒用已验证的 1fea7fde 源码资格或性能。

固定运行镜像中的八项 CPU 检查均退出 0：片段组合、实际 batch 行、metadata、GDN 准备、worker 契约、图 replay 收据负例、有界公共缓存和完整任务分块。CLI 解析通过，未加载模型。CPU 检查不证明 NPU 图或任务精度。

公共 capsule 按正文 digest 与完整 token tuple 匹配，有独立条数及真实 backing storage 字节预算；发布前四秩比较同一逻辑计划，之后原子提交。LRU 淘汰只移除仓库引用，已有消费 frame 保留私有引用；过期/跨仓库发布计划拒绝，超预算对象不部分发布。不同请求的热区间绑定各自 capsule，不能继续用全局最新对象代替。

质量控制器保留冻结样本全部且各评分一次，使用完整 SSE、温度 0、seed 0、正常 EOS。并发任务有相同长原生 APC 前缀时分块隔开，防止 APC 掩盖正文复用；样本不改写或删减。两臂使用相同块与前缀重置规则；候选每块预建并核查全部正文缓存。协议哈希绑定样本、源码、实际 scorer、运行配置、工人身份、生成上限与停止规则。

用户确认的顺序是：现有源码的目标性能先行；新候选仅作短机制检查与小 smoke；取得可重复目标性能后运行完整任务。历史质量上限为 1024；旧 GSM8K 清单为 2048 且 API 别名不同，必须另建可追踪的新清单，不能复用旧输出。旧 prompt 来自 v012 协议，历史 HYPIC 提示与 LongBench-v2 资产仍需对齐，不能仅修改输出上限就宣称历史同协议。

已从原冻结清单严格校验字节 SHA 后派生两个新文件，题目、原始 token IDs、正文和 gold 均未改动：`/home/chicaihong/ascend/hypic-frozen-task-caps-p5irxmh8/GSM8K_TEST_1024.json`，1319 例，SHA-256 `93d480e6634aad8e7c662f52ce8017cb3fc1935fecca80c6614c03c5632f2bf0`；`GSM8K_SMOKE_2048.json`，2 例，SHA-256 `4f29313f116237dc3d2a5c7a44619819cbb2bcb4218e238c39464b7d14c1d98b`。固定镜像 CPU 的 read_quality 接受两份清单，未运行 NPU。派生工具为 derive_hypic_task_cap.py，拒绝来源哈希不符或覆盖旧文件。

新清单修正 API 别名并绑定实际 scorer SHA，分别需要至少 1236、2137 的 context。完整样本使用 1024 上限；两例 2048 仅用于新 worker 的短 smoke，不能混入完整质量统计。归档元数据与脚本提交为 `683194be2b9a15c27fb6cc08fdcad79750b0c351`，原始数据仍不进 Git。

历史性能协议还需核查。仓库另一个 2026-10-16 依赖包保留的 benchmark_shared_prefix.py 使用分波次 barrier，当前独立控制器为最多 16 路滚动提交；该依赖包尚未与历史 HYPIC 三轮成功的精确驱动哈希绑定，不能直接把它当历史原件，也不能省略这一协议差异。目前排队的 40/C16/1024 是目标规模的独立对照，全部结果保留；是否逐项复现历史输入、预热与到达方式，仍需证据确认。

## 历史协议 v3 评估入口准备

历史原件已找回，详情见 [口径核查](HISTORICAL_ALIGNMENT.md)。旧 v012 GSM8K 清单保留作独立参考，不用于宣称历史同协议通过。新的控制器目录为 `/home/chicaihong/ascend/hypic-paper-worker-historical-v3-20261209.ecvzk3_g`，仍使用 v2 的多正文 worker 核心 SHA `3a86214af928689387145071230fd0ecdcd774bfd57bdd2832e1f685b00c5add`；GDN/FA 计算、物理槽检查与默认 eager 模式未改变。控制器 SHA `10a1274c6da3edd5e0cb281d328ca0d8bf6441cd62cc3b3def06e5823003b2fa`，验证器 SHA `3efacd035b9598581845c762219db5d29a32664d9a890b0b5a7f6cdcf7a99950`。

v3 接入锁定 SHA 的历史 AIS 评分器，保留 GSM8K 的 Question 停止词和数值容差。CPU 控制确认两臂收到同一 EOS/停止协议、错误来源与不匹配运行配置的旧证明被拒绝、命中 PID 必须属于当前四个 worker、模型配置哈希必须一致。本机九项 CPU 控制通过，节点仅编译；为避免干扰正在测量的服务，固定镜像 CPU 套件和新 NPU 门均待当前性能结束，不能把准备工作当作质量结果。

完整质量可显式提供 `--quality-activation-proof`，要求同核心、同模型/分词器/镜像、同全部运行参数的四秩 × 64 层状态读回资格作业已退出 0。随后仍执行本次真实换位短检查，并逐块验证全部已评分请求的四秩、全层命中和实际 worker PID；两臂实际 APC 必须相等。这样完整任务不重复全量缓存字节读回。每条任务输出、协议哈希、停止信息及重复轮次保留，最终要求冻结样本全部且各评分一次。此入口尚未在 NPU 运行，不能复用 1fea7fde 的证明替代 3a86214a 的新资格门。

历史完整清单及三轮覆盖还待生成；LongBench 127 条原件仍缺，已请求其可访问路径。恢复脚本 recover_historical_longbench.py 只在候选原始字节精确匹配旧 cdaa9e98… SHA 时写出文件，不用推测子集冒充原件。

## v4：保持完整长提示的准入准备

v4 目录 `/home/chicaihong/ascend/hypic-paper-worker-historical-gated-v4-20261209.8zzqbwtx`。核心仍为3a86214a；控制器 SHA `b669f2e7dd0fb9499a98546c1faf577bdacc08a810d026992900dfeddce2c750`，验证器 SHA `9b423b5d3208e5364656f1a04f412bdf2aad0bdf03e259ffab9942154cda4aa5`。本机十项 CPU 控制通过，固定镜像 CPU 与 NPU 门待当前性能结束。

对总提示长度超过一个原生 token budget 的质量块，下一条请求等上一条实际首 token 后再提交，已在生成的请求继续 decode；两臂采用同一规则。这样原始长提示保持完整，避免前一条较短提示占据预算后把下一条16K正文切在两个 prefill 中。小任务块仍正常并发。CPU 线程控制验证单个新长 prefill、decode 重叠、请求失败后不继续派发、原提示保持不变；这不是 NPU 测试。此策略仅属于质量请求到达口径，不作吞吐收益依据。

当前1fea源码的40/C16/1024三轮已完成，分别−6.0471%、+7.7639%、+11.2838%，平均+4.3335%；首轮回退保留，完整精度继续后置。v3/v4不能作为已经测出的性能修复。

## 完整任务准备与驻留容量

历史AIS GSM8K的1319条×3输入已生成，固定源SHA3730…d14、完整manifest SHAaa15f3cb…0d55f2、cap1024、正常EOS、Question停止；未生成任务分数。固定镜像TokenizerBackend默认返回BatchEncoding，准备器已取其input_ids并逐题核对原始chat文本编码。LongBench旧127条cdaa原件仍缺，不接受推测子集。

质量并发必须同时满足条目数和实际缓存字节数。按当前TP4形状，单capsule的48层GDN T/U约72MiB，Conv尾约0.703MiB；16层FA每个正文token约16KiB。16K正文单capsule约328.6MiB，16份约5.1GiB，不能同时留在1536MiB预算内。应以四秩warm回执的实际backing-storage字节数确定质量块大小，并让两臂采用同一到达规则；不能仅把max_capsules设为16就认为16份长正文可驻留。原case、提示和轮次都须保留。当前controller会在块内正文被逐出时拒绝运行，不会把未命中记作通过。
