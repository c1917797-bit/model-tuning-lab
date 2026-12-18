# HYPIC 从论文到 Ascend 的独立实现

[自动前缀版原题与长回答复核](reports/HYPIC_AUTOMATIC_QUALITY_030.md) 总体分数 43.31% → 45.14%，381 次仅两条自然命中。单列 8 条长答全部命中，完整相同 0/8。

[自动多前缀插件安装](HYPIC_AUTO_QUICKSTART.md) · [0.2.0.dev1 性能与证据](reports/HYPIC_AUTOMATIC_PREFIX_030.md)。独立 wheel 加 `--enable-hypic`。热前缀 C16 三轮 +38.06%，120 条完整长序列中 45 条一致。以下旧版报告请按各自提交重建。

[精度报告和复现命令](reports/HYPIC_SHARED_PREFIX_QUALITY_030.md) 单列原题、强制命中长回答和只答选项诊断。dev2 实际命中后 22 道短答与原生逐 token 相同，8 道长回答均出现差异。

[同位置 16K 公共前缀实现](monkeypatch/hypic-prefix/) · [性能报告与复现](reports/HYPIC_SHARED_PREFIX_030.md)。Qwen3.8 / 0.30、TP4、32K 输入、C16，MTP 与 APC 均关。正常 EOS 三轮 +34.56%，固定 1024 的新版三轮 +36.27%。

[Qwen3.8 / 0.30 恢复历史 C16 配置的一对实测](reports/HYPIC_V2P2_C16_030.md) 输出吞吐 +35.79%，完整输出 0/40 一致。

**当前交付**　[运行代码](monkeypatch/v2p2/) · [独立验证报告与复现命令](reports/HYPIC_V2P2_VALIDATION.md) · [归档与复核工具](archive/v2p2/)

Qwen3.8 / 0.30 / MTP1 的[独立插件](monkeypatch/hypic-ascend/)和[本次复验](reports/HYPIC_V2P2_RELOAD_030.md)已归档。旧版的 +38.04% 只对应 0.23 特定异步热文档负载。0.30 两条热文档均命中，首 token 更快，输出一致性失败。下文早期版本记录只对应当时状态。

本目录是实验候选，默认不注册插件、不修改原生模型。公式从论文推导；官方 redai-studio/HYPIC 仅作工程与逐层诊断参考。

- 论文：<https://arxiv.org/html/2607.01299v3>，§4.2–4.4、§5。
- 官方参考：<https://github.com/redai-studio/HYPIC>。
- 独立数学实现：hypic_reference.py、ascend_gdn.py；实际 worker 在 worker/。
- worker 核心源码身份：1fea7fdef2a8d3b1e33ac6fb4cba492901eaeed87675c883588802d6e92177c3。

## 实现关系

GDN 对固定 post-Conv K/V、gate 和 beta 的片段是仿射状态转移 S_out = T S_in + U。冷路径分别用单位初态和零 V 求 T、零初态和真实 V 求 U；跨原生调度块按 T_next T_prev、T_next U_prev + U_next 组合。热路径计算前缀及 seam 8 行，应用片段 T/U，计算 query，保留 FP32 私有状态到提交，并把 Conv4 最后三行及实际 SSM 槽写回原生库。

全注意力保存局部位置下的 K/V，将 K 的实际旋转维度按位置差重旋转后写入请求页，V 不变；请求当前 Q、边界及 query 在真实上下文执行。正文深层隐藏态来自独立预填充，存在上下文近似误差，最终必须用任务评估判断。

混合 worker 按准备后的 InputBatch 顺序映射请求，用真实页表、槽、逻辑位置建立紧凑输入；原生 decode、prompt 尾块和 HYPIC prefill 可在同一 forward 内执行。返回原生 runner 前恢复采样行和逻辑计数。资格模式贯穿后续 prompt 尾块、混排 decode 和槽迁移，直到真正执行纯原生 decode，逐层核验缓存哈希链。热计算使用 frame 拥有的元数据绑定，最终提交仍重新读取并检查实际设备槽。

## 已测结论与待测范围

Qwen3.6 BF16 27B，64 层（48 GDN、16 FA），固定 vLLM-Ascend 镜像，TP4，物理 NPU 2–5。原生 cache block 必须为 1536，使 GDN 与 FA 共享原始池的逻辑页字节布局匹配。测试保留原生 APC；32K 两臂实际原生前缀命中均为 3072 token，每个候选热请求另跳过 16376 个正文 token。

- 当前混合版本通过 32K C4 的 1024 条四秩 × 64 层状态写回与原生续算收据。
- 两道 GSM8K smoke 两臂均为 2/2；完整任务精度未测。
- 早期 C1、32K、64 输出三轮吞吐平均 +14.41%，范围仅 C1。
- 旧混合版本 C4、64 输出纯性能约下降 10.1%，保留为负结果；当前优化版 C4、固定 64 输出三轮吞吐分别提升 32.6866%、38.6665%、39.0306%，平均 36.7946%；三轮实际四秩命中和 APC3072 均通过，退出 0。
- 历史 40 请求、C16、1024 输出的 +36.066% 尚未复现；C16/16 请求/256 输出已有单轮筛选，完整任务未测。
- 整段缓存要求正文完整位于本次 prefill；跨调度块的正文复用、多个 capsule 的并发任务评估及分布式冷 scatter/combine 仍待实现或验收。

原始输出不进 Git，位置、源码、协议和收据 SHA-256 见 SOURCE_IDENTITY.json 和 EVIDENCE_INDEX.json。不得用资格读回计时或 CPU 插桩结果作正式性能结论。

## 复验入口

CPU 检查需 PyTorch，仓库根执行：

```sh
PYTHONPATH=worker:. python3 check_chunk_composition.py
PYTHONPATH=worker:. python3 check_batch_plan.py
PYTHONPATH=worker:. python3 check_batch_metadata.py
PYTHONPATH=worker:. python3 check_gdn_preparation.py
PYTHONPATH=worker:. python3 check_worker_contracts.py
```

真实 NPU 入口为 worker/run_vllm_hypic_activation.py，必须通过当前授权窗口的 MAIN 准入启动；窗口、物理映射、冻结 manifest、镜像与模型身份都要新鲜核对。资格与性能分别使用新证据目录。性能用同源码资格目录传入 --activation-proof，关闭全量读回后筛选；稳定收益后再开展完整任务精度。默认受控纯文本 eager，不代表通用生产插件。

后续 C16 的两个预算资格未通过全请求命中门：29400 为 9/16，32768 为 6/16，均保留失败记录。按固定 native 调度的 1536 对齐与零块停止分支，30000 已完成16/16全命中、4096条收据；关闭读回后的C16固定256单轮吞吐+40.2560%，目标40/C16/1024三轮已完成（见下方完整结果）。原生 decode 图候选保存在 candidates/native-decode-graphs-v1，六项 CPU 检查通过、NPU 尚未运行，默认不开启。详见 [下一步图模式资格计划](NATIVE_DECODE_GRAPH_PLAN.md)。

C16 新阶段详见 [资格与纯性能记录](C16_STAGE.json)。新准备的多正文有界缓存及质量控制器在 candidates/multicache-graphs-v2，八项固定镜像 CPU 检查通过、NPU未运行，不替换已验证 worker。其后续完整任务评估遵守性能先行顺序。

目标40请求/C16/1024三轮已完成，吞吐变化−6.0471%、+7.7639%、+11.2838%，平均+4.3335%，按两臂总墙钟汇合+3.7327%。240条SSE均完整输出1024token并保留APC3072，480条四秩实际命中票独立复核通过，退出0；首轮回退原样保留。当前尚未形成稳定目标收益，未复现历史约36%，完整精度继续后置。详见 TARGET_1024_STAGE.json。

混合FA提交合并候选707bff的11项固定镜像CPU控制已通过，原生同输入NPU探针正在既有MAIN等待单卡；没有替换已测worker。历史AIS manifest准备器保留原始chat token IDs、固定源SHA、1024 cap和3次重复，尚未生成或运行完整任务。
