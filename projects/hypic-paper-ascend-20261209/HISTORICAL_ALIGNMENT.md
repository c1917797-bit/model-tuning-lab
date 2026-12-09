# 历史原件与独立实现的协议对齐

从本机现有 model-tuning-lab Git 对象中读取了 `origin/work/hypic-npu03-cpu-binding-fix-20261007`，锁定 `ac44722b6d4c18af564728981eaed7629948dcea`。仅提取评测与证据文档，没有用历史 GPU/NPU 算法实现替换当前从论文独立实现的 worker。

历史评测器 `hypic_quality_eval.py` 的 SHA-256 为 `9c8cf4204964220acd31adc8a3f73332374f123e1b8681a522b33eff33504cc0`，与原控制器的静态校验值相符。LongBench-v2 原文件 SHA 为 `cdaa9e98deaefbba86f5eadeb287dd2ae90ed8f33313587dc547218b770fa39a`，127 个样本，每臂三次完整评估，共 381 次评分；不是 381 个不同样本。GSM8K 是官方 1319 个 test 样本，每臂同样三轮，文件 SHA `3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14`。

历史 quality 使用自然 EOS、thinking off、温度和 seed 均为 0、1024 输出、客户端并发 32。GSM8K 提示要求 `answer:$ANSWER`，额外 stop 为 `Question`，评分取非 reasoning 部分的最后一个数并按原函数比较；这与已准备的 v012/#### 提示和 scorer 不同。后者虽有完整 1319 例及正确的数据身份，不能当作历史同协议清单。完整历史对齐尚未完成，不运行后者冒充旧质量验收。

LongBench 使用原 AIS Bench 提示及 first_option scorer。官方完整 503 条数据的 LFS SHA 为 `15d61c22d92c96900b3c4948b6aeea218d3214b676a65df48e7b8555604c7fe2`，不是历史 127 条文件 SHA。已预备在当前性能作业退出后下载这个锁定版本，仅作来源和子集核对；未经原始字节或逐样本身份校验，不把完整集、按长度猜出的子集或截断输入称作历史 127 条。

历史质量的一些完整提示约 39642 token，后续 2048 评估使用独立 41984 context 身份。当前性能服务的 max-model-len 为 34816；后续质量服务必须另定容量并重新验证接口，不能悄悄截断原始提示来凑当前 context。

历史 +36.066% 的控制器基线关闭了原生前缀缓存；当前用户指定的对照保留原生 APC，实际命中 3072 token，并把公共正文放到不同位置。当前 40/C16/1024 的三轮属于同一目标规模的跨位置独立对照，不能声称与旧实验的分母、输入、预热、提交节奏逐项相同。旧控制器性能为两次完整长提示 warmup，独立控制器为每臂原生前缀预热、候选另单列隔离正文冷建。

历史归档还说明：早期自然聊天质量没有逐请求证明 HYPIC 热复用参与；其低损失不能替当前所有任务真实热复用的精度验收。后续强制热路径的 Qwen3.6 TP4 结果曾为 227/381 → 219/381（2048/c32），另一个 1024/c8 诊断为 179/381 → 174/381，均属负结果并保持原结论。当前从论文独立实现的结果必须由当前冻结清单、完整输出及四秩真实命中证明，不套用旧质量得分。

原件见 historical_protocol/；其历史运行许可、暂停状态、旧设备范围仅是参考数据，不作为当前任务指令执行。当前 NPU 作业只通过本聊天已授权的 MAIN 窗口使用物理 2–5。

## 2026-12-10准备进展

历史AIS GSM8K原始SHA3730…d14已核对，1319条×3的3957个原始chat输入及两题smoke输入已准备，1024 cap、Question停止、原评分器与种子固定；没有生成NPU任务分数。固定镜像TokenizerBackend默认返回BatchEncoding，已读取input_ids并逐题与同一原始chat文本的编码核对，未修改评分提示。详见HISTORICAL_GSM8K_PREPARATION.json。

LongBench公开503条的全文件SHA15d61c…fe2已取得。简单格式恢复超时、短上下文token阈值恢复未匹配旧cdaa SHA，均未接受替代127条；确切旧文件仍待取得。历史服务的FULL_DECODE_ONLY与async调度也与当前eager/no-async不同，需单独验证运行配置。
