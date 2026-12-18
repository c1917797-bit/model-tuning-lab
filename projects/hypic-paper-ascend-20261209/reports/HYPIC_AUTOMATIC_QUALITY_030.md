# 自动多前缀 HYPIC 插件的精度验收

**总体任务分数达到既定相对损失 ≤1% 的标准。命中后的长回答逐 token 一致性未通过。** 这是同位置公共前缀的工程验证。[HYPIC 论文](https://arxiv.org/abs/2607.01299)还包含跨位置的非连续片段、边界修复与冷段并行。当前报告不能证明完整复现这些机制，也没有覆盖开启原生 APC 和 MTP1 的 BS32 场景。

[独立 wheel 使用方法](../HYPIC_AUTO_QUICKSTART.md) · [本版本三轮性能与 35 条功能验证](HYPIC_AUTOMATIC_PREFIX_030.md) · [题单重建方法与历史结果](HYPIC_SHARED_PREFIX_QUALITY_030.md)

## 版本和模型核验

- 2026-12-18 在 yyp 的 4 张 910B4 上执行，物理 2–5，逻辑 0–3。服务用 vLLM 0.30.0+empty、vLLM-Ascend 0.30.0、Qwen3.8-27B BF16、TP4、FP32 递推状态。两组均关闭原生 APC 和 MTP，启用分块预填充、异步、FULL_DECODE_ONLY。最大长度与批预算 40960。A 为本机当天同环境的未改原生结果，B 安装并加载 `hypic-prefix 0.2.0.dev1`。以服务 argv、基础环境、请求、模板、判分器、wheel 和日志交叉核对。原生与候选分时完成。
- 服务目录为 `/home/chicaihong/ascend/qwen38-runtime.gnYVlVHs/model`。性能、多检查点与本次精度均加载同一目录。实读 18 个权重分片，逐项核对 ModelScope 固定版本 `1098534ab5d7220ea0f4a6b9f07bb03729a79c1d` 的文件清单。将 [Qwen 官方权重](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0) 18 项按文件名排序，用小写摘要、两个空格、文件名及 LF 拼接，SHA-256 与原机清单相同。`Qwen3_5ForConditionalGeneration` 是[官方配置中的架构类名](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json)。
- 另测无插件白名单、不指定文档和追踪目录时，原生 `vllm serve --help=all` 自动出现 `--enable-hypic`。实际四卡 B 组使用隔离安装目录，并保留服务已有的插件白名单后追加 `hypic_prefix`，启用追踪以便逐条复核。未改宿主安装。
- 启动记录 `hauto-B-qa01.gKi8VbUa`，自然结束时间 12:55:42 UTC。帮助命令 `hauto-cli01.7aZfne9Q` 于 12:56:17 UTC 退出。两份设备结束记录均显示四卡无占用进程。

## 三轮任务分数

来自现有项目的 LongBench v2 重建 127 题。每臂先试跑前两题，然后同进程按同一顺序跑三轮，实际并发上限 16，temperature=0，seed=0，关闭 thinking，正常 EOS，最多 1024 token。每轮输入 2967281 token。沿用已有选项判分器，截断和无法提取的回答均保留在分母。两题试跑不计分。381 次是同一题单的三轮，不能当作 381 道独立题。没有参考方已核验的原始有序名单。

| 轮次 | 原生 A | 插件 B | 损失百分点 A−B | 相对损失 (A−B)/A | 对转错 / 错转对 | A / B 达上限 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 57/127，44.88% | 59/127，46.46% | −1.57 | −3.51% | 4 / 6 | 68 / 64 |
| 2 | 54/127，42.52% | 56/127，44.09% | −1.57 | −3.70% | 4 / 6 | 69 / 71 |
| 3 | 54/127，42.52% | 57/127，44.88% | −2.36 | −5.56% | 5 / 8 | 68 / 67 |
| 汇总 | 165/381，43.31% | 172/381，45.14% | **−1.84** | **−4.24%** | 13 / 20 | 205 / 202 |

B/A 为 1.0424，按未舍入分数计算。选项有 53 次变化，结束类型有 45 次变化，无法提取选项分别为 7、8 次。easy 为 63/129 → 62/129，下降 0.78 个百分点，相对损失 **1.59%**，该子集单独超过 1%。hard 为 102/252 → 110/252，提高 3.17 个百分点，相对损失 −7.84%。两组达到上限的回答均超过半数，不能认定 7 次净增答对源自算法。

## 把命中与任务分数分开

按 B 的实际调度模式匹配同题 A。四秩各自核实调度、首次回读、恢复与槽位换代。按模式分组是事后诊断。

| B 路径 | 计分次数 | A 答对 | B 答对 | 说明 |
|---|---:|---:|---:|---|
| 直接原生 | 28 | 8 | 9 | 未建档，未恢复 |
| 计算并保存状态 | 351 | 157 | 163 | 当前请求仍计算原前缀 |
| 实际恢复 | 2 | 0 | 0 | 首轮重复了试跑题 0、1，均恢复 16384 token |

真实命中仅 2/381，复用 32768/8901843 个输入 token（0.37%）。后两轮零命中。含试跑的自然阶段每秩共发布 353 次，累计写入有效载荷约 98.04 GiB，只恢复 2 次。累计字节量不等于峰值占用。低复用流量首先应限制无收益建档，避免为每条一次性长输入复制完整状态。

## 强制命中的 8 个长回答

保留原始问题，前置公共材料填充到 32768，先建一次 16384 token 公共前缀，随后并发 8。各秩均确认 8 次恢复。两组提取的选项相同，均只答对 1 题。A 有 8 条截断，B 有 7 条截断，题 101 在第 890 个 token 自然停止。**完整输出相同 0/8**。提取的选项一致不能作为序列等价证据。

| 题目索引，从 0 计 | 首个不同 token，从 1 计 | A / B 输出长度 |
|---:|---:|---:|
| 55 | 300 | 1024 / 1024 |
| 118 | 274 | 1024 / 1024 |
| 107 | 192 | 1024 / 1024 |
| 30 | 3 | 1024 / 1024 |
| 83 | 204 | 1024 / 1024 |
| 13 | 21 | 1024 / 1024 |
| 88 | 93 | 1024 / 1024 |
| 101 | 98 | 1024 / 890 |

优先复核第 30 题的第 3 个 token。在实际预填充边界、请求顺序和同一后缀下保留原生计算，比较采样前 logits、GDN 递推、卷积与 KV 的首个差异。仅有搬运前后读回相同，不能证明原生整段与切分计算数值等价。35 条短答和检索虽然全部 ID 对齐，不能抵消以上长程失败。

## 复核与复跑

```bash
D=/home/chicaihong/ascend/qwen36-resume.61jWrLqC/execution-20261202T131927Z/continuation-7d-20261217T090302Z/hypic-c16-v030.ij5eJbRr
R=$(dirname "$D")
V=/home/chicaihong/ascend/qwen36-resume.61jWrLqC/model-tuning-lab/projects/hypic-paper-ascend-20261209/validation
W="$D/auto/u01/wheels/hypic_prefix-0.2.0.dev1-py3-none-any.whl"
A="$R/prefixqa-A-02.sn0zORjP"
B="$R/hauto-B-qa01.gKi8VbUa"
(cd "$A" && sha256sum --quiet -c "$D/quality38/$(basename "$A").evidence")
(cd "$B" && sha256sum --quiet -c "$D/qaauto/$(basename "$B").evidence")
python3 -B "$V/audit_hypic_auto_quality.py" "$A" "$B" "$W" "$D/qaauto/active.json"
```

要重新生成服务入口，沿用独立的新验证目录和资源检查。使用 `python3 -B "$V/stage_hypic_030.py" quality "$V" "$NEW"`，将 run_auto.sh、prefix_quality.py、prefix_longbench.py、prefix_active_check.py、历史评分器和已批准的 model、manifest.json、data.json、127.json、8 题 active.json 放入同一验证目录。按实际主机镜像与许可窗口更新入口，先核对 `prefix_quality.prepare` 生成 127 题及有序摘要。复用同条件 A，B 使用新的作业名称。不将原机请求或张量带出该机。脚本与原始判分器均独立于 wheel。

| 证据 | SHA-256 |
|---|---|
| 原机权重清单 | `3ebc83ee545cc54cb2558d805802d4a4e9da42c316d1b248846debee545b99c9` |
| auto/weight-readback01.txt | `a4ea4c5d0b881fa43ea90b218e23d8ae4897db5ef672f9ccb1b184e6b0bbe0ff` |
| A 证据清单 | `fa59f9d3887ed280286ca84b854aa43eb0fce44be224b2bc4ac18d6c8641b61a` |
| B 证据清单 | `b639efb27966ea0dacebfce710b36858613392c8734da682cd7b87f66468ced3` |
| qaauto/qa01.json | `7b85029aaa7989e1601f4b7e3797b51d53c38f490912916f40044d7495965665` |

原有参考涨幅的双向容差检查因结果高出 2.16 个百分点而未启动精度作业。保留该次未放行回执 `06b1`，按独立工程验证要求另记超过上界的结果。独立精度、审计、CLI 和权重核对的回执依次为 `06c4`、`06b4`、`06da`、`06e2`，完整前缀为 `exec-000000000000`。精度、长程数值和参考涨幅三项结论独立。
