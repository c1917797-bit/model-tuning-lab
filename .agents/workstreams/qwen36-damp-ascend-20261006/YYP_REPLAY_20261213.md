# yyp 双线复核 · 2026-12-13

按版本复核。以下是历史回执索引，不授予设备使用权。原始文件留在受控主机。
[接管、数值和退出判定方法](../../skills/ascend-inference-tuning-loop/references/recurrent-takeover-and-replay.md)

## 保留 DeltaLog 的原始数值失败

在[旧 N16 的 B1 首步](delta_resume_20261130T143218Z/HANDOFF_DELTA_BF16_OUTPUT_FLOOR_AND_BOLE_TP4_03_START_20261201.md)，
1536 个 BF16 输出均为离 FP64 参考最近的可表示值。最优误差比 0.00307437
仍超过原阈值 0.00303。相同输入和返回契约下停止重跑此项，另查 FP32
状态首差。该下界只约束这一个输出，不能用后续其他版本的成功覆盖。

## Qwen3.8-27B 的 BOLE + DeltaLog

冻结比较为 BF16、vLLM / vLLM-Ascend 0.30.0、910B4 物理 2–5、TP4、
同输入 32768、固定输出 512、并发 32、原生 MTP1。两臂共用通用优化，
正式计时关闭 profiling 和额外观测。混合预填充走原生，纯解码按预算接管。
保持原 BF16、FP32、独立 FP64 和跨步判据，先验证 34 路逐 token 长程，
再做三轮配对。吞吐增益达到 15% 后才进入 GSM8K、HumanEval、MMLU
逐任务 smoke 和 full，关闭思考，max_tokens=2048，正常 EOS。报告两臂得分、
损失百分点及相对损失，沿用 ≤1% 的冻结约束。这里未指定两种单位何者用于判定。
优先核对本实验获准的评分协议。若无明文且两种判定冲突，保留两套结果，
暂不判通过。不得挪用 Qwen3.6 的双限约定。逐样本无损另行判断。

### 12 月 6 日 · L0 连续四步结构版

三轮均有效，34 路逐 token 与原数值门槛通过。表中为同轮候选相对原生的变化，
吞吐越高越好，时延越低越好。计时顺序与表中差值方向无关。

| 轮次 | 先运行 | 吞吐 | 平均 TTFT | 平均 TPOT | 平均 E2E |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | 候选 | −3.43% | +0.29% | +5.84% | +3.42% |
| 2 | 原生 | −4.14% | +0.71% | +7.01% | +4.26% |
| 3 | 候选 | −3.92% | +0.64% | +6.49% | +3.94% |
| 配对变化中位数 | | −3.92% | +0.64% | +6.49% | +3.94% |

结论为该实现性能未达标。保留三轮记录，后继版本单独计数。

### 12 月 8 日 · 成功接管的边界与组件回退

- 旧版 request-25 在第 490 个输出分歧。两臂均接受同一草稿，额外采样
  token 不同。后继 USFtjKP3 的 34 路各 512 个输出一致，四个 rank 在
  L0 的纯解码步 874、875 各替换一次，每个位置原生 GDN 调用为零。
  此结果覆盖这两个连续步，未证明全层或全程接管。
- 物理卡 5 串行重放 rank 2、3 的 L0 分片。每分片 19 对，114 行真实输入、
  相同的 103 个已接受 token 对应的深度，比较器为原生变长批量 GDN。
  递推耗时分别下降 10.79% 和 10.92%，但选态交接由 0.01902 / 0.01854 ms
  增至 0.09086 / 0.08890 ms，总区间中位数反而增加 15.93% / 15.39%。
  未提交公开状态。两个分片的独立数值判定均未通过，rank 2 的 BOLE BF16
  有 1 / 175104 个元素越界。保持原门槛，优先验证省去交接拷贝后的总区间。

### 12 月 9–10 日 · 设备参考失败与 v1.8 诊断

- 三节点 BS32 同输入，CPU 批量与逐行 FP64 最大绝对差为 0。设备日志报告
  double 转为 float。设备相对两份参考的最大绝对差均为
  `1.6211769127139064e-7`，结果为 `FAIL_DEVICE_EQUIVALENCE`。
  此实现维持 CPU 独立判定，V4 设备判定保持关闭。只有更改实现或运行栈后，
  重新绑定输入、源码和真实 dtype，并通过两项零差异检查才可考虑启用。
  组件时间不计为整模收益。
- 补丁版 `diagnostic_only=true`。32 组请求 ID 和请求哈希对齐，全部返回
  512 个 token，仅 23 组输出完全相同。最早分歧见 request-13、request-21
  的第 229 个 token，从 1 起算。192 份层秩计数中仅 L0 四份非零，各 185 步。
  按 16384 除以最早提交到最晚完成的秒数，候选 28.24、原生 107.49 tok/s。
  客户端返回 0，调度层 `native_exit.json` 记录 124。该次不能计入正式配对。
- 恢复顺序为先验证子进程退出、超时传递和设备回收，再核对同输入原生重复性，
  关联首差前的调度和真实接管事件。第 229 个 token 的原因待查，与旧版的
  第 490 个 token 分开处理。仅在原长程判据通过后重开该版本配对。

## 独立对照案例 · HYPIC

Qwen3.6-27B TP4，32768 输入、固定 1024 输出、并发 16，每臂 40 个热请求。
r2 交替顺序的三组吞吐变化为 +13.81%、+16.03%、+9.37%，算术平均 +13.07%。
可复用的是交错测量方法。该平均值不计入 Qwen3.8 的三轮中位数。

按目标机 UTC 记录，12 月 11 日写出 r2 三组摘要。12 月 12 日的 GSM8K
候选 v5 和 12 月 13 日的原生 v6 使用相同的数据、提示模板和评分器哈希，各答对
2/2，关闭思考、正常 EOS、上限 1024。原生 v5 遇到卡占用或无法核验，
v6 有评分文件但调度退出码为 143。分别保留评分与退出结果。两题抽测
不代表全量精度，此记录也不推断其他任务已完成。

## 原机回执索引

下列定位符相对各自实验根目录。按 SHA-256 复核，路径或内容不符时保留缺证状态。

| 实验 | 定位符 | SHA-256 |
| --- | --- | --- |
| 四步三轮 | `queue-BOLE-DeltaLog-Q2-active4-formal-C32-three-pairs-v4-metrics-off.64TMrwlD/INDEPENDENT.json` | `18d1e4de67b9d38fcb8a35cfd0bbda7188656dc286cd2d1e5a6594a06faabc02` |
| 两步长程 | `read-restored-real-dual-34-four-depths.20261208T0306Z/GENUINE_DUAL_34.json` | `80612b3b7f09322f3f1e6feb3cda4a6a22ebfff2b07beea56d591b3c90bed736` |
| 组件 rank 2 | `B15-L0-native-wide-versus-pinned.physical-5.cAzm5nmr/NATIVE-BOLE-114-RANK2.json` | `85296c58361cc409a3b4ae416909c9354ab05abd1432a8c151a940a9f7ea6fda` |
| 组件 rank 3 | `B15-L0-native-wide-versus-pinned.physical-5.cAzm5nmr/NATIVE-BOLE-114-RANK3.json` | `8fda2a98926e97d8c56591966564eaeaeba700e5b0b09e1d839c16e461e6f427` |
| 设备参考 | `v030-device-reference-batch-20261209/NPU_EQUIVALENCE_PHYSICAL2.json` | `68b27558c6bf3e11007ced0462122287ab71f01a6a2b734a1b27763539b019cf` |
| dtype 警告 | `v030-device-reference-batch-20261209/device-reference-watcher.log` | `e34ff2e3f4de904045053e1dcabd1d79e52638b0161b96f352dd74622bfd91db` |
| 原生诊断 | `native-v030-c32-20261209-rerun-2-direct/CLIENT_RESULT.json` | `64506bf39189167ba61c634db89c5542ac8ace543aeed459ded3edb0c7b8e464` |
| 补丁诊断 | `allgdn-v18-c32-patched-timed-loop-1-1796851863938035110-direct/CLIENT_RESULT.json` | `0041d12e3926daa69e149745a9141e74e674c89e8e94c58b49bb5b0cfbfcc772` |
| 补丁退出 | `.main-state/tp4-allgdn-v18-c32-patched-timed-loop-1-1796851863938035110.z579off2/native_exit.json` | `a4ed321616056f1ec4b83920db1111e47f86654a9d8e8907d9f99f392afa4eda` |
| HYPIC 三组 | `hypic-paper-tp4-c16-40x1024-three-pairs-r2-20261211.whqO8IZt/screen-repeated-summary.json` | `55ad22279c4145d44ad61419d81e8b79c63a1feb513b99491651d06a746c1a5f` |
| HYPIC 候选抽测 | `quality-smoke-cand/gsm8k.smoke-cand.summary.json` | `c3ca23b5f642bc63e4b9d5982ee6a622e28abfd0c60975d5a020fe04c96c7aa8` |
| HYPIC 原生抽测 | `quality-smoke-native/gsm8k.smoke-native.summary.json` | `72c77b2acf63662dcfd293e021b5205452e638e225c58f69285d404fe2c9844e` |
| HYPIC 原生退出 | `.main-state/tp4-hypic-qc-gsm8k-smoke-native-v6.nw1vig34/native_exit.json` | `eba7f8406ccdf8743984a33f9cb48312534351739c130ac5148a7f5250b0ca27` |

补丁诊断的逐请求与路由复核在 `continuation-48h-20261208T201427Z` 下进行。
设置 `LC_ALL=C`，按上表原生、补丁顺序展开两个目录的 `request-*/receipt.json`，
对 `sha256sum` 的完整输出再做 SHA-256，得到
`c376f7aab86e2781f38fe22f3e49ac18ce1696804854893bae8debc1b241b14b`。
按相同方法校验 `allgdn-v18-c32-patched-timed-loop-1-1796851863938035110-ranks/*.bin`，
得到 `190e57148e836a4d393fa14e402e1617b4abcaa65e235bcf6c0aa9bcc0df4f86`。
逐请求按 `key` 和 `request_sha256` 配对后比较 `output_token_ids`，用本版本
计数文件首两个小端 uint64 读取总步数和混合步数。
