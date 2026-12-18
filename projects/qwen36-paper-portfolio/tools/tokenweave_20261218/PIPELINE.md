# TokenWeave 在 Qwen3.8-27B 上的两流验证

本实验承接[归约分区及串行成本](README.md)。按[本周协议](../../../../.agents/INFERENCE_GOAL.md)独立检查 Q32、Q64。两档都要求 BS32 同时放行、每请求固定 512 个输出 token。以下混合步实验证据仅针对 Q32。

## 论文假设和适配

[图 7b 和 §4.1](https://arxiv.org/pdf/2505.11329v5#page=6)要求把两个分片的通信和计算交错。对每一层的输入上下文，第一段的输出投影完成后，通信流立即做归约、残差相加及归一化。计算流继续第二段。每个消费者只等待本片的完成事件。

| 通信流 | 同时可运行的计算 |
|---|---|
| 第 1 片投影归约和 AddNorm | 第 2 片输出投影 |
| 第 2 片投影归约和 AddNorm | 第 1 片 GateUp、SwiGLU、Down |
| 第 1 片 Down 归约和 AddNorm | 第 2 片 GateUp、SwiGLU、Down |
| 第 2 片 Down 归约和 AddNorm | 第 1 片下一层 QKV 或 QKVZ |

Hopper 上的 Multimem 归约融合不适用于本机。实现保留原始 HCCL 和昇腾 AddNorm 算子，按已发现的 12 个区间切分整行，恢复下一层归一化输出、残差与输入投影后才执行 BA、RoPE、KV 写回或递推。两次归约顺序在四个秩一致。注意力和 GDN 仍以原序全批执行。实现范围是投影到下一层输入投影的计算通信流水。不能把它等同于原文全部硬件特性或端到端复现。

## 实验路径

- 原机根目录沿用[混合批记录](../mixed_q38_20261218/README.md)的 R 和 D。相同的模型、BF16、TP4、vLLM 和 vLLM-Ascend 0.30.0、原生 MTP1、APC、FULL_DECODE_ONLY、8064 行预算、32K/512、BS32。yyp 的 910B4 物理 2–5 对应逻辑 0–3。通过 MAIN 逐阶段互斥。禁止携带原机输入、激活、权重或日志到其他主机。
- 采集轮只用原生返回值，截取第 17、35、48、55 个混合步的第 3、2、19、14 层。实际行数依次为 7184、7200、7722、7218。每处 19 份张量元数据，全部校验文件权限、输入摘要、形状、秩和对应服务迭代，原机留存约 17 GiB。计量输出仅 20/32 条与旧 A 全等。该轮没有接管，诊断拷贝改变调度，不计入性能。
- 回放入口为 [tw_pipeline.py](tw_pipeline.py)。原生整块必须重现同帧服务记录。先看两流与分片串行的输出投影、两次归约、两次归一化及其残差、GateUp、SwiGLU、Down、下一层输入投影，共 11 项。逐位比较 BF16 且要求有限。验证归约时克隆输入以保留原投影，任一秩失败则拒绝该切点计时。
- 对合格切点，在 NPU 上另做原生、两段串行、两段双流的 2 组预热及 8 组交替顺序对照。归约为原位，逐次复核三项对外输出。计入行收集、恢复、通信、层间同步及计算，排除索引预生成、记录加载和验证。各组取四秩中最慢耗时。校验路径的事件区间含等待、克隆及归一化，只作依赖检查，不能作为实际隐藏通信的时长。完整区间与原生的差额才决定是否有局部收益。
- [原文算法 1](https://arxiv.org/pdf/2505.11329v5#page=16)的原切点只测试符合归约区间条件者，另列对齐到 12、192 整行的适配。接入时预设接近中点的 12 行对齐切点。禁止把四个样本中各自最快的数值拼成预期整模收益。

## 四卡实测

服务采集 `q38tw-frame03.RBT4Om1Z`。独立回放 `q38tw-pipe02.nxa3J9SC`。四秩在 4 个真实层与形状上审计 13 种组合，两流、串行的 11 项数值均与同帧原生一致。所有组合的每次计时也核对了三项输出，8 对 × 13 共 104 对中流水都快于未分片的对照。下表只列整模要用的预设切点，数值为 8 个最慢秩耗时的中位数，单位 ms。

| 步与层 | 行数 | 首片 | 未分片 | 两片串行 | 两流 | 相对未分片耗时降低 |
|---|---:|---:|---:|---:|---:|---:|
| 17、3 | 7184 | 3600 | 13.430 | 15.117 | 12.443 | 7.35% |
| 35、2 | 7200 | 3600 | 13.268 | 14.987 | 12.330 | 7.07% |
| 48、19 | 7722 | 3864 | 14.345 | 16.169 | 13.311 | 7.20% |
| 55、14 | 7218 | 3612 | 13.245 | 15.029 | 12.413 | 6.28% |

四项中位数之和从 54.287 ms 降至 50.497 ms，局部耗时下降 6.98%。预设切点两种执行顺序下的配对节省中位数都大于 0。若四个样本能代表 68 个步内全部 63 层，且节约全部传给墙钟而没有其它开销，则约省 4.06 s。与单轮原生达到 +30% 所需的 28.58 s 相差很大。该推算没有纳入 Python 分派、显存峰值、等待或调度变化，实际整模需另测。

### 保留的失败

1. `q38tw-frame01.nx9ITltR` 把映射按序号索引。发现后按原启动器、启动标识与专属目录核对，只停止本次采集，退出 124。改用最小步号。
2. `q38tw-frame02.BdnSHzfk` 额外保留中间激活，申请 276 MiB 时显存不足。改为逐项复制到原机主机内存，没有放宽 0.94 的显存预算。
3. `q38tw-pipe01.6lwoCUoE` 在初始化后才准备自定义算子路径，AddRmsNormBias 缺少分块函数。新入口在 torchrun 之前绑定原镜像的 custom_transformer，并在设备初始化前执行原生环境准备。

## 整模挂接边界

[独立插件](tw_live.py)只对 Q32 实际混合步的已知 FX 运算链生效。混合步的行数须为 7168–8064 范围内的偶数，且预填充请求长度中至少有一项大于 256。最后一层、纯解码、纯预填充及不符合的步保留原生。目标为 0–62 层。通过实际权重地址、参数、TP 组及操作顺序核对入口。将输出投影到后继输入投影之间的链整体延迟到取得第 2 个 AddNorm 权重时，在两个流上按片执行，再接回原 FX。不得把占位符送入其他算子。保持原生图和请求释放方式。

独立回放使用 tw_weave.py。整模使用 [tw_stream.py](tw_stream.py)，相同的依赖和数值运算，提早释放在跨流上已登记的临时张量。校验版本逐层独立重算同输入原生，检查三项边界输出，另列跨服务自由调度 512 token 的结果。任一秩报告位差，停止后续性能入口。计时版本关闭同帧重算和逐步检查，保留首个生效步回执。

## 整模阶段的恢复入口

校验作业为 D/tw36 的 `q38tw-live01`，清理和独立审核通过后才允许 `q38tw-clean01`。以原机 R 下同名唯一作业的回执为准。若入口校验或调度失败，先按作业号及启动标识查终态。禁止从“在排队”推断“已经上卡”。本次正式配对尚为 Q32 0/3、Q64 0/3，未启动任务精度评测。

## 在授权机器上复核

按[通用入口](../mixed_q38_20261218/README.md)读取 R、D、HELPERS、ADMIT 和 CONFIG。将本目录的脚本及配置与 mp_run.py、audit_mix.py 放进新的私有目录。保持 0–3 的逻辑映射，脚本只允许 TP4。每段各用唯一标签，等上一段退出并查验 SHA256SUMS。下面示例中 C 和 T 是两次独立调度生成的完整证据目录。每个新作业都要重新核对租约和资源。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
python3 -B mp_run.py plan "$HELPERS" frames.json
python3 -B "$ADMIT" --config "$CONFIG" --wait-seconds 1200 tp4 "$CAP_TAG" -- \
  timeout -k 90s 1800s python3 -B "$PWD/mp_run.py" run "$HELPERS" "$PWD/frames.json"
(cd "$C" && sha256sum --quiet -c SHA256SUMS)
python3 -B tw_inputs.py "$C/candidate" > "$CAP_TAG-plan.json"
pin=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["plan_sha"])' "$CAP_TAG-plan.json")
python3 -B "$ADMIT" --config "$CONFIG" --wait-seconds 1200 tp4 "$PIPE_TAG" -- \
  timeout -k 45s 600s bash "$PWD/pipeline_owner.sh" "$EXACT_IMAGE_PY" "$C/candidate" "$pin"
(cd "$T" && sha256sum --quiet -c SHA256SUMS)
python3 -B audit_weave.py "$C/candidate" "$T/results"
```

复用采集时核实 C/candidate/site 中两份插件的哈希。原始 C 位于 R/q38tw-frame03.RBT4Om1Z，T 位于 R/q38tw-pipe02.nxa3J9SC。T 使用 D/tw35 经修正的环境入口，不能使用 tw33 的首次失败版本。四帧各自选择的 12 行对齐切点必须有完整原生对齐与实际重叠区间证据。服务端先以 verify.json 作同输入逐层核对，审核成功才可以在新目录用 measure.json。B 取各次不同的作业目录，P 是该次配置。通用审计遇到不同服务的 token 差异会写出报告并返回 2，不可忽略差异。只有形成完整报告且通过独立核对的结果才可作为单轮诊断。正式配对另按本周协议执行。

```bash
python3 -B mp_run.py plan "$HELPERS" "$P"
python3 -B "$ADMIT" --config "$CONFIG" --wait-seconds 1200 tp4 "$TAG" -- \
  timeout -k 90s 1800s python3 -B "$PWD/mp_run.py" run "$HELPERS" "$PWD/$P"
(cd "$B" && sha256sum --quiet -c SHA256SUMS)
rc=0
python3 -B audit_mix.py "$HELPERS" "$P" "$B" > "$TAG.json" || rc=$?
test "$rc" = 0 || test "$rc" = 2
python3 -B audit_live.py "$B" "$TAG.json"
```
