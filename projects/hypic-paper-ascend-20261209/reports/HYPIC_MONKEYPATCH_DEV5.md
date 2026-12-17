# HYPIC 0.3.0.dev5 独立 monkeypatch 的安装、卸载与验证

## 结论与适用范围

| 问题 | 独立判定 |
|---|---|
| 能在原生安装上另装 monkeypatch 并撤销吗 | **通过**。实测组合为 yyp 上 vLLM 0.30.0+empty、vLLM-Ascend 0.30.0、Qwen3.8-27B BF16，物理 2–5 映射逻辑 0–3。 |
| 旧版第 22 个输出的错误解决了吗 | **限定通过**。缩小复用范围后，两个单流 32K/512 样本均与原生逐 token 一致，第 22 个 ID 为 11451。原 v2p2 跳过整段多层计算的做法仍被拒绝。 |
| 冻结 BS32 下能否按无损优化交付 | **未通过**。34 条流完整结束，22 条一致。计量请求中只有 1/32 复用首层 RMSNorm，投影复用与整层跳过都为 0。 |
| 能否宣称正收益或复现 38.04% | **不能**。正式配对 0/3，未进入精度集。历史 [v2p2 验证](HYPIC_V2P2_VALIDATION.md) 使用不同模型、负载、版本和调度。 |

需要安装时直接看[使用方式](#使用方式)。留存的 wheel 是验证包，默认关闭。生产服务应继续使用原生 MTP1。

## 使用方式

在已安装 vLLM、vLLM-Ascend、CANN 和 torch_npu 的 Linux NPU 推理环境中，另装一个 Python 插件，仍使用原生 `vllm serve`。保留原来的服务命令与镜像。只想看挂接方法时读 [plugin.py](../monkeypatch/hypic-ascend/hypic_ascend/plugin.py)，实际投影复用在 [projection.py](../monkeypatch/hypic-ascend/hypic_ascend/core/projection.py)。默认关闭。该版本面向隔离验证。

1. 先安装开源框架。新机器按 [vLLM-Ascend 0.30 安装说明](https://docs.vllm.ai/projects/ascend/en/v0.30.0/getting_started/installation.html) 选择设备匹配的官方基础环境。yyp 已有 vLLM 0.30.0+empty 和 vLLM-Ascend 0.30.0 的原生安装，复用该环境。同系列 post 版本须另行审阅，当前未声明兼容。
2. 在运行 `vllm` 的同一 Python 环境中执行下列命令。读取本地 wheel 的 SHA-256，安装过程不会解析、更新或替换框架依赖。

```bash
python -m pip show vllm vllm-ascend
echo '6bdea04dc2e0e19df1dee9ba84fa9b49e9805db32db75d710183317706c9df66  hypic_ascend-0.3.0.dev5-py3-none-any.whl' | sha256sum -c -
python -m pip install --no-index --no-deps ./hypic_ascend-0.3.0.dev5-py3-none-any.whl
# 如果已有 VLLM_PLUGINS 白名单，保留原插件及 ascend，并追加 hypic_ascend。
if [ -n "${VLLM_PLUGINS:-}" ]; then export VLLM_PLUGINS="$VLLM_PLUGINS,hypic_ascend"; fi
HYPIC_ENABLE=0 hypic-ascend doctor
HYPIC_ENABLE=0 hypic-ascend check
```

`doctor` 可检查实际 Python、框架路径、版本、白名单和入口。若运行环境把 VLLM_PLUGINS 设成了空字符串，请先取消该变量或显式填写完整白名单。`check` 还检查关键接口和上游源码指纹。它们不产生模型命中。若用源码构建，在 setuptools 和 wheel 已安装的环境进入插件的 pyproject.toml 所在目录，运行 `python -m pip wheel --no-build-isolation --no-index --no-deps . -w dist`。重新构建可改变 ZIP 时间戳，部署前另核对源码摘要。

3. 在**启动服务之前**声明可共享的公开文档。公开文档保存为 JSON 整数数组，使用服务的 tokenizer，不包含隐私内容或对话历史。复核可采用[合成样本生成方法](HYPIC_ASCEND_PLUGIN.md#没有原机器文件时生成公开样本)。单独打开开关不会把任意请求当作共享文档。

```bash
export HYPIC_ENABLE=1 HYPIC_MODE=projection HYPIC_VERIFY=1
export HYPIC_PUBLIC_SHA256="$(hypic-ascend digest --tokens public-ids.json)"
test "${#HYPIC_PUBLIC_SHA256}" -eq 64
export HYPIC_RECEIPTS="$(mktemp -d)"
echo "$HYPIC_RECEIPTS"
# 以下设备对应 yyp 既有隔离容器，其他环境应按本机实际获准设备映射填写。
export HYPIC_PHYSICAL_NPUS=2,3,4,5
export VLLM_USE_V2_MODEL_RUNNER=0 VLLM_WORKER_MULTIPROC_METHOD=spawn
export HCCL_DETERMINISTIC=true TORCH_DEVICE_BACKEND_AUTOLOAD=0
: "${MODEL:?set MODEL to the local Qwen3.8-27B BF16 model directory}"
vllm serve "$MODEL" --host 127.0.0.1 --port 8000 --served-model-name qwen38-27b \
  --dtype bfloat16 --tensor-parallel-size 4 --seed 0 --max-model-len 33280 \
  --max-num-batched-tokens 8064 --max-num-seqs 32 --gpu-memory-utilization 0.94 \
  --enforce-eager --no-async-scheduling --enable-chunked-prefill \
  --enable-prefix-caching --mamba-cache-mode align --enable-prompt-tokens-details \
  --enable-logging-iteration-details --mamba-ssm-cache-dtype float32 \
  --kv-cache-dtype auto --language-model-only --additional-config '{"enable_cpu_binding":false}' \
  --speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":1}'
```

4. 服务就绪后，在同一主机的另一终端预热，再发普通请求。仅当完整公开片段的 ID 匹配且当前批次满足条件，才尝试复用。拼接文本可能改变分词，建议先用相同的 ID 序列。下列请求文件来自合成样本生成步骤。

```bash
hypic-ascend warm --url http://127.0.0.1:8000 --model qwen38-27b --tokens public-ids.json
for name in auto shift; do
  curl -fsS -H 'Content-Type: application/json' --data-binary "@$name.json" \
    http://127.0.0.1:8000/v1/completions
done
```

5. 在第一终端打印的目录里核对 `worker-{rank}.json`、`projection-{rank}.jsonl`。每秩都要有正确的 `mode`、进程和源码身份，预热的 `admitted=true`，真实请求的 `event=hit`、`verified=true`、`exact=true` 及实际参与的模块和行数。HTTP 200 本身无法证明命中。验证会计算同批次原生投影用于逐元素核对，不能用该开销推算线上提速。未验证模式不提供逐值证明。

6. 完整回退时先关闭自己的服务，以 `HYPIC_ENABLE=0` 重启同一个原生入口。彻底撤销时从白名单移除 hypic_ascend，并执行 `python -m pip uninstall hypic-ascend`。独立 `pip --target` 部署只需撤掉该目录在服务环境中的 PYTHONPATH，重启原生服务。已挂接进程需要重启才能恢复。

## 工程隔离验收

yyp 原生镜像内原本就有两个开源发行包，按 [vLLM 插件机制](https://docs.vllm.ai/en/latest/design/plugin_system/) 发现 `vllm.general_plugins`。加载时只有 `HYPIC_ENABLE=1` 才包装当前进程的 `NPUWorker.load_model`，模型创建后绑定本 worker 实例的执行方法。未注册新平台、模型或 vLLM 启动命令。接口版本与模型形状仍有约束，完整源码指纹为 `9fa75d60e0dfb59c0edf230a440ed3ec54a44373e47f5aa94feb58dde625b54c`。

- 专用临时虚拟环境继承已装框架。安装前、安装后和卸载后比对 vLLM 的 3090 个文件、vLLM-Ascend 的 1991 个文件、发行版信息及注册入口，排除 Python 字节码缓存。文件与入口一致，关闭时原方法保持不变，启用后只包装一次，重复注册不会嵌套。测试见 [verify_plugin_install.py](../validation/verify_plugin_install.py)。
- wheel 共 24 个文件，其中 19 个 Python 文件全部归属 hypic_ascend，其余为本包的元数据。没有上游框架、启动器、权重、评测代码和站点注入脚本。实际 TP4 测试使用同一 wheel 的独立安装目录。未重装系统框架。
- 设备号不再写死在运行时。可用 `HYPIC_PHYSICAL_NPUS` 检查物理顺序，设备分配由服务外的原生调度器或容器负责。
- 本轮保持 v2p2 归档不变。0.30 的 `projection` 保留每一行原生卷积、GDN、注意力、MLP 和 MTP1 状态，部分块只尝试复用首层逐 token 的 RMSNorm。完整等长块才尝试复用该层的 BA 和 QKVZ 投影。`HYPIC_MODE=v2p2` 为重现旧近似路径的实验选项，不能按无损模式使用。0.23 未重做本版完整设备验收。

## 第 22 个 token 的定位

留存 `hypic-origin22.Yatn2m6h` 对照使用 32768 个输入、24 个输出、原生 MTP1 和同一份公开 512 行片段。额外观察程序只属于验证目录，生产 wheel 不包含它。位置从 1 起算，前 21 个输出一致。第 22 个输出的两个未归一化分数如下。

| 运行 | ID 11451 | ID 10661 | 选中 |
|---|---:|---:|---:|
| 原生 | 22.375 | 21.25 | 11451 |
| 旧版 v2p2 | 8.5 | 26.125 | 10661 |

四秩在留存的第 0 层输入投影采样点上原生和旧版相同，同层注意力输出在接缝、文档后首行和本块末尾已不同。第 1 层投影和第 3 层全注意力 V 也已不同。孤立预热时的正文隐藏状态依赖前文，位置修正不能恢复这部分信息。该定位说明误差早于采样，未把所有差异归到单一内核。

| 修订 | 观测和处理 |
|---|---|
| dev2 | 切小 QKVZ 投影，四秩在第一个短样本分别出现 451、303、385、378 个不同元素。部分差异位于公开正文外，弃用该切法。 |
| dev3 | QKVZ 仅在完整等长块复用，短输出虽相同，位置 112 的测试中 rank 2 的 BA 投影第 85 行有 1 个值差 0.001953125，保留拒绝。 |
| dev4 | 将未命中的 BA 行合并并补齐。32K 请求的 512 个输出 ID 已对齐，但 rank 2 的门控投影仍有 8 个元素不同，首个差异在第 3080 行，最大绝对差 0.001953125。未通过。 |
| dev5 | 部分命中帧保持两次投影原生形状，仅对首层无残差输入归一化做复用。完整同形状的帧才接入缓存的投影。每次替换都和相同输入的原生完整结果逐字节比较。 |


## 整模真实结果

单流验证在相同 TP4 服务内使用关闭复用的请求作对照。原生 MTP1、BF16、FP32 SSM、同步 eager、chunked prefill、预算 8064、最大序列数 32。短样本复用时的序列长度为 640 和 688，分别移动到偏移 80、112。改动文档最后一个 token 的负例没有命中。三组各 8/8 输出一致。

| 样本 | 与原生相同的输出 | 首层 RMSNorm 复用行数 | 首层 BA 和 QKVZ 各复用行数 | 跳过整层行数 |
|---|---:|---:|---:|---:|
| 32K，512 行片段 | 512/512 | 512 | 0 | 0 |
| 32K，16K 片段 | 512/512 | 16384 | 8064 | 0 |
| 32K，BS32，32 条计量请求合计 | 20/32 条完全相同 | 256 | 0 | 0 |

16K 文档位于输入的 `[3264,19648)`，三个交集依次为 4800、8064、3520 行。中间一帧完整覆盖，故可复用投影。四个 rank 各自逐字节比对完整帧，按逻辑行去重。两份长输出使用相同原生对照，序列摘要均为 `30f9f973b04000a72e201df4036eb25e32e22c55e6041a465920e2189e264b02`。

### BS32 只做了正确性诊断

使用 `d822f49d6d28fd33dc73e0217e925518044a928a898277006b63a4ea68b3ab99` 冻结输入包。两臂各 2 条预热、32 条计量，均为 32,768 输入、512 输出。两臂各观察到 185 个实际 32 请求、64 行的 MTP1 纯解码步。逐流对比以相同输入请求为键，忽略到达顺序。两条预热输出都对齐。最早分歧在 `request-13` 的第 30 个输出，原生 271，插件 2193。该请求没有直接命中。唯一命中的计量请求 `request-31` 输出全部一致，四个 rank 被替换的完整 8064 行归一化结果与原生逐字节一致。未据此排除间接调度影响。

| 运行 | 输出 tok/s ↑ | 平均 TTFT 秒 ↓ | 平均 TPOT 毫秒 ↓ | 平均 E2E 秒 ↓ | 全批墙钟秒 |
|---|---:|---:|---:|---:|---:|
| 原生 A1 | 107.442 | 49.3273 | 187.562 | 145.172 | 152.492 |
| 开启 HYPIC 和逐值核验 B | 109.238 | 49.3321 | 181.952 | 142.310 | 149.984 |
| B/A1 − 1 | +1.67% | +0.01% | −2.99% | −1.97% | −1.64% |

**此表仅供定位，不能归为插件净收益。** 时间来自两份单独运行的原始流式回执，候选有额外预热、逐值核验和日志。吞吐用 16,384 个输出除以首个提交到末个完成的墙钟，时延统计 32 条请求的均值。请求的发出和返回顺序有差异。计量完成后服务退出码为 0，进程组清空，候选 stderr 有 Python 资源跟踪器报告 6 个共享内存对象待清理的告警，不能据此推断泄漏持续存在。

### 原生重复性

在 B 之后，使用与 A1 相同的原生入口与冻结输入重做 A2。三次实际运行的运行时标识摘要同为 `7d50b1931a71628dd0dc788fd078f47ce6fd33dc0c7505904385a178457f99ee`。A2 未安装候选，实际 185 个 BS32 纯解码步，32 条计量请求均有 16,128 个原生 APC 命中。

| 对照 | 34 条流完全一致数 | 最早差异，位置从 1 起 | 32 条中首 token 返回次序相同数 |
|---|---:|---|---:|
| A1 与 A2 | 24 | request-13 第 30 个，271 → 2193 | 4 |
| A1 与 B | 22 | request-13 第 30 个，271 → 2193 | 2 |
| A2 与 B | 20 | request-23 第 40 个，20 → 22 | 2 |

原生重复运行复现了 A1 与 B 间的首差。不能把这处差异单独归因给 HYPIC，也不能用原生波动豁免插件。两次原生输出完全相同但 B 有差异的 5 条是 `request-00`、`14`、`17`、`22`、`23`。这五条均未直接命中。三次客户端提交时间跨度分别为 A1 3.265 ms、B 3.941 ms、A2 3.223 ms。`request-13` 在上述三次的首 token 返回顺序为第 8、14、19。返回顺序与实际服务端批次位置需要分开取证。当前没有证据把首差定位到某个算子。

A2 吞吐 110.521 tok/s、平均 TTFT 49.3678 秒、平均 TPOT 177.811 ms、平均 E2E 140.229 秒，全批墙钟 148.243 秒。以 A2 作参照，B 的差值依次为 −1.16%、−0.07%、+2.33%、+1.48%。原生 A2 相对 A1 的吞吐变化已达 +2.87%，大于 B 相对 A1 的 +1.67%。换参照后差值方向改变，无法得出稳定收益。没有把任意一臂选为通过基准。

下一步可在独立诊断中绑定请求到服务端每步实际批次、位置、MTP1 接受长度和首差前 logits，优先检查上述五条。先做相同调度的原生对照，再对同样调度开关插件。诊断不替换现有冻结输入和正式并发协议。

### 省掉的计算有多少

固定的 16,384 个共享前缀中，原生以 896 为块，已经复用 16,128。每条只剩 256 行共享尾段。计量中实际复用 256 / (32 × 16,640) = 0.0481% 的**首层归一化输入行**，没有跳过任何 GDN、全注意力、MLP 或解码步。混合预填充和解码帧由原生处理。这里没有把 0.0481% 当成时间占比。即使每个请求都复用相同尾段，也只涉及首层的 1.54% 输入行。相反，未命中路径可能付出设备回读、同步与查找开销。

若以 A1 的墙钟时间为基准，吞吐提高 15% 要至少省 19.89 秒，提高 38.04% 要至少省 42.02 秒。现有命中没有提供能节省这个量级时间的证据。先弄清原生重复性，随后在同一冻结输入上测量仍未被 APC 覆盖的关键路径。保留独立插件入口，不把缩小复用范围后的样本通过宣传为原算法带来的加速。

## 在 yyp 重做验证

以下展示本次路径。重新执行时仅使用仍在授权期的 MAIN，若窗口已变，重新核对物理映射、计划、输入和挂载。旧目录可以只读复判。示例中的测试工具与安装包分开。先在临时环境中重做安装验收，检查安装前后和移除后，运行服务则使用单独的安装目录。

```bash
A=/home/chicaihong/ascend
P=$A/qwen36-resume.61jWrLqC
E=$P/execution-20261202T131927Z
R=$E/continuation-7d-20261217T090302Z
N=$A/vllm-ascend030-runtime.ZmIQP1Jk
cd "$P/model-tuning-lab/projects/hypic-paper-ascend-20261209"
V=$PWD/validation
W=$R/hypic-plugin-engineering/iso05/wheels/hypic_ascend-0.3.0.dev5-py3-none-any.whl
test -f "$W" && sha256sum "$W"
D=$(mktemp -d)
(
    set -e
    cd "$D"
    export ASCEND_RT_VISIBLE_DEVICES="" HYPIC_ENABLE=0 TORCH_DEVICE_BACKEND_AUTOLOAD=0 HF_HUB_OFFLINE=1
    "$N/exact-image-python" -m venv --system-site-packages --without-pip verify
    "$N/exact-image-python" -c 'import os,sys;del os.environ["PYTHONHOME"];os.execv("verify/bin/python",["verify/bin/python","-B",*sys.argv[1:]])' "$V/verify_plugin_install.py" "$W"
)
export HYPIC_SITE=$R/hypic-plugin-engineering/iso05/site
export HYPIC_PLAN=$R/hypic-v030-native-c32.nRyY1PyH/native/ENTRY_PLAN.json
PYTHONPATH="$HYPIC_SITE" HYPIC_ENABLE=0 "$N/exact-image-python" -m hypic_ascend.cli check
export MAIN_ROOT=$R
bash validation/run_yyp_plugin.sh strict
# 使用上一步新打印的 evidence_dir 作为 EVIDENCE。以下命令只复判留存目录。
EVIDENCE=$R/hypic-strict05.EfVgnRKH
python3 -B validation/audit_projection.py "$EVIDENCE"
```

`strict` 按原 8064 分块。两种 32K 长请求共用同一条关闭复用的原生对照，每次清空原生 APC，保持同一进程内的授权文档缓存。逐值检查覆盖被替换模块的**完整帧**，包括仍重算的行。逐 token 检查覆盖整个输出。其余层沿用原生执行，没有独立转存全部层的 KV 和递推状态。仅凭这里的通过不能推断任意输入、调度、热更新或关闭逐值验证后的无损性。更换模型时重启服务并重新预热。

可选的 `trace` 仅用于定位旧算法的首差。建立单独的观察器目录后使用同一 MAIN 入口，它在本地回环服务打开调试接口，只输出短定位帧。不要在对外服务或正式计时中加载。

```bash
export HYPIC_TRACE_SITE=$(mktemp -d)
O=$HYPIC_TRACE_SITE/hypic_observer-1.dist-info
mkdir "$O"
cp validation/hypic_observer.py "$HYPIC_TRACE_SITE/"
printf 'Metadata-Version: 2.1\nName: hypic_observer\nVersion: 1\n' > "$O/METADATA"
printf '[vllm.general_plugins]\nhypic_observer = hypic_observer:register\n' > "$O/entry_points.txt"
bash validation/run_yyp_plugin.sh trace
```

### 独立检查 BS32

本节使用目标机现存的调度入口、冻结请求、流式客户端和判定器。它们不在 wheel 内。原生服务按同一套参数启动。额外的 256 行公开片段预热只用于候选命中诊断。完整诊断保留逐值校验，不能计为三轮中的一轮。下列复判无需 NPU。

```bash
F=$E/qwen38-c32-frozen-tokens.json
U=$E/qwen38-v030-c32-admission.a2UKXhD5
J=$R/hypic-v030-native-c32.nRyY1PyH
C=$R/hypic-stage34b.qElUOlaA
python3 -B validation/audit_hypic_34.py --self-test
python3 -B validation/audit_hypic_34.py "$J" "$C" "$F" "$U" \
    --source-sha256 9fa75d60e0dfb59c0edf230a440ed3ec54a44373e47f5aa94feb58dde625b54c
```

重跑时，在有效窗口内通过 `main-device-stage.sh` 串行独占 2–5 卡，使用唯一的新目录。先验证安装和 `strict`，然后启动下面的两臂。使用新的两条路径替换上面的 J、C。脚本会检查现有目标机的绑定、版本与路径，不能作为任意机器的通用启动器。

```bash
(
  set -e
  unset HYPIC_SITE HYPIC_PLAN HYPIC_TRACE_SITE HYPIC_ENABLE HYPIC_MODE HYPIC_VERIFY HYPIC_PUBLIC_SHA256 HYPIC_RECEIPTS HYPIC_PHYSICAL_NPUS
  export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
  bash "$R/main-device-stage.sh" hypic-reference timeout -k 90s 3000s python3 -B "$R/hypic-v030-native-window-v2.py"
  bash "$R/main-device-stage.sh" hypic-probe timeout -k 90s 3000s python3 -B "$V/projection_c32_yyp.py"
)
```

独立判定器核对输入摘要、SSE、HTTP 结束、输出 ID、APC、MTP1 实际宽度、四秩身份与命中数、服务退出。退出码 0 代表本次输入输出一致且存在经验证的计量请求复用，1 表示证据错误，2 表示输出差异，3 表示未证明计量请求接管。仅当输出一致且有实质命中后才允许以相同条件关闭校验开展性能配对。精度集等待三轮吞吐提升中位数达到 15%。

### 原生重复性与证据索引

```bash
A2=$R/hypic-repeat05.rzB2Slvo
python3 -B validation/audit_hypic_aa.py "$J" "$A2" "$C" "$F" "$U"
for path in "$EVIDENCE" "$J" "$A2" "$C"; do
    (cd "$path" && sha256sum --quiet -c SHA256SUMS)
done
```

任意两臂输出不一致时，重复性复核保留非零退出。原始请求、输出、模型与凭据留在受控机器。SHA-256 对应各自目录的 `SHA256SUMS` 文件，可用于确认同一批回执。

| 内容 | yyp 目录名 | 摘要 |
|---|---|---|
| 第 22 个输出的定位 | hypic-origin22.Yatn2m6h | `b4f3dda87d91731fb6fee97982a8c147307ecf52fddeb121bf8b67be29ecf3a9` |
| dev2 形状误差 | hypic-strict01.PleB50oi | `cb36973859504473204ec53c1fa9c3f1587bb3345c389950c7e2a61e6811f925` |
| dev3 形状误差 | hypic-strict03.2vPgBMTj | `35a15521e19bc546b7ce621305e71c7c121833f5f6d5525ca9c363edb85651a5` |
| dev4 形状误差 | hypic-strict04.2VyBPKgN | `af0421ce6b830b7ce38c6d08f274250fc68f444a2982bb08c6a80e73e2d42191` |
| dev5 单流 | hypic-strict05.EfVgnRKH | `1b753fad23246408ec610f17075b986e1556f28d48b4b4e80aeb5037a521b9b7` |
| 原生 A1 | hypic-v030-native-c32.nRyY1PyH | `bceee8d3a808bbadde4d64106d41b57d0440147c7921e04b60e9fa67fae3101d` |
| 插件 B | hypic-stage34b.qElUOlaA | `cf8297e0bd8b9bf10acb4e7f5fbb52ff41fe794738387326723feb6a60ac8eae` |
| 原生 A2 | hypic-repeat05.rzB2Slvo | `104624de1b3403b9a1c045cd40501724b8593412ff43b906d9d7ed4aa3115215` |

安装检查为 `hypic-plugin-engineering/host-five/installation-proof.json`，SHA-256 为 `2643693007619cc96c8c3e548dd2dbde4e5c6a15dfe20a2d664252caae1ce818`。远端目标以 peer 身份、开机标识、租约与证据目录核对。AWMCP 路径在重复试验结束时由 `yyp/ma` 变更为 `cch910/mb`，复核仍是同一个节点。所有上述命令在本机执行测试时都使用当时授权的同一环境。
