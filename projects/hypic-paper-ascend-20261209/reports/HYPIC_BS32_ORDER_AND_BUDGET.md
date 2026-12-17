# Qwen3.8-27B · BS32 五条首差归因和性能预算

## 问题与结论

原生 A1 和 A2 对其中 5 条请求给出了完全相同的答案，HYPIC dev5 的 B 给出了不同答案。保留上次[无损验收失败](HYPIC_MONKEYPATCH_DEV5.md)。本次采用原生 MTP1 的真实服务对照重建首差，并直接观察四个 rank 的调度和 rank 0 的采样。窗口经同一节点、开机标识、历史摘要和工作区提交核验。AWMCP 中的本机路径现为 `cch910/mb`，沿用 yyp 租约。仅使用容器内逻辑 0–3 对应的物理 2–5。

**不用加载 HYPIC 即可重现 5/5 处差异。** 按历史 B 的首 token 返回顺序作受控提交，原生服务重现了 B 的全部 34 条输出。对这 5 条，目标位置之前的输出前缀都相同，两个原生对照在该位置看到的草稿 ID 也相同。4 条改变了主模型接受或拒绝草稿的决定，余下 1 条改变的是接受草稿后的额外采样。该结果证明批次条件改变足以产生这些差异。尚未定位第一个引入变化的模型算子。只读客户端 SSE 分组不能证明草稿接受，下面的归因使用服务端采样记录。

## 对照设计

- Qwen3.8-27B BF16，版本 `6e218df9`，vLLM `0.30.0+empty`，vLLM-Ascend `0.30.0`。同步 eager、chunked prefill、预算 8064、最大序列数 32、显存利用率 0.94、FP32 SSM、TP4、原生 MTP1，保持原冻结输入 SHA-256 `d822f49d6d28fd33dc73e0217e925518044a928a898277006b63a4ea68b3ab99`。每臂预热 2 条，再发 32 条，每条输入 32768、输出 512。两份原生回执和旧 B 共 102 条重新核验。
- 旧服务没有逐步保存这些位置的采样前分数。因此本次将实际首 token 返回顺序作为**重放假设**。客户端仍通过原来的 32 线程屏障，在诊断中按指定次序间隔 18 毫秒放行，分别使用旧 A1、旧 B 的返回次序。每条请求的内容完全相同，判定器从服务端重新取得真实入批次序。该方法只做因果对照，未换掉正式并发协议。
- 新的三臂都发相同的 256 行预热请求。`native_a` 使用旧 A1 排列，`native_b` 使用旧 B 排列，二者只加载验证观察器。`plugin_b` 使用旧 B 排列，在相同观察器外加载原来的 dev5 独立 wheel，保留逐值校验。
- 对每条流重建服务端请求标识与响应的关联，核对实际起始 APC、每步物理行、已计算行数、草稿、真实采样输出、填充与结尾截断。四个 rank 分别存调度。rank 0 在目标位置附近读取采样前的两个历史 ID 的原始分数、全词表前两名与分数向量摘要，采样后再读取输出。验证和 profiling 不用于宣称吞吐收益。

## 逐请求结果

位置从 1 起，槽位从 0 起。下面两臂都没有安装 HYPIC。两列分数以同一顺序列出「旧原生 ID，旧插件 ID」的原始 logits，分数越大越优先。下表均为新采集值。

| 请求 | 首差位置 | 槽位 A→B | 草稿 | 原生重放 A 的决定 | 原生重放 B 的决定 | A 分数 | B 分数 |
|---|---:|---|---:|---|---|---|---|
| 00 | 229 | 3→11 | 15 | 接受后额外输出 271 | 接受后额外输出 15 | 22.875 / 21.000 | 21.250 / 23.500 |
| 14 | 136 | 19→22 | 21 | 拒绝，改选 271 | 接受 21 | 20.375 / 19.750 | 16.250 / 24.750 |
| 17 | 352 | 8→6 | 24 | 接受 24 | 拒绝，改选 271 | 24.250 / 18.625 | 18.625 / 19.500 |
| 22 | 280 | 27→14 | 19 | 接受 19 | 拒绝，改选 271 | 24.875 / 16.625 | 18.875 / 19.125 |
| 23 | 40 | 15→8 | 20 | 接受 20 | 拒绝，改选 22 | 24.875 / 12.875 | 19.250 / 22.875 |

请求 17 的 B 排列上，未经过采样处理的最高分是 `248046`，分数 19.75，对应模型配置中的 `<|im_end|>`。该请求 `min_tokens=max_tokens=512` 且忽略 EOS。实际采样结果是 271。判断以采样器输出及 SSE 为准，未拿原始 argmax 替代最终选择。

## 不能进一步归因的边界

两次原生重放都从第 16128 行开始实际执行，四个 rank 各记录 329 步，满批 MTP1 的 64 行步骤为 185。原生 A 排列在请求 24 与 28 的实际入批时互换了相邻位置，提交顺序本身无误。与历史 A1 完全相同的输出为 33/34，唯一首差在请求 24 的第 352 个输出。原生 B 排列与指定次序一致，输出与历史 B 为 34/34。

| 请求 | 原生 A 实际预填充块长 | 原生 B 实际预填充块长 |
|---|---|---|
| 00 | 3584, 7168, 5376, 512 | 3584, 7168, 5376, 512 |
| 14 | 3584, 7168, 5376, 512 | 5376, 7168, 3584, 512 |
| 17 | 1792, 7168, 7168, 512 | 5376, 7168, 3584, 512 |
| 22 | 3584, 7168, 5376, 512 | 5376, 7168, 3584, 512 |
| 23 | 3584, 7168, 5376, 512 | 1792, 7168, 7168, 512 |

00 的分块长度相同仍有差异。不能把 5 处差异统一归因于分块。后续若要继续定位算子，要隔离请求的槽位与实际行放置、伴随请求、批次形状及跨步状态，保留第一次可定位的状态差异。原生能复现差异不会放宽插件门槛。

### 同顺序开启插件后的独立判定

**受控条件下，原生与插件的 34 条流、共 17408 个 token ID 逐个相同。** 两条预热与 32 条计量都包含在内。并发计量的每个 ID 另外从四秩调度和 rank 0 的采样器回执逐步重建。相同顺序下，两臂各有 8073 个被接受的草稿、8073 个额外 token、176 个拒绝后替换和 62 个普通采样。5 个目标位置的完整分数向量摘要、草稿、槽位、前缀和输出都相同。四秩 329 步的实际布局也相同，按请求键归一化后的 SHA-256 为 `e2f27c70327c6f745e6eb7937f09fb22b4bcb23242886b3e6f73a3c7194df53e`。

| 34 条对比 | 全部输出一致的流 |
|---|---:|
| 历史原生 A1 对新原生 A 排列 | 33 |
| 历史插件 B 对新原生 B 排列 | 34 |
| 历史插件 B 对新插件 B 排列 | 34 |
| 新原生 A 排列对新原生 B 排列 | 21 |
| 新原生 B 排列对新插件 B 排列 | 34 |

新插件在 32 条计量中仍只复用了请求 31 的首层归一化 256 行。四个 rank 的替换模块完整输出与原生逐字节相同。线性投影和整层跳过均为零。这证明了特定调度下的输出等价，不能把受控提交视作原同时放行协议已通过，也不构成对所有中间状态的独立 FP64 验证。保持原生框架与 v2p2 档案不变。

目标机原始证据目录下 `hypic-order-verdict.Qg8F5kbI/result.json` 的 SHA-256 是 `97ee5650779c5c484511deecac11577972b13e17cc8fc6f84ddbf7840e748856`。复判工具为 [audit_permutations.py](../validation/audit_permutations.py)。

## 性能路径筛选

上轮无性能分析器的服务日志以首个计量请求的分块为起点，按实际步宽重算。吞吐和时延仍以原始 HTTP 回执为准。服务端迭代耗时合计与 HTTP 墙钟的差额另列，不推断其全部属于 CPU。

| 秒 | 含预填充的 73 步 | 满批 64 行的 185 步 | 其余解码 71 步 | 未归入迭代 | 总墙钟 |
|---|---:|---:|---:|---:|---:|
| A1 | 90.982 | 41.752 | 16.529 | 3.229 | 152.492 |
| A2 | 90.941 | 37.356 | 16.766 | 3.180 | 148.243 |
| B，含逐值校验 | 90.891 | 38.964 | 16.853 | 3.276 | 149.984 |

A1 要提高 15% 吞吐需节省 19.89 秒。若只改满批 64 行，就需要平均每步净省 107.515 毫秒。即便 185 步耗时全部归零，提升上限 37.70%，低于历史目标 38.04%。若仅改含预填充的 73 步，达到 15% 需要每步净省 272.469 毫秒。判断针对当前负载，历史异构模型收益不可移植。

### 原生四卡的下发与等待

额外运行一次带 profiler 的原生服务 `hypic-tr51p.GJ7ImSvQ`。原始 SSE、HTTP 状态码、APC、MTP1 及退出记录复核通过，34 条输出与原生 B 排列完全相同。该轮只用于定位。预填充窗口为两步，均为 13 个请求，含 11 个投机请求，分别为 7190、7702 行。解码窗口为三步，每步 32 个请求、64 行。每个 rank 每步有 132 次 AllReduce，按调用名对齐。

| 阶段 | rank | 窗口每步 ms | AllReduce 每步 ms | 其中传输 ms | 其中等待 ms | 算子区间并集外 ms | 等待最短次数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 混合 | 0 | 1289.10 | 299.50 | 263.03 | 1.85 | 22.35 | 260/264 |
| 混合 | 1 | 1289.76 | 327.62 | 262.83 | 31.26 | 21.93 | 0/264 |
| 混合 | 2 | 1288.78 | 325.69 | 262.96 | 29.15 | 22.81 | 4/264 |
| 混合 | 3 | 1288.98 | 326.48 | 262.84 | 30.02 | 22.14 | 0/264 |
| 解码 | 0 | 245.09 | 154.07 | 3.03 | 145.20 | 21.40 | 6/396 |
| 解码 | 1 | 243.98 | 10.66 | 2.81 | 1.08 | 163.59 | 352/396 |
| 解码 | 2 | 243.78 | 136.71 | 2.93 | 127.91 | 37.52 | 8/396 |
| 解码 | 3 | 244.05 | 123.42 | 2.88 | 114.82 | 51.05 | 30/396 |

AllReduce 的总时长还包含空闲部分。同一次调用的四秩最小等待求和后，混合与解码分别只有每步 0.009 和 0.016 毫秒。单秩大量等待与另一秩较长空隙可同时发生。等待最短只能提示到达较迟，无法证明线程调度、CPU 或单张卡是根因。不能把各秩时间相加或把空隙直接计入收益。混合阶段传输约 263 毫秒，已接近 A1 的整步节省需求，即使只看这个样本，单独优化传输也很难覆盖全部目标。

**改测原生 GDN 解码层的按形状图回放。** 满批 64 行时，48 次 RecurrentGatedDeltaRule 在 rank 0 每步仅合计 5.45 毫秒。只加快这个核的空间太小。验证原型将作用域扩大到含投影、原生递推、归约及 MLP 的 48 个解码层，保留其算子、计算形状和归约顺序。只在全部 32 个请求各含一个 MTP 草稿时尝试，其他批次走原生。目标是验证能否压缩整段重复下发，保留服务原有 eager 配置。若改用上游已提供的通用图优化，须两臂同时开启，另验正确性。

从原生 A1 和 A2 的 185 步推算，即使只改这 185 步，也需要每步净省约 105–108 毫秒。若以后能覆盖 256 个解码步，需要平均每步净省 75.5–77.7 毫秒。图捕获、输入搬运、回退与输出投递都计入整模开销。此处不给出预测收益。

下一步的真实图回放、输出首差和判定见[满批解码层验证](../../gdn-layer-replay-ascend-20261217/reports/GDN_DECODE_REPLAY.md)。

## 复判和重跑

验证脚本放在 [validation](../validation/)。之前的安装、实际生效与回退方法见[单独安装说明](HYPIC_MONKEYPATCH_DEV5.md)。验证器和短时采样观察器都不进插件 wheel。目标机保留已授权的原始请求、日志和历史入口。下列复判只读，不需要 NPU。

```bash
P=/home/chicaihong/ascend/qwen36-resume.61jWrLqC
E=$P/execution-20261202T131927Z
R=$E/continuation-7d-20261217T090302Z
F=$E/qwen38-c32-frozen-tokens.json
U=$E/qwen38-v030-c32-admission.a2UKXhD5
J=$R/hypic-v030-native-c32.nRyY1PyH
A2=$R/hypic-repeat05.rzB2Slvo
B=$R/hypic-stage34b.qElUOlaA
N1=$R/hypic-tr51a.HRKz2LiJ
N2=$R/hypic-tr51c.VCPwURlo
C=$R/hypic-tr51b.ndft3j0q
cd "$P/model-tuning-lab/projects/hypic-paper-ascend-20261209/validation"
python3 -B audit_five.py --self-test
python3 -B check_sampler_trace.py --self-test
python3 -B audit_profile_windows.py --self-test
# 原始诊断保留失败，退出码 2 符合预期。
python3 -B audit_five.py "$J" "$A2" "$B" "$F" "$U"
python3 -B stage_budget.py "$J" "$A2" "$B"
python3 -B audit_permutations.py "$J" "$A2" "$B" "$N1" "$N2" "$C" "$F" "$U"
```

最后一条命令的 0 仅适用于控制提交的对照。退出码 1 表示证据错误，2 表示输出差异，3 表示无法证明布局相同或缺少计量命中。关注 `arms` 中真实顺序、分块、各位置得分、按请求归一化的调度摘要与每个 rank 的文件指纹。原始请求 ID 随服务重新生成，不能直接比较含进程身份的原始字节。另查 `checks` 中每对 34 条流的首差、`targets` 和 `coverage`。

### 重跑时的绑定

下列命令仅适用于仍有设备使用授权的目标机。旧窗口过期后，按实际主机、当前时限、开机 ID、物理卡及原生计划重新绑定入口，原路径仅供只读复判。检查当前 MAIN 用的是原生已核验的镜像、dev5 的独立安装目录和未被修改的服务入口。回环服务的诊断和 profiler 分别占用独立的观察器目录。各次执行前必须有四张空卡及足够时间清理。

```bash
D=$(mktemp -d "$R"/diagnostic.XXXXXXXX)/sites
python3 -B prepare_trace.py "$D"
python3 -B map_trace.py "$F" "$J/native" "$B/candidate" "$D/observer/maps.json"
(
    set -e
    unset HYPIC_ENABLE HYPIC_MODE HYPIC_VERIFY HYPIC_RECEIPTS HYPIC_PHYSICAL_NPUS HYPIC_PUBLIC_SHA256 HYPIC_SITE HYPIC_PLAN HYPIC_TRACE_SITE
    export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
    for pair in control-oldA control-oldB dev5-oldB; do
        bash "$R/main-device-stage.sh" "hypic-$pair" timeout -k 90s 3000s \
            python3 -B "$D/launch_trace.py" "${pair%-*}" "${pair#*-}"
    done
)
```

按新打印目录复判。只在另一次原生诊断中采集 profiler，由同一 MAIN 以 `profile oldB` 参数启动 `launch_trace.py`。框架的 `TorchNPUProfilerWrapper` 提供 Level1 和 PipeUtilization。保留原始采集目录，离线解析在副本上进行。本机的推理 worker 是守护进程，不能直接启动解析进程。第一次离线解析时，子进程混用宿主 Python 3.11 和镜像 3.12 的 PYTHONHOME，返回码为 0 仍丢失产物，已排除。

```bash
PROFILE=$R/hypic-tr51p.GJ7ImSvQ
PARSED=$R/hypic-offlinefix.pOHQUdvQ
PROOF=$R/hypic-screen52.woPP4zD5
(cd "$PROOF" && sha256sum -c SHA256SUMS)
python3 -B screen_replay.py --self-test
python3 -B screen_replay.py "$PARSED" "$PROOF/costs.json" | sha256sum

# 如需重解析原始采集文件，在新的副本中执行
PY=/home/chicaihong/ascend/vllm-ascend030-runtime.ZmIQP1Jk/exact-image-python
COPY=$(mktemp -d "$R"/offline-recheck.XXXXXXXX)
cp -a "$PROFILE/native/trace"/{mixed,decode,window-*.jsonl} "$COPY/"
(
    cd "$COPY" || exit 1
    ASCEND_RT_VISIBLE_DEVICES="" TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=1 \
    "$PY" -B - <<'PY'
import os, sys
from torch_npu.profiler.profiler import analyse
os.environ.pop("PYTHONHOME", None)
os.environ["PATH"] = os.path.dirname(sys.executable) + ":" + os.environ["PATH"]
for stage in ("mixed", "decode"):
    analyse(os.path.abspath(stage), max_process_number=4)
PY
)
python3 -B audit_profile_windows.py "$COPY"
python3 -B screen_replay.py "$COPY" "$PROOF/costs.json"
```

原解析目录的 `screen.json` SHA-256 为 `5f3849a3c3c0941ed51cc53ffbf8160e7fb669ec4a7426ebdeb96ab5aa7d9751`。新解析产生的文件路径和元数据可能不同。复查 8 个窗口的几何、调用集合和统计值。
