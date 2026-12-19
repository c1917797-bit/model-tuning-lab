# ALT 布局传播能否省去相邻层的残差重排

[ALT §4.2，图 5](https://wanhaoran.github.io/assets/papers/alt_eurosys.pdf#page=6) 让相邻算子直接生产或消费同一布局，减少显式格式转换。这里仅迁移这一机制。假设同一混合步内的行置换 `idx`、逆置换 `inv` 和切点 `k` 保持不变，上一段第二次 AddNorm 的残差 `res2` 可按两片连续存储，供下一段第一次 AddNorm 直接取用。保留 `cat` 和原归约次序。`norm2`、Q、BA、Attention、GDN 与状态写回均保持原序。服务端首段仍要收集，末段仍要恢复，63 段最多形成 62 条内部边。

## 时间预算

[原机 5,120 宽投影的收集和恢复](README.md#设备端成本检查)合计 0.333–0.365 ms，来自 7,184 和 7,200 行。借用此值估算一次残差往返全部消失且节省全部传到墙钟的情况。实际切点、分片次数、争用和重叠不同，表中是乐观估算，无法给出严格上限。

| [两层队列单轮](MEMORY.md) | 墙钟秒 | 符合条件的步 | 62 条边都可用时省秒 | 相对该轮的吞吐增量 | 贡献 1% 需平均每边省 ms |
|---|---:|---:|---:|---:|---:|
| Q32 | 119.716 | 68 | 1.40–1.54 | 1.19%–1.30% | 0.281 |
| Q64 | 417.762 | 270 | 5.57–6.11 | 1.35%–1.48% | 0.247 |

## 单边实验

沿用[两层主机提交队列](LEAN_DEPTH.md)和 [Q32 四帧](PIPELINE.md)，两臂共用按 `idx` 排好的真实残差。对照 `restore_gather` 先按 `inv` 恢复，再经原路径收集两片。候选 `packed_view` 用 `narrow` 连续视图读取。两臂均在计时内先恢复 `norm2` 和 `q`，最后合并 `res2`，计时后将残差恢复到逻辑行序。每条边只计一次往返。两层队列连续提交同一帧 6 次，观察主机等待和分配峰值，不能证明真实相邻层传递或 Q64 命中。

留存批检查全部 6 次，计时批只核对末次，四秩共 1,920 项原机 BF16 位型和有限性检查。预热 2 组，12 对交替顺序各取最慢秩耗时，按 6 次均摊。看 `packed_view_vs_restore_gather` 的配对节省中位数、胜场及峰值。

在新目录同放 `alt_edge.py`、`alt_owner.sh`、[depth_replay.py](depth_replay.py) 和 `depth_owner.sh`。导出原回放的 `Q38_TW_LIB`、`Q38_FFN_LIB` 和 `Q38_VARIANT`。最后一项指向核对过摘要的 select 两层队列、6 份预留目录。C 为采集目录下的 candidate，T 为本次独立证据目录。用 `python3 -B alt_edge.py "$C"` 取得 `pin`。MAIN 在新 TP4 阶段运行下列载荷，退出并校验清单后用 `python3 -B alt_edge.py "$C" "$T/results"` 审计。

```bash
timeout -k 90s 660s bash "$PWD/alt_owner.sh" "$EXACT_IMAGE_PY" "$C" "$pin" \
  "$Q38_TW_LIB" "$Q38_FFN_LIB" "$Q38_VARIANT"
```

## 服务接入前仍缺的证据

[现有 FX 代理](tw_live.py#L132-L174)只核对段内残差标记，下一段接收 `args[1]` 时没有核实上一段的输出身份。后继 Q 输入指针与 63 次调用计数也不能排除其他消费者。[队列测试](test_lean_depth.py)每次沿用同一输入。**本地未证明任何内部边可安全取消恢复。**

- 从各秩实际加载的图及源码摘要独立追踪第二次 AddNorm 返回值的第 3 项。穿过别名、图输出和下一图输入，枚举全部用户。仅对唯一读者为下一段第一次 AddNorm 第 2 个实参、无其他读写且排位相同的边启用。无法证明的边保留原序。
- 在原序观察轮逐边绑定生产者、消费者、对象生命周期、存储偏移、形状和排位摘要，不能仅比对地址。用额外读取和等值副本替换分别测试审计能否拒绝。候选另用未改动的原生逻辑输入重算，按原序检验各层及长程 token。任一位差、跨流复用错误或峰值增加即停止。若节省不足表中 1% 的量级，建议暂停单独整模测试。

## 限定范围的在线验证入口

本次只使用单独的验证部署，保留原始 select 两层队列及其回执。[四帧实测](MEMORY.md)涉及的各次输入相互独立。真模型另用 [alt_deploy.py](alt_deploy.py) 从既有六份预留目录生成新目录，只替换 [残差读取和恢复函数](alt_flow.py)、[层间交接](alt_live.py)和清单。生成命令示例如下。所有路径变量及 MAIN 与 [回放入口](ROW_PLACEMENT.md) 相同。已有目录只执行 check，新的工作目录必须为空路径。

```bash
src="$G/projects/qwen36-paper-portfolio/tools/tokenweave_20261218"
python3 -B "$src/alt_deploy.py" build "$D/tw19depth6" "$D/tw19altlive"
python3 -B "$src/alt_deploy.py" check "$D/tw19depth6" "$D/tw19altlive"
```

生成清单的 SHA-256 为 `f57065e79ddd85a8240efa0fc5c4750b289fb376bae894c60bae2afa0c489a09`。本次生成器快照保存在 `D/tw19altgen`。32K 服务入口沿用 [投影流水](PIPELINE.md)，64K 沿用 [Q64 入口](Q64_ENTRY.md)，均在新变体目录中运行。校验用 verify，计时用 measure。分别保存真实的执行标识，保留失败目录。新部署不能沿用旧部署的验收结论。

运行时以一次前向为边界。首段从逻辑行顺序读取。对每条内部边，未恢复的残差只存于该前向的 Block。模型图得到一个没有张量数据的独立对象。只有下一段第一次 AddNorm 的第二实参能按身份消费它。检查对象身份、层号和次序，额外调用或缺少对象即中断，无二次计算或部分状态回退。末段完整恢复逻辑行序。每次要求 63 段、62 次交接，末尾没有未消费对象。独立核对时另持有上一段的原生残差，不能把候选残差作为下一次原生参考输入。每层先逆排候选残差，再比较 res2、norm2 和 Q，共 189 项每秩每步。隐藏的别名和所有可能图路径仍需独立审计。动态断言覆盖只针对执行过的分支，当前只作为诊断，未面向通用发布。

## 32K 整模增量

Qwen3.8-27B BF16，vLLM 与 vLLM-Ascend 0.30.0，TP4 使用 yyp 物理 2–5，原生 MTP1、APC、FULL_DECODE_ONLY。保持 32,768 输入、512 输出、BS32 同时放行及相同显存比例。复用同条件原生 A1，候选只增加独立插件。新版本在轻量双流内部保留跨层残差排位。两种新运行的文件摘要及输出目录见[实验记录](../../../../.agents/experiments/exp-20261219-tokenweave-memory.yaml)。

`tw19-av32.2rn76KTS` 在 68 个真实混合步完成四秩各 63 段计算，每段均检查 3 项。51,408 项原生同输入逐位一致，每个前向的 62 次内部残差交接均满足身份和顺序断言。相对于 A1 的独立自由调度计量输出仅 21/32 条完全相同。独立性能诊断 `tw19-am32.WGuQBTBW` 仍走相同部署，关闭原生重算。68 个符合接管资格步骤的行数均在验证覆盖集合中。计时只记录每秩首次 63 段命中，不将其计作又一次全程数值检查。每请求命中 16,128 个 APC token。

| 指标 | 原生 A1 | 轻量双流 | 轻量双流加 ALT | 组合对原生改善 |
|---|---:|---:|---:|---:|
| 输出 token/s | 132.283 | 136.858 | 139.123 | 5.17% |
| 平均 TTFT 秒 | 49.615 | 47.650 | 46.335 | 6.61% |
| 平均 TPOT 毫秒 | 133.936 | 130.335 | 127.900 | 4.51% |
| 平均 E2E 秒 | 118.057 | 114.251 | 111.692 | 5.39% |
| 整批墙钟秒 | 123.856 | 119.716 | 117.766 | 6.090 秒 |
| 含预填充的步合计秒 | 91.539 | 87.828 | 85.128 | 6.411 秒 |
| 纯解码步合计秒 | 28.906 | 28.437 | 29.091 | 多用 0.186 秒 |
| 计时与原生完整序列相同 | — | 20/32 | 19/32 | 未通过 |

相对相同六份预留、主机队列深度 2 的轻量双流，单轮吞吐增加 1.66%，整批少用 1.950 秒。含预填充的步少用 2.699 秒，纯解码步多用 0.654 秒。调度和输出随轮次发生变化，不能把差额全部归于 ALT。距离原生 +30% 还要节省 22.49 秒。

## 64K 整模增量

沿用相同部署。32 个请求各输入 65,536 token，输出 512，按屏障同时放行。两侧均未命中 APC。仍用相同原生 A1。校验作业 `tw19-av64.R8alw5j6` 覆盖 272 个接管步骤和 19 种行数，所有秩 205,632 项逐位通过，独立自由调度 4/32 条全同。计时作业 `tw19-am64.E9bJAbor` 也有 19 种符合条件的行数，271 个符合条件的步骤都在此前行数集合内。每秩只直接记录了首次命中。实际同时在跑峰值 11，KV 使用率的抽样峰值 98.99%，无抢占，额外上下文行数为 0。重算指标未单独暴露。

| 指标 | 原生 A1 | 轻量双流 | 轻量双流加 ALT | 组合对原生改善 |
|---|---:|---:|---:|---:|
| 输出 token/s | 37.817 | 39.219 | 40.037 | 5.87% |
| 平均 TTFT 秒 | 213.128 | 205.026 | 199.920 | 6.20% |
| 平均 TPOT 毫秒 | 216.163 | 208.173 | 202.884 | 6.14% |
| 平均 E2E 秒 | 323.587 | 311.402 | 303.594 | 6.18% |
| 整批墙钟秒 | 433.239 | 417.762 | 409.225 | 24.013 秒 |
| 混合步合计秒 | 363.740 | 346.996 | 338.119 | 25.621 秒 |
| 计时与原生完整序列相同 | — | 2/32 | 3/32 | 未通过 |

比原来的轻量双流吞吐高 2.09%，墙钟少用 8.536 秒，混合步合计少用 8.877 秒。与 32K 一样，单轮差额仍包含调度和输出的影响。到原生 +30% 还要省 75.96 秒。两档都未进入正式三轮或下游任务评测。

## 用相同对照重查服务端入队

[alt_wave.py](alt_wave.py) 仅用于共同入队对照。复用 [Q32 原双流实验](WAVE.md) 的 Aobs 和 [Q64 轻量版实验](WAVE_DEPTH.md) 的 Aobs。两次复用均核对原 A 的入队和输出，复开 ALT 独立验证报告，并检查引擎实际加载的四份源码。已有的未排序原生结果另行保留。使用同一份入队插件、观察插件和固定输入，观测进入核心的实际次序，在两边逐项比较 32×512 个计量 token。关闭追踪后的自由调度性能只能从上文独立计时臂取得。

在已部署的 `D/tw19wd` 目录放入相同提交下的 `alt_wave.py`。R、G、D、MAIN、脚本部署和物理卡映射见 [Q64 入口与复判](WAVE_DEPTH.md)。下列命令每次只针对一档，默认 Q32。旧作业只做 audit，避免重复启动。所有哈希校验依赖 yyp 留存的真实校验作业和冻结输入。变更实现时需要重新绑定。

```bash
set -euo pipefail
set -C
umask 077
cd "$D/tw19wd"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
admit="$G/.agents/workstreams/qwen36-damp-ascend-20261006/yyp-device-admission/main_admit.py"
size=32
if [ "$size" = 32 ]; then
    args=(32768 --helpers "$D/pressure02" --verified "$R"/tw19-av32.*)
    limit=1590
else
    test "$size" = 64
    args=(65536 --helpers "$D/pressure02" --verified "$R"/tw19-av64.* \
        --frozen "$D/natural-q64.QArrOr70/private/frozen.json")
    limit=2220
fi
python3 -B alt_wave.py plan "${args[@]}"
python3 -B alt_wave.py audit "${args[@]}" --owner "$R"/tw19-aw"$size".* | cmp - tw19-aw"$size"-audit.json
```

新实验只重复新 Bobs，执行上面参数与 plan 后，用下面步骤代替原 audit。核对报告中缺失行数集合和逐请求结果，保留未过的报告。

```bash
out=$(mktemp -d "$D/tw19wd/alt-check.XXXXXXXX")
tag="tw-alt-$size-$(date -u +%Y%m%dT%H%M%SZ)-$$"
printf '%s\n' "$tag" > "$out/tag"
python3 -B "$admit" --config "$R/YYP_LEASE_CONFIG.json" --wait-seconds 1200 tp4 "$tag" -- \
    timeout -k 90s "${limit}s" python3 -B "$PWD/alt_wave.py" run "${args[@]}"
owners=("$R/$tag".*)
test "${#owners[@]}" = 1
(cd "${owners[0]}" && grep -qx 0 exit_code && sha256sum --quiet -c SHA256SUMS)
python3 -B alt_wave.py audit "${args[@]}" --owner "${owners[0]}" > "$out/compare.json"
```

### 实际入队与逐步结果

Aobs 没有加载 TokenWeave 或 ALT。两边均增加相同的短等待窗口、按内容摘要排序和观察器。服务端策略改变了入队条件，因此不从这里取性能。两档都复用了各自已封存的 Aobs。

| 输入 | 新 Bobs | 到达位置不同 | 计量中最长主动等待 Aobs / Bobs | 入队次序相同 | 布局与采样结果一致的计量步 | 逐位相同的计量 token | 相同草稿与接受决定 | 接受数 |
|---|---|---:|---|---|---:|---:|---:|---:|
| 32K | `tw19-aw32.RK62AKBB` | 32/32 | 277.38 / 286.89 ms | 是 | 329/329 | 16,384/16,384 | 8,221/8,221 | 8,102 |
| 64K | `tw19-aw64.gomkxhHi` | 31/32 | 357.26 / 467.53 ms | 是 | 939/939 | 16,384/16,384 | 8,659/8,659 | 7,679 |

两档各自的两次预热和 32 条计量序列均完整相同，每条均为 512 个输出 token。四秩日志与 HTTP 完整输出绑定，两个 Bobs 均未出现历史验证以外的接管行数。两档都没有找到采样轨迹的首个差异。等待上限设置为 750 ms，表中为两臂计量请求中实际最长主动等待。原生重复运行在无入队干预的条件下，32K 仅 20/32 条相同，64K 仅 4/32 条相同。不同调度的差异没有从候选结果中扣减。

2026 年 12 月 19 日 13:17:01 UTC，已在 yyp 实际重放下方复判命令。六个独立作业正常退出，文件全集及摘要匹配。两档原生同输入验证、自由调度计时、共同排序诊断的配对报告均复算一致。

## 只读复判

表中绝对差取组合减原生。时延相对改善取 1 减去组合与原生之比。实测数值取自同一次独立计时，不使用带观察器的耗时。

| 输入 | 吞吐差 token/s | 平均 TTFT 差秒 | 平均 TPOT 差毫秒 | 平均 E2E 差秒 |
|---|---:|---:|---:|---:|
| 32K | +6.841 | −3.280 | −6.036 | −6.364 |
| 64K | +2.219 | −13.208 | −13.278 | −19.993 |

在 yyp 核对运行目录及清单后可直接复判。本文命令中的 R、D 都是上述目标机器的路径变量。作业引用的 RAW 数据、权重与原始回答均留在原环境。下段只读脚本不占卡。退出码 2 仅在已有输出完整且和既有报告逐字节相同的诊断分支中允许，保留原始不一致结果。

```bash
set -euo pipefail
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
date -u
cd "$D/tw19altlive"
python3 -B "$D/tw19altgen/alt_deploy.py" check "$D/tw19depth6" "$D/tw19altlive" |cmp - "$D/tw19altgen/alt-build.json"
test "$(sha256sum LEAN_VARIANT.json |cut -d' ' -f1)" = f57065e79ddd85a8240efa0fc5c4750b289fb376bae894c60bae2afa0c489a09
for tag in tw19-av32 tw19-am32 tw19-av64 tw19-am64 tw19-aw32 tw19-aw64;do
  d=("$R"/"$tag".*)
  test ${#d[@]} -eq 1
  folder="$D/tw19altlive"
  case $tag in tw19-aw*)folder="$D/tw19wd";;esac
  list="$folder/$(basename "$d").evidence"
  (cd "$d";grep -qx 0 exit_code;sha256sum --quiet -c SHA256SUMS;sha256sum --quiet -c "$list";find . -type f -print0 | LC_ALL=C sort -z|xargs -0 sha256sum|cmp - "$list")
  echo "$tag $(basename "$d") $(sha256sum "$list"|cut -d' ' -f1)"
done
for mode in verify measure;do
  if test "$mode" = verify;then stem=tw19-av; add=();else stem=tw19-am;add=(--verified "$R"/tw19-av64.*);fi
  d=("$R"/"$stem"32.*)
  { python3 -B audit_mix.py "$D/pressure02" "$mode.json" "$d" || test $? = 2; }|cmp - "${stem}32.json"
  python3 -B audit_live.py "$d" "${stem}32.json" | cmp - "${stem}32-audit.json"
  d=("$R"/"$stem"64.*)
  { python3 -B q64_live.py audit --helpers "$D/pressure02" --frozen "$D/natural-q64.QArrOr70/private/frozen.json" --mode "$mode" --lists "$PWD" "${add[@]}" --owner "$d" || test $? = 2; }|cmp - "${stem}64.json"
  echo "$mode verified"
done
cd "$D/tw19wd"
python3 -B alt_wave.py audit 32768 --helpers "$D/pressure02" --verified "$R"/tw19-av32.* --owner "$R"/tw19-aw32.* |cmp - tw19-aw32-audit.json
python3 -B alt_wave.py audit 65536 --helpers "$D/pressure02" --frozen "$D/natural-q64.QArrOr70/private/frozen.json" --verified "$R"/tw19-av64.* --owner "$R"/tw19-aw64.* |cmp - tw19-aw64-audit.json
date -u;echo PASS
```

## 后续按剩余墙钟选择实验

达到原生吞吐 +30% 需要两档达到约 171.97 和 49.16 token/s，墙钟分别不超过 95.274 和 333.261 秒。按本次单轮实测，若只优化 32K 含预填充的步，需要把这部分合计时间再减约 26.42%。若只优化 64K 的混合步，需要把这部分再减约 22.47%。两档的统计区间不同，不能相加或相互替代。

下一次优先在已验证的组合上拆分预填充投影、归约与 Attention/GDN，计入跨流等待和原序交接。旧版四帧节省不能重复计入。先以真实路径的可改动时间检查组合收益空间，保留每档原生和同版本上一次计时的独立分母。继续用首次分歧前的同请求历史定位数值差异。完整回答相同仍需检查中间状态，观察者与排序不进入正式计时。
