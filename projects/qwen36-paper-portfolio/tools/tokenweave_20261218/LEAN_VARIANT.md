# TokenWeave 双流临时空间版本

[lean_variant.py](lean_variant.py) 在独立目录生成一个 `q38_weave` 插件和 Q32、Q64 的诊断脚本。保留原生 vLLM-Ascend 安装。只在本次候选服务的私有目录下注册插件。生成和核对均无需设备。

## 版本与参数

- 生成器按 Git `6c549836bb778e0d3c8370632d13bd8f3cfa7588` 中 10 个原文件的 SHA-256 校验输入，统一 CRLF 为 LF。`tw_lean.py` 独立锁定。`tw_capture.py`、`tw_stream.py`、`mp_run.py`、`audit_mix.py` 保留 Git 内容。原始 `tw_stream.py` 供轻量流水复用行映射和参考路径。
- `--restore copy` 使用 `index_copy_`，`--restore select` 使用 `index_select`。两者各生成一份独立代码。插件以常量选择路径，若工作进程设置了 `Q38_TW_RESTORE`（包括同值或空值）直接退出。
- `--buffers` 指计时阶段启动探测预留份数，`--verify-buffers` 指逐项核对阶段预留份数，默认 16。两项必须为正整数。每份为 `min(8064, max_num_tokens) × 5120 × 2` 字节，上限 78.75 MiB。示例 1 份只改变计时阶段启动探测。实际激活和跨流缓冲开销应在同一模型、输入及调度下采集。预留空间减少不能推算为 KV 容量或吞吐提升。
- 两个配置和两份审计均要求四个文件。各 rank 回执分别绑定实际导入的 `tw_live.py`、`tw_lean.py`、`tw_stream.py`、`tw_capture.py` 的 SHA-256、恢复方式和当前模式预留份数。每层仍比较 `res2`、`norm2`、`q` 三项，命中步每秩 63 层、189 项。测量阶段每秩仅有第一步直接记录。

## 离线生成

`G` 为维护仓，`D` 为 yyp 原始证据目录。`C` 与 `D/pressure02` 必须同级，供 32K 审计定位冻结辅助脚本。`S` 是独立报告目录。说明中的 `R`、`ADMIT`、`CONFIG` 见[通用入口](../mixed_q38_20261218/README.md)。不要将报告写入代码目录或已封口的 owner。若分开发送生成器，可将下方 `$GEN` 设为含生成器、测试与轻量实现的目录。`--source` 可以指向原仓的工具目录，也可以指向包含 10 个原文件的平铺目录。测试需在源码仓库目录下执行。

~~~bash
set -euo pipefail
set -C
umask 077
SRC="$G/projects/qwen36-paper-portfolio/tools/tokenweave_20261218"
GEN="$SRC"
(cd "$SRC" && python3 -B -m unittest -v test_lean_variant)
S=$(mktemp -d "$D/tw-lean-evidence.XXXXXXXX")
C="$D/tw-lean-code-$(basename "$S")"
variant=(--source "$SRC" --lean "$GEN/tw_lean.py" --output "$C" --restore copy --buffers 1)
python3 -B "$GEN/lean_variant.py" build "${variant[@]}" > "$S/build.json"
python3 -B "$GEN/lean_variant.py" check "${variant[@]}" > "$S/check.json"
cmp "$S/build.json" "$S/check.json"
cd "$C"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
~~~


生成只接受新目录，最后写入 `LEAN_VARIANT.json`。若中途断开，先用原参数 `check`，失败则保留原目录，另选新目录。使用 `python3 -B` 避免生成额外导入文件。所有正式调度前重跑 `check` 并核对计划中的 `plugin_hashes` 或 `hashes` 与清单中的四份摘要。切换轻量实现、恢复方式或预留份数均须重新生成并重新核对。

## 32K 与 64K 入口

第一步只出计划，核对冻结 A、环境与当前授权。各卡释放后才通过 MAIN 分阶段运行。两个长度分别先做 verify，通过后才可进入同版 measure。以下命令使用 Bash 数组。

~~~bash
HELPERS="$D/pressure02"
python3 -B mp_run.py plan "$HELPERS" verify.json > "$S/q32-plan-verify.json"
q64=(--helpers "$HELPERS" --frozen "$D/natural-q64.QArrOr70/private/frozen.json" --lists "$S")
python3 -B q64_live.py plan "${q64[@]}" --mode verify > "$S/q64-plan-verify.json"
~~~

**32K** 按[原协议](PIPELINE.md)运行。每个阶段单独设置唯一 `TAG`，下例的 `P` 先用 `verify.json`。通过审计并核对长程准入后，以 `measure.json` 重做计划并使用新标签。Q32 入口本身不替调用方回读上一次 verify，调度器须核实同版通过证据。

~~~bash
P=verify.json
TAG="q32lean-v-$(date -u +%Y%m%dT%H%M%SZ)-$$"
python3 -B "$ADMIT" --config "$CONFIG" --wait-seconds 1200 tp4 "$TAG" -- \
    timeout -k 90s 1800s python3 -B "$C/mp_run.py" run "$HELPERS" "$C/$P"
owners=("$R/$TAG".*)
test "${#owners[@]}" = 1
B="${owners[0]}"
(cd "$B" && grep -qx 0 exit_code && sha256sum --quiet -c SHA256SUMS)
rc=0
python3 -B audit_mix.py "$HELPERS" "$P" "$B" > "$S/$TAG-general.json" || rc=$?
test "$rc" = 0 || test "$rc" = 2
python3 -B audit_live.py "$B" "$S/$TAG-general.json" > "$S/$TAG-audit.json"
~~~

**64K** 按[原始入口的运行与核验步骤](Q64_ENTRY.md)独立调度，保留此处的 `C` 为当前目录，`S` 为已创建的报告目录。为 verify 和 measure 分别使用新标签，原样保留超时、外部全文件 `.evidence` 清单与清理检查。令 `V` 为已封口的本版 Q64 verify 作业，`M` 为其后测量作业，均使用绝对路径。下面是审核与后续计划入口，measure 会重新读取同版 verify。

~~~bash
python3 -B q64_live.py audit "${q64[@]}" --mode verify --owner "$V" > "$S/q64-verify.json"
python3 -B q64_live.py plan  "${q64[@]}" --mode measure --verified "$V" > "$S/q64-plan-measure.json"
# 经 MAIN 计时并保存 M 的独立清单后执行
python3 -B q64_live.py audit "${q64[@]}" --mode measure --verified "$V" --owner "$M" > "$S/q64-measure.json"
~~~

两档审计若返回 2，先查看完整 JSON 中的 `first_differences` 并独立列出自由调度差异。跨服务逐 token 不同时，仍需同输入逐项审计通过才可按既有协议继续诊断。接管边界出现任何位差、未完整结束、证据丢失或覆盖缺口均停止推进。原数值、状态与无损判据不变。上述入口仅适用单轮诊断，正式配对另按维护者协议执行。
