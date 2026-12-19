# TokenWeave 两层主机提交队列

[lean_depth.py](lean_depth.py) 基于[轻量入口](LEAN_VARIANT.md)生成 **select** 的候选代码目录。沿用四个插件文件、原生安装、Q32/Q64 入口和判据。安装目录和已部署的单层版本不变。

## 变更与边界

- 生成器先校验同目录 `lean_variant.py` 的 LF 规范化 SHA-256，再调用其 `render`。原有 10 份基准文件和轻量算子的哈希均须匹配。恢复方式锁定 `select`，工作进程不接受环境覆盖。预留参数均为正整数，含义与[单层版](LEAN_VARIANT.md)一致。
- 对相同预留参数的单层产物，只有 `tw_live.py` 和清单变化。入口检查前后两个代码段唯一命中且可逆。每个新 forward 生成新的 Block。计时模式只在启用双流时建立长度至多为 2 的队列。第 0、1 层直接发起计算。第 i 层在原提交点等待 i−2 层记录在主流上的完成事件，随后提交计算并记录本层事件。等待发生在前置 Attention 或 GDN 已经进入队列之后。若等待报错，本层不继续发起集合通信。
- 63 个接管层的主机事件等待从 62 次变成 61 次。变化的关键是允许主机提前再提交一层，降低主机等待设备期间调度停顿的可能性。第 61、62 层没有新增主机等待。原计算流已在读取前等待通信完成，跨流缓冲复用的反向等待也完整保留。末两层输出由原消费流依序读取。该限制只在同一次 forward 内生效。
- verify 仍按原生操作逐项比较每层的 `res2`、`norm2`、`q`，每层同步。它不运行两层主机队列，不能单独排除计时模式的异步复用风险。应单列计时模式自由调度的逐 token 差异、OOM、分配重试、KV 容量、实际并发、各阶段耗时和端到端变化。无法仅根据单帧峰值或事件次数推断整模吞吐。
- `LEAN_VARIANT.json` 保留每份产物的哈希，新增 `parent_generator_sha256`、`parent_manifest_sha256`、`parent_tw_live_sha256` 和 `measure_host_depth=2`。本入口的摘要由 `generator_sha256` 记录。两种审计沿用各 rank 对实际 `tw_live.py` 摘要及其他三个模块的校验。上一版的 rank 回执不能用于本版。

## 使用

在仓库工具目录运行 `python3 -B -m unittest -v test_lean_depth`。测试依赖 CPU PyTorch，覆盖两次 63 层提交顺序、主流与通信流逻辑依赖、等待失败、原生 q 单比特扰动、验证分支与其他代码的语法树等价性、CLI 及哈希异常。测试中的逻辑队列不模拟设备内存分配器。

在获准的 yyp 机器上，`G` 为原维护仓，`D` 为原证据目录。若生成器与原文件分开放置，将 `GEN` 改为同时含本入口、固定版本 `lean_variant.py` 与 `tw_lean.py` 的目录。

~~~bash
set -euo pipefail
set -C
umask 077
SRC="$G/projects/qwen36-paper-portfolio/tools/tokenweave_20261218"
GEN="$SRC"
S=$(mktemp -d "$D/tw-depth-evidence.XXXXXXXX")
C="$D/tw-depth-code-$(basename "$S")"
variant=(--source "$SRC" --lean "$GEN/tw_lean.py" --output "$C"
         --restore select --buffers 1 --verify-buffers 16)
python3 -B "$GEN/lean_depth.py" build "${variant[@]}" > "$S/build.json"
python3 -B "$GEN/lean_depth.py" check "${variant[@]}" > "$S/check.json"
cmp "$S/build.json" "$S/check.json"
cd "$C"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
~~~

保留 `C` 为代码目录、`S` 为外部报告目录。按[32K 与 64K 入口](LEAN_VARIANT.md#32k-与-64k-入口)逐阶段通过 MAIN 调度。先使用同版本 verify 记录再做 measure。Q32 由调度器核实同版通过证据，Q64 使用 `--verified` 重读本版核验作业。调度前使用本入口的 `check` 重新比对，不能用单层生成器来校验双层产物。比较两种提交深度时应固定预留份数及其他配置，独立列出实测 KV 容量和调度差别。
