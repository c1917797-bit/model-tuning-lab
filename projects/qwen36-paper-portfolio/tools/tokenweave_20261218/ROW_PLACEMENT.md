# 混合预填充真帧的行位置对照

只在 yyp 本机回放四份 [原生 Q32 真帧](PIPELINE.md)，步骤 17、35、48、55。对同一份张量在四秩施加完全相同的行置换，保持行数、列宽、投影权重、行内容和 HCCL 接口不变。比较时将原始参考值按同一置换对齐。也可在恢复原序后对照，二者等价。实验不向模型写回状态，不改请求内容。

| 干预 | 目的 |
|---|---|
| identity | 确认未移动时本地重算和两处独立归约都复现服务原值 |
| within | 每个十二等分区间内反转整行，保留跨边界行，变化只在区间内 |
| shift2 | 整批循环移动两行，模拟增加或减少一个双行解码请求后的局部偏移，保持总行数 |
| quarter | 整批循环移动四分之一长度，取整，测试大量行跨区间时的敏感度 |

对每个置换，先重新运行**整块**原生投影链。对比本次各中间值和原始服务的同一行，按计算顺序记录 11 个字段中至少一个 BF16 位不同的行数，检查有限值。再分别把服务留存的原始 O、Down 投影结果按相同规则移动，各自只做一次 TP4 整块 all-reduce。第二个独立实验的输入不受第一个归约影响。最后运行轻量 select 双流，逐位核对同一置换下整块重算的 res2、norm2、q。这三个输出必须相等，identity 时所有中间值也必须相等。跨排位比较保留实际差异。计数给出四秩最小到最大值，每行在一个字段内至多计一次。

该实验能检验投影链对物理布局是否敏感。它没有观察请求从分词到首差的全部中间值，也没有对其它层、Attention、GDN、采样或 64K 给出归因。

## 回读与复现

使用与 [两层队列](LEAN_DEPTH.md) 相同的固定运行栈、验证部署及真实输入。R、D、G、MAIN 与 [Q64 服务端对照](WAVE_DEPTH.md) 相同。作业只在有权使用的有效窗口启动，使用现有 MAIN 并按阶段释放。回读已执行的结果用下面的只读部分即可。

```bash
set -euo pipefail
export Q38_TW_LIB="$D/tw35" Q38_FFN_LIB="$D/tw19ffn" Q38_VARIANT="$D/tw19depth6"
C="$R/q38tw-frame03.RBT4Om1Z/candidate"
cd "$D/tw19row"
python3 -B row_probe.py "$C" "$R"/tw19-row.*/results | cmp - tw19-row-audit.json
cd "$D/tw19alt"
python3 -B alt_edge.py "$C" "$R"/tw19-alt.*/results | cmp - tw19-alt-audit.json
```

新实验将下文的 `name` 与 `owner` 配套选为 `row_probe` 与 `row_owner`，或 [ALT](ALT.md) 的 `alt_edge` 与 `alt_owner`。保持上面的三个环境变量与 C。固定的六份预留部署目录、原生回放辅助目录和输入均只读。每次复现需要新的输出目录和名称。

```bash
set -euo pipefail
set -C
umask 077
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
name=row_probe
owner=row_owner
src="$G/projects/qwen36-paper-portfolio/tools/tokenweave_20261218"
admit="$G/.agents/workstreams/qwen36-damp-ascend-20261006/yyp-device-admission/main_admit.py"
tmp=$(mktemp -d "$D/projection.XXXXXXXX")
cd "$tmp"
for file in "$name.py" "$owner.sh" depth_replay.py depth_owner.sh; do
    cat "$src/$file" > "$file"
done
bash -n "$owner.sh"
python3 -B "$name.py" "$C" > plan.json
pin=$(python3 -c 'import json; print(json.load(open("plan.json"))["pin"])')
tag="q38-replay-$(date -u +%Y%m%dT%H%M%SZ)-$$"
printf '%s\n' "$tag" > tag
runtime=/home/chicaihong/ascend/vllm-ascend030-runtime.ZmIQP1Jk/exact-image-python
python3 -B "$admit" --config "$R/YYP_LEASE_CONFIG.json" --wait-seconds 1200 tp4 "$tag" -- \
    timeout -k 90s 660s bash "$PWD/$owner.sh" "$runtime" "$C" "$pin" \
    "$Q38_TW_LIB" "$Q38_FFN_LIB" "$Q38_VARIANT"
owners=("$R/$tag".*)
test "${#owners[@]}" = 1
(cd "${owners[0]}" && grep -qx 0 exit_code && sha256sum --quiet -c SHA256SUMS)
python3 -B "$name.py" "$C" "${owners[0]}/results" > report.json
sha256sum plan.json report.json
```
