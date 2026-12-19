# TASO 的共享输入合并用于 TokenWeave + ALT 的末端投影

## 要检验的问题

能否通过减少两次显式复制和一次矩阵乘启动，抵消失去最后一段通信重叠的成本？

[Jia 等人，SOSP 2019，TASO §2.1 图 2b 与图 3](https://cs.stanford.edu/~zhihao/papers/sosp19.pdf#page=3)给出的规则把共享输入的两次矩阵乘合并，用按行拼接和切分保持原来的两个输出。本实验只迁移该图替换规则。这里共享的是下一层投影权重 `W`，两个输入是同一混合步被分开的归一化行块 `Y0`、`Y1`。下游需要原行序的完整 QKV 或 QKVZ，所以候选直接复用已恢复的 `norm2`，无需再切开。令 `P` 为原路径进入分片前的行置换，等式在实数域成立。

```text
A  q = inverse(P) · cat_rows(Y0 · Wᵀ, Y1 · Wᵀ)
B  q = norm2 · Wᵀ
   norm2 = inverse(P) · cat_rows(Y0, Y1)
```

A 读取 [ALT](ALT.md) 已部署的 `tw19altlive/tw_lean.py`。B 从相同字节生成，仅用原生 linear 合并这两片投影。两侧沿用 12 段行映射、两流、4 次 HCCL 归约和相同的 AddNorm、残差布局、权重与主机队列深度。B 保留两个消费者等待，不再用第一片的 Q 投影去覆盖第二片 Down 归约与 AddNorm。GEMM 的 M 变化可能改变 BF16 尾位，代数等价无法保证数值通过。这项试验未复现 TASO 搜索器或论文性能数字。

按 7200 行、每个 BF16 元素两字节估计，QKVZ 宽 4096 或 QKV 宽 3584 时，删去 Q 的拼接和恢复共两遍读写，每秩每段减少逻辑访问约 225 或 196.9 MiB。实际 HBM 流量、等待和净时间仍需实测。[上次整模单轮](ALT.md) Q32 117.766 秒、68 个可接管步，Q64 409.225 秒、271 步。按每步 63 段、节省完全传至整模估算，相对 ALT 多 1% 吞吐需每段分别省约 0.272、0.237 ms。此估算仅用于排序，四帧全部来自 Q32，不能外推 Q64、自由调度无损或本周 +30% 目标。

## 观察与判据

- 使用[冻结的四份原生真帧](PIPELINE.md)，测内部边 `packed_in=True, packed_out=True`。每臂先连续提交 6 次并保留全部输出，随后交替 AB、BA，2 对预热和 12 对计量。每组连发 6 次，主机最多排入 2 次，计入队满等待、跨流依赖及末次同步。计时批只查末次。逐臂重置分配统计，单列常驻基数、各组增量峰值及留存组峰值。计时外恢复残差并逐位核对 `res2`、`norm2` 和 `q`。
- 审计要求四秩 576 项留存与 1344 项末次 BF16 位型及有限性检查全部通过。配置漂移、缺秩、缺帧、顺序或任一数值失败均拒绝。保留失败目录，仅检查失败位置和接口。
- 对每组分别取设备计时及主机墙钟的四秩最大值，除以 6。以 A 减 B 的配对中位数为节省量。建议进入后续整模验证的条件为四帧各自 `paired_ms_saved` 和 `paired_wall_ms_saved` 均大于 0，两个胜场数均至少 7/12，且常规计时增量峰值没有增加。查各秩原始记录，分别核对 AB 和 BA 两种先后顺序的中位数。若不同顺序符号相反，标记顺序敏感。任一帧退化须保留原始记录，不能按帧挑选最优结果。即便通过，仍需独立验证整模原生同输入逐项及自由调度逐 token 结果。
- CPU 测试只核对源码、四种真实行数下的缩宽模拟张量、依赖次序、拒绝链和计时聚合。运行 `python -B -m unittest paper21_tests test_alt_edge test_alt_flow test_alt_deploy test_depth_replay`。

## yyp 本机执行与复核

按[真帧回放](ROW_PLACEMENT.md)约定设置 R、D、G。保留原部署和私有输入，逐阶段经 MAIN 调度物理 2–5。前半段生成无设备计划，只有调度载荷使用设备。所有执行与输出均在 yyp。

```bash
set -euo pipefail
set -C
umask 077
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export Q38_TW_LIB="$D/tw35" Q38_FFN_LIB="$D/tw19ffn" Q38_VARIANT="$D/tw19depth6"
C="$R/q38tw-frame03.RBT4Om1Z/candidate"
src="$G/projects/qwen36-paper-portfolio/tools/tokenweave_20261218"
admit="$G/.agents/workstreams/qwen36-damp-ascend-20261006/yyp-device-admission/main_admit.py"
tmp=$(mktemp -d "$D/tw21taso.XXXXXXXX")
cd "$tmp"
for file in paper21_flow.py paper21_replay.py paper21_owner.sh alt_edge.py depth_replay.py depth_owner.sh; do
    cat "$src/$file" > "$file"
done
bash -n paper21_owner.sh
python3 -B paper21_replay.py "$C" > plan.json
pin=$(python3 -c 'import json; print(json.load(open("plan.json"))["pin"])')
tag="tw21-taso-$(date -u +%Y%m%dT%H%M%SZ)-$$"
printf '%s\n' "$tag" > tag
runtime=/home/chicaihong/ascend/vllm-ascend030-runtime.ZmIQP1Jk/exact-image-python
python3 -B "$admit" --config "$R/YYP_LEASE_CONFIG.json" --wait-seconds 1200 tp4 "$tag" -- \
    timeout -k 90s 660s bash "$PWD/paper21_owner.sh" "$runtime" "$C" "$pin" \
    "$Q38_TW_LIB" "$Q38_FFN_LIB" "$Q38_VARIANT"
owners=("$R/$tag".*)
test "${#owners[@]}" = 1
(cd "${owners[0]}" && grep -qx 0 exit_code && sha256sum --quiet -c SHA256SUMS)
python3 -B paper21_replay.py "$C" "${owners[0]}/results" > report.json
sha256sum plan.json report.json
```

重新审计时进入本次独立目录，保留原三个环境变量与 C，读取 `tag` 对应的实际 owner 回执，使用相同审计命令输出至标准输出并与 `report.json` 比较，不再次提交设备任务。
