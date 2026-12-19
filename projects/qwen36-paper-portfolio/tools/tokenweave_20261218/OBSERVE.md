# 自由调度下定位首次分歧

适用 Qwen3.8-27B BF16、vLLM/Ascend 0.30、TP4、MTP1、APC、FULL_DECODE_ONLY、8064 行预算、同步调度。在 Q32 与 Q64 分别保留两次预热、32 路同时放行、每路输出 512 个 token。所有原始请求、SSE、进程日志和逐步摘要保留在原机。此目录下的工具只做诊断，不能证明正式吞吐、数值准入或算法因果。

## 优先重读无观察器的回执

`A1`、`A2` 为两个独立的原生 MAIN 作业根目录，`B` 为引用该 A1 的单插件 TokenWeave measure 作业根目录。三方须通过对应的独立入口审计。不要提供其下的 native 或 candidate 子目录。先验证冻结的 34 条请求摘要、APC、原生环境、同时放行、图捕获和完整 HTTP 回执。

```bash
python3 -B test_free_compare.py
python3 -B test_observe.py
python3 -B free_compare.py "$A1" "$A2" "$B" --detail
```

`measured_sequence` 比较 32 条完整序列，`earliest_token_on_common_prefix` 比较三路共同生成前缀之后的第一个 token。两次原生先分歧只能证明该请求在当前原生自由调度下不稳定。B 率先分歧仍要保留。首个 HTTP token 到达次序、SSE 包宽均为外部观测。此处不推断草稿接受和执行槽位，不扣除 A/A 分歧数。

## 观察实际 sampler

`tw_observe.py` 沿用 HYPIC 的 [q38_sample](../../../hypic-paper-ascend-20261209/validation/apc_mtp_coexist/q38_sample.py) 思路，只包裹 NPUModelRunner._sample。每次调用原采样器一次，四秩记录每条请求的 prompt 摘要、计算位置、查询长度和草稿数。rank 0 在返回后读取采样输出摘要、草稿摘要和贪心接受情况。观察器不修改 logits、调度、请求顺序、KV 或服务返回值。设备到主机的同步会影响耗时和自由调度，Aobs 和 Bobs 都不作为原生计时。

Aobs 使用原生计算和相同观察器。Bobs 额外加载固定哈希的 tw_live、tw_stream 和共享的 tw_capture，沿用既有 measure 模式。Bobs 首次命中记录用于证明接入，后续仅报告符合条件的步数。TW 的 profile 预留工作区会影响 KV 容量，分歧不能单独归因给计算次序。原有 20261217 的 HYPIC 同序实验和 20261218 的 Q32 观察均无法替代本次两个长度、无排序的 TW 对照。

## 命令

沿用 [Q64 入口](Q64_ENTRY.md) 中的 G、R、D、独立新证据目录 S 和 MAIN 租约。仅在 yyp 有权限且对应 TW 数值复核已经完成时启动。先对一档执行，另一档传 `L=65536` 并用新证据目录。每个阶段单独获取和释放 TP4。连接中断先按唯一标签、启动标识与退出记录查终态。不要在同一目录覆盖证据或重投未核实的作业。

```bash
set -euo pipefail
set -C
umask 077
cd "$G/projects/qwen36-paper-portfolio/tools/tokenweave_20261218"
mkdir -m 700 "$S"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
admit="$G/.agents/workstreams/qwen36-damp-ascend-20261006/yyp-device-admission/main_admit.py"
L=32768
args=("$L" --helpers "$D/pressure02")
if [[ "$L" == 65536 ]]; then
    args+=(--frozen "$D/natural-q64.QArrOr70/private/frozen.json")
fi
for ROLE in Aobs Bobs; do
    python3 -B obs_entry.py plan "$ROLE" "${args[@]}" > "$S/$ROLE-plan.json"
    cat "$S/$ROLE-plan.json"
done
```

plan 不启动服务，run 会核对 MAIN、基础环境、历史原生参数、模型与冻结请求、实际插件目录。只在上述条件满足后分别执行下面两个阶段。audit 读取已关闭的作业，原生环境与新插件诊断分开归档。

```bash
run_observation() {
    local role="$1" tag
    tag="q38tw-obs-$L-$role-$(date -u +%Y%m%dT%H%M%SZ)-$$"
    printf '%s\n' "$tag" > "$S/$role-tag"
    python3 -B "$admit" --config "$R/YYP_LEASE_CONFIG.json" --wait-seconds 1200 tp4 "$tag" -- \
        timeout -k 90s 2220s python3 -B "$PWD/obs_entry.py" run "$role" "${args[@]}"
    local owners=("$R/$tag".*)
    test "${#owners[@]}" = 1
    test -d "${owners[0]}/$role"
    (cd "${owners[0]}" && grep -qx 0 exit_code && sha256sum --quiet -c SHA256SUMS)
    (cd "${owners[0]}" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > "$S/$role.evidence")
    printf '%s\n' "${owners[0]}" > "$S/$role-owner"
}
run_observation Aobs
AA="$(cat "$S/Aobs-owner")"
python3 -B audit_observe.py "${args[@]}" --aobs "$AA" > "$S/Aobs-audit.json"
run_observation Bobs
BB="$(cat "$S/Bobs-owner")"
python3 -B audit_observe.py "${args[@]}" --aobs "$AA" --bobs "$BB" --detail > "$S/paired-observation.json"
```

## 如何解读

- 审计要求四秩逐步布局相同、进程与实际物理卡对应、每步引擎计数与实际行布局匹配、34×512 个输出与 HTTP token 摘要逐包相同。未建模的抢占回放、缺帧、摘要漂移、APC 改变或异常拒绝均阻断判读。最终一个双 token 包可能被 512 上限截断，单看 SSE 会遗漏接受的草稿。
- 请求按冻结输入匹配。第一个分歧位置从 1 起，槽位、查询起始偏移从 0 起。`first_sampler_layout_difference` 包括预热。局部相同槽位不代表同一批或相同历史。
- `draft_relation` 和 `acceptance_relation` 分别说明首次草稿内容或有无变化、首次接受状态变化相对首个输出分歧的位置。先发生的差别值得继续定位，同位置与后续差别不能单独证明因果。预填充首 token 尚无该请求的草稿。
- `first_difference_mod24` 是针对 Q32 clean06 中 14 条首差均为 24k+16 的探索性复查。不得据此筛样、放宽阈值或改变输入。如果 A/A 同样集中在该位置，应再检查相同请求、生成前缀、槽位及实际草稿，必要时补同输入原生逐项对照。
- 审计退出 0 代表证据结构有效。必须另读 `warm_exact`、`measured_exact` 和逐条首差。未签发同调度、数值通过或正式性能。
